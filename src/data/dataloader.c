#define _POSIX_C_SOURCE 200809L

#include "dataloader.h"
#include "utils.h"

#include <glob.h>
#include <stdlib.h>
#include <string.h>

/*
 * Multi-Shard Streaming Binary Token DataLoader
 *
 * Compatible with karpathy/llm.c v1 shards (magic 20240520) and raw uint16
 * files. Supports wildcard glob patterns (e.g. "data/train_*.bin") and
 * deterministic Fisher-Yates epoch shuffling with exact checkpoint resume.
 */

static int inspect_shard(const char *path, size_t batch_tokens, DataShard *out) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "[ERROR] Could not open dataset file '%s'.\n", path);
        return -1;
    }

    if (fseeko(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    off_t file_bytes_signed = ftello(fp);
    if (file_bytes_signed <= 0) {
        fprintf(stderr, "[ERROR] Dataset file '%s' is empty.\n", path);
        fclose(fp);
        return -1;
    }
    size_t file_bytes = (size_t)file_bytes_signed;
    if (fseeko(fp, 0, SEEK_SET) != 0) { fclose(fp); return -1; }

    /* Default to raw uint16 stream unless a valid llm.c shard header is present */
    size_t data_offset = 0;
    size_t num_tokens  = file_bytes / sizeof(uint16_t);

    if (file_bytes >= LLM_HEADER_INTS * sizeof(int32_t)) {
        int32_t header[LLM_HEADER_INTS];
        if (fread(header, sizeof(int32_t), LLM_HEADER_INTS, fp) == LLM_HEADER_INTS &&
            header[HDR_MAGIC] == LLMC_DATA_MAGIC) {
            if (header[HDR_VERSION] != LLMC_DATA_VERSION) {
                fprintf(stderr, "[ERROR] Unsupported dataset version %d in '%s' (expected %d).\n",
                        header[HDR_VERSION], path, LLMC_DATA_VERSION);
                fclose(fp);
                return -1;
            }
            if (header[HDR_DATA_NUM_TOKENS] <= 0) {
                fprintf(stderr, "[ERROR] Invalid token count %d in '%s'.\n",
                        header[HDR_DATA_NUM_TOKENS], path);
                fclose(fp);
                return -1;
            }
            data_offset = LLM_HEADER_INTS * sizeof(int32_t);
            num_tokens  = (size_t)header[HDR_DATA_NUM_TOKENS];
            size_t avail = (file_bytes - data_offset) / sizeof(uint16_t);
            if (num_tokens > avail) {
                fprintf(stderr, "[ERROR] Dataset '%s' truncated (%zu claimed, %zu available).\n",
                        path, num_tokens, avail);
                fclose(fp);
                return -1;
            }
        }
    }
    fclose(fp);

    if (num_tokens < batch_tokens + 1) {
        fprintf(stderr, "[ERROR] Dataset '%s' has %zu tokens, need at least B*T + 1 = %zu.\n",
                path, num_tokens, batch_tokens + 1);
        return -1;
    }

    size_t path_len = strlen(path) + 1;
    out->path = (char *)MALLOC_CHECK(path_len);
    memcpy(out->path, path, path_len);
    out->data_offset = data_offset;
    out->num_tokens  = num_tokens;
    out->num_batches = (num_tokens - 1) / batch_tokens;
    return 0;
}

static void open_shard(DataLoader *loader, size_t shard_idx) {
    if (loader->file && loader->current_shard == shard_idx) return;
    if (loader->file) fclose(loader->file);
    loader->file          = FOPEN_CHECK(loader->shards[shard_idx].path, "rb");
    loader->current_shard = shard_idx;
    loader->data_offset   = loader->shards[shard_idx].data_offset;
}

static void rebuild_shuffle_order(DataLoader *loader, size_t epoch) {
    size_t n = loader->num_batches;
    for (size_t i = 0; i < n; i++) loader->batch_order[i] = i;

    uint64_t rng = loader->shuffle_seed ^ ((uint64_t)epoch * LLM_RNG_FALLBACK_SEED);
    for (size_t i = n; i > 1; i--) {
        size_t j = (size_t)(llm_rand_u32(&rng) % (uint32_t)i);
        size_t tmp = loader->batch_order[i - 1];
        loader->batch_order[i - 1] = loader->batch_order[j];
        loader->batch_order[j]     = tmp;
    }
    loader->current_epoch = epoch;
}

static void locate_batch(const DataLoader *loader, size_t global_batch,
                         size_t *out_shard, size_t *out_local_batch) {
    size_t rem = global_batch;
    for (size_t s = 0; s < loader->num_shards; s++) {
        if (rem < loader->shards[s].num_batches) {
            *out_shard       = s;
            *out_local_batch = rem;
            return;
        }
        rem -= loader->shards[s].num_batches;
    }
    *out_shard       = 0;
    *out_local_batch = 0;
}

static void read_tokens_into_batch(DataLoader *loader, size_t shard_idx, size_t local_token_pos) {
    size_t batch_tokens = (size_t)loader->batch_size * (size_t)loader->seq_len;
    open_shard(loader, shard_idx);
    FSEEK_CHECK(loader->file,
                (off_t)(loader->data_offset + local_token_pos * sizeof(uint16_t)), SEEK_SET);
    FREAD_CHECK(loader->read_buf, sizeof(uint16_t), batch_tokens + 1, loader->file);

    for (size_t i = 0; i < batch_tokens; i++) {
        loader->inputs[i]  = (int)loader->read_buf[i];
        loader->targets[i] = (int)loader->read_buf[i + 1];
    }
}

int dataloader_init(DataLoader *loader, const char *pattern, int B, int T) {
    memset(loader, 0, sizeof(DataLoader));
    if (!pattern || pattern[0] == '\0' || B <= 0 || T <= 0) {
        fprintf(stderr, "[ERROR] Invalid DataLoader arguments.\n");
        return -1;
    }

    glob_t g;
    memset(&g, 0, sizeof(g));
    int glob_rc = glob(pattern, 0, NULL, &g);
    if (glob_rc != 0 || g.gl_pathc == 0) {
        fprintf(stderr, "[ERROR] Could not open dataset file '%s'.\n", pattern);
        globfree(&g);
        return -1;
    }

    size_t batch_tokens = (size_t)B * (size_t)T;
    loader->shards = (DataShard *)CALLOC_CHECK(g.gl_pathc, sizeof(DataShard));
    loader->num_shards = g.gl_pathc;

    size_t total_tokens  = 0;
    size_t total_batches = 0;
    for (size_t i = 0; i < g.gl_pathc; i++) {
        if (inspect_shard(g.gl_pathv[i], batch_tokens, &loader->shards[i]) != 0) {
            globfree(&g);
            dataloader_free(loader);
            return -1;
        }
        total_tokens  += loader->shards[i].num_tokens;
        total_batches += loader->shards[i].num_batches;
    }
    globfree(&g);

    snprintf(loader->filepath, sizeof(loader->filepath), "%s", pattern);
    loader->batch_size    = B;
    loader->seq_len       = T;
    loader->num_tokens    = total_tokens;
    loader->num_batches   = total_batches;
    loader->current_epoch = SIZE_MAX;
    loader->inputs        = (int *)MALLOC_CHECK(batch_tokens * sizeof(int));
    loader->targets       = (int *)MALLOC_CHECK(batch_tokens * sizeof(int));
    loader->read_buf      = (uint16_t *)MALLOC_CHECK((batch_tokens + 1) * sizeof(uint16_t));

    open_shard(loader, 0);
    dataloader_reset(loader);
    return 0;
}

void dataloader_set_shuffle(DataLoader *loader, int enable, uint64_t seed) {
    if (!loader || loader->num_batches == 0) return;
    loader->shuffle      = enable ? 1 : 0;
    loader->shuffle_seed = seed;
    loader->current_epoch = SIZE_MAX;

    if (loader->shuffle) {
        if (!loader->batch_order) {
            loader->batch_order = (size_t *)MALLOC_CHECK(loader->num_batches * sizeof(size_t));
        }
        size_t batch_tokens = (size_t)loader->batch_size * (size_t)loader->seq_len;
        size_t epoch = (loader->current_pos / batch_tokens) / loader->num_batches;
        rebuild_shuffle_order(loader, epoch);
    } else {
        free(loader->batch_order);
        loader->batch_order = NULL;
    }
}

void dataloader_reset(DataLoader *loader) {
    dataloader_seek(loader, 0);
}

void dataloader_seek(DataLoader *loader, size_t token_pos) {
    size_t batch_tokens = (size_t)loader->batch_size * (size_t)loader->seq_len;

    if (loader->shuffle) {
        size_t batch_idx = token_pos / batch_tokens;
        size_t epoch     = batch_idx / loader->num_batches;
        if (epoch != loader->current_epoch) {
            rebuild_shuffle_order(loader, epoch);
        }
        loader->current_pos = batch_idx * batch_tokens;
        return;
    }

    /* Sequential mode: locate target shard and wrap cleanly across shard boundaries */
    size_t prefix = 0;
    for (size_t s = 0; s < loader->num_shards; s++) {
        size_t shard_n = loader->shards[s].num_tokens;
        if (token_pos < prefix + shard_n) {
            size_t local = token_pos - prefix;
            if (local + batch_tokens + 1 <= shard_n) {
                loader->current_pos = token_pos;
                open_shard(loader, s);
                FSEEK_CHECK(loader->file,
                            (off_t)(loader->data_offset + local * sizeof(uint16_t)), SEEK_SET);
                return;
            }
            /* Past the last full batch of shard s -> advance to start of next shard */
            token_pos = prefix + shard_n;
        }
        prefix += shard_n;
    }

    loader->current_pos = 0;
    open_shard(loader, 0);
    FSEEK_CHECK(loader->file, (off_t)loader->data_offset, SEEK_SET);
}

void dataloader_next_batch(DataLoader *loader) {
    size_t batch_tokens = (size_t)loader->batch_size * (size_t)loader->seq_len;

    if (loader->shuffle) {
        size_t batch_idx = loader->current_pos / batch_tokens;
        size_t epoch     = batch_idx / loader->num_batches;
        size_t slot      = batch_idx % loader->num_batches;
        if (epoch != loader->current_epoch) {
            rebuild_shuffle_order(loader, epoch);
        }
        size_t shard_idx = 0, local_batch = 0;
        locate_batch(loader, loader->batch_order[slot], &shard_idx, &local_batch);
        read_tokens_into_batch(loader, shard_idx, local_batch * batch_tokens);
        loader->current_pos = (batch_idx + 1) * batch_tokens;
        return;
    }

    /* Sequential mode: seek normalizes shard boundaries and end-of-epoch wrap */
    dataloader_seek(loader, loader->current_pos);
    size_t prefix = 0;
    for (size_t s = 0; s < loader->current_shard; s++) prefix += loader->shards[s].num_tokens;
    size_t local = loader->current_pos - prefix;

    read_tokens_into_batch(loader, loader->current_shard, local);

    size_t next_local = local + batch_tokens;
    if (next_local + batch_tokens + 1 <= loader->shards[loader->current_shard].num_tokens) {
        loader->current_pos = prefix + next_local;
    } else if (loader->current_shard + 1 < loader->num_shards) {
        loader->current_pos = prefix + loader->shards[loader->current_shard].num_tokens;
    } else {
        loader->current_pos = 0;
    }
}

void dataloader_free(DataLoader *loader) {
    if (!loader) return;
    if (loader->file) fclose(loader->file);
    if (loader->shards) {
        for (size_t i = 0; i < loader->num_shards; i++) free(loader->shards[i].path);
        free(loader->shards);
    }
    free(loader->batch_order);
    free(loader->inputs);
    free(loader->targets);
    free(loader->read_buf);
    memset(loader, 0, sizeof(DataLoader));
}
