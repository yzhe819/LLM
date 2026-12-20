#define _POSIX_C_SOURCE 200809L

#include "dataloader.h"
#include "utils.h"

#include <glob.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

/*
 * Multi-Shard Streaming Binary Token DataLoader
 *
 * Shard file layout (compatible with karpathy/llm.c v1 shards, or raw uint16 stream):
 *   Optional header (if header[0] == 20240520): 256 x int32_t
 *     [0] magic      = 20240520 (LLMC_DATA_MAGIC)
 *     [1] version    = 1
 *     [2] num_tokens = number of uint16 token IDs that follow
 *   Body: uint16_t tokens[num_tokens]
 *
 * Each batch reads (B * T + 1) consecutive uint16 tokens:
 *   inputs[i] = tokens[i], targets[i] = tokens[i + 1].
 * Supports wildcard globs ("data/train_*.bin") and deterministic Fisher-Yates
 * per-epoch shuffling with exact checkpoint cursor restore.
 */

static int inspect_shard(const char *path, size_t batch_tokens, DataShard *out) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "[ERROR] Could not open dataset file '%s'.\n", path);
        return -1;
    }

    if (fseeko(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return -1;
    }
    off_t fsize_signed = ftello(fp);
    if (fsize_signed <= 0 || fseeko(fp, 0, SEEK_SET) != 0) {
        fprintf(stderr, "[ERROR] Dataset file '%s' is empty.\n", path);
        fclose(fp);
        return -1;
    }

    size_t fbytes      = (size_t)fsize_signed;
    size_t data_offset = 0;
    size_t num_tokens  = fbytes / sizeof(uint16_t);
    size_t hdr_bytes   = LLM_HEADER_INTS * sizeof(int32_t);

    if (fbytes >= hdr_bytes) {
        int32_t h[LLM_HEADER_INTS];
        if (fread(h, sizeof(int32_t), LLM_HEADER_INTS, fp) == LLM_HEADER_INTS &&
            h[HDR_MAGIC] == LLMC_DATA_MAGIC) {
            size_t avail = (fbytes - hdr_bytes) / sizeof(uint16_t);
            if (h[HDR_VERSION] != LLMC_DATA_VERSION ||
                h[HDR_DATA_NUM_TOKENS] <= 0 ||
                (size_t)h[HDR_DATA_NUM_TOKENS] > avail) {
                fprintf(stderr, "[ERROR] Invalid or truncated dataset shard '%s'.\n", path);
                fclose(fp);
                return -1;
            }
            data_offset = hdr_bytes;
            num_tokens  = (size_t)h[HDR_DATA_NUM_TOKENS];
        }
    }
    fclose(fp);

    if (num_tokens < batch_tokens + 1) {
        fprintf(stderr, "[ERROR] Dataset '%s' has %zu tokens, need >= %zu.\n",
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

static void open_shard(DataLoader *dl, size_t shard_idx) {
    if (dl->file && dl->current_shard == shard_idx) return;
    if (dl->file) fclose(dl->file);
    dl->file          = FOPEN_CHECK(dl->shards[shard_idx].path, "rb");
    dl->current_shard = shard_idx;
    dl->data_offset   = dl->shards[shard_idx].data_offset;
}

static void rebuild_shuffle_order(DataLoader *dl, size_t epoch) {
    size_t n = dl->num_batches;
    for (size_t i = 0; i < n; i++) {
        dl->batch_order[i] = i;
    }

    uint64_t rng = dl->shuffle_seed ^ ((uint64_t)epoch * LLM_RNG_FALLBACK_SEED);
    for (size_t i = n; i > 1; i--) {
        uint64_t hi  = (uint64_t)llm_rand_u32(&rng) << LLM_RNG_OUT_SHIFT;
        uint64_t r64 = hi | (uint64_t)llm_rand_u32(&rng);
        size_t j = (size_t)(r64 % i);

        size_t tmp = dl->batch_order[i - 1];
        dl->batch_order[i - 1] = dl->batch_order[j];
        dl->batch_order[j] = tmp;
    }
    dl->current_epoch = epoch;
}

/* Convert a global batch index across all shards into (shard_idx, local_batch). */
static void locate_shard_batch(const DataLoader *dl, size_t global_batch,
                               size_t *out_shard, size_t *out_local_batch) {
    size_t remaining = global_batch;
    for (size_t s = 0; s < dl->num_shards; s++) {
        if (remaining < dl->shards[s].num_batches) {
            *out_shard       = s;
            *out_local_batch = remaining;
            return;
        }
        remaining -= dl->shards[s].num_batches;
    }
    *out_shard       = 0;
    *out_local_batch = 0;
}

static void read_batch_at(DataLoader *dl, size_t shard_idx, size_t local_pos) {
    size_t batch_tokens = (size_t)dl->batch_size * (size_t)dl->seq_len;
    off_t  byte_offset  = (off_t)(dl->data_offset + local_pos * sizeof(uint16_t));

    open_shard(dl, shard_idx);
    FSEEK_CHECK(dl->file, byte_offset, SEEK_SET);
    FREAD_CHECK(dl->read_buf, sizeof(uint16_t), batch_tokens + 1, dl->file);

    for (size_t i = 0; i < batch_tokens; i++) {
        dl->inputs[i]  = (int)dl->read_buf[i];
        dl->targets[i] = (int)dl->read_buf[i + 1];
    }
}

int dataloader_init(DataLoader *dl, const char *pattern, int B, int T) {
    if (!dl) return -1;
    memset(dl, 0, sizeof(DataLoader));

    if (!pattern || !pattern[0] || B <= 0 || B > LLM_MAX_ALLOWED_BATCH ||
        T <= 0 || T > LLM_MAX_ALLOWED_SEQ_LEN || B > INT_MAX / T) {
        fprintf(stderr, "[ERROR] Invalid DataLoader arguments.\n");
        return -1;
    }

    glob_t g;
    memset(&g, 0, sizeof(g));
    if (glob(pattern, 0, NULL, &g) != 0 || g.gl_pathc == 0) {
        fprintf(stderr, "[ERROR] Could not open dataset file '%s'.\n", pattern);
        globfree(&g);
        return -1;
    }

    size_t batch_tokens = (size_t)B * (size_t)T;
    dl->shards     = (DataShard *)CALLOC_CHECK(g.gl_pathc, sizeof(DataShard));
    dl->num_shards = g.gl_pathc;

    for (size_t i = 0; i < g.gl_pathc; i++) {
        if (inspect_shard(g.gl_pathv[i], batch_tokens, &dl->shards[i]) != 0 ||
            dl->shards[i].num_tokens > SIZE_MAX - dl->num_tokens) {
            globfree(&g);
            dataloader_free(dl);
            return -1;
        }
        dl->num_tokens  += dl->shards[i].num_tokens;
        dl->num_batches += dl->shards[i].num_batches;
    }
    globfree(&g);

    snprintf(dl->filepath, sizeof(dl->filepath), "%s", pattern);
    dl->batch_size    = B;
    dl->seq_len       = T;
    dl->current_epoch = SIZE_MAX;
    dl->inputs        = (int *)MALLOC_CHECK(batch_tokens * sizeof(int));
    dl->targets       = (int *)MALLOC_CHECK(batch_tokens * sizeof(int));
    dl->read_buf      = (uint16_t *)MALLOC_CHECK((batch_tokens + 1) * sizeof(uint16_t));

    open_shard(dl, 0);
    dataloader_reset(dl);
    return 0;
}

void dataloader_set_shuffle(DataLoader *dl, int enable, uint64_t seed) {
    if (!dl || dl->num_batches == 0) return;

    dl->shuffle       = enable ? 1 : 0;
    dl->shuffle_seed  = seed;
    dl->current_epoch = SIZE_MAX;

    if (dl->shuffle) {
        if (!dl->batch_order) {
            dl->batch_order = (size_t *)MALLOC_CHECK(dl->num_batches * sizeof(size_t));
        }
        size_t batch_tokens = (size_t)dl->batch_size * (size_t)dl->seq_len;
        size_t epoch = (dl->current_pos / batch_tokens) / dl->num_batches;
        rebuild_shuffle_order(dl, epoch);
    } else {
        free(dl->batch_order);
        dl->batch_order = NULL;
    }
}

void dataloader_reset(DataLoader *dl) {
    dataloader_seek(dl, 0);
}

void dataloader_seek(DataLoader *dl, size_t token_pos) {
    if (!dl || dl->num_batches == 0) return;
    size_t batch_tokens = (size_t)dl->batch_size * (size_t)dl->seq_len;

    if (dl->shuffle) {
        size_t batch_idx = token_pos / batch_tokens;
        size_t epoch     = batch_idx / dl->num_batches;
        if (epoch != dl->current_epoch) {
            rebuild_shuffle_order(dl, epoch);
        }
        dl->current_pos = batch_idx * batch_tokens;
        return;
    }

    /* Sequential mode: find the shard owning token_pos and normalize shard boundaries. */
    size_t prefix = 0;
    for (size_t s = 0; s < dl->num_shards; s++) {
        size_t shard_tokens = dl->shards[s].num_tokens;
        if (token_pos < prefix + shard_tokens) {
            size_t local = token_pos - prefix;
            if (local + batch_tokens + 1 <= shard_tokens) {
                dl->current_pos = token_pos;
                open_shard(dl, s);
                FSEEK_CHECK(dl->file,
                            (off_t)(dl->data_offset + local * sizeof(uint16_t)), SEEK_SET);
                return;
            }
            /* Past the last full batch of shard s -> advance to next shard */
            token_pos = prefix + shard_tokens;
        }
        prefix += shard_tokens;
    }

    dl->current_pos = 0;
    open_shard(dl, 0);
    FSEEK_CHECK(dl->file, (off_t)dl->data_offset, SEEK_SET);
}

void dataloader_next_batch(DataLoader *dl) {
    if (!dl || dl->num_batches == 0) return;
    size_t batch_tokens = (size_t)dl->batch_size * (size_t)dl->seq_len;

    if (dl->shuffle) {
        size_t batch_idx = dl->current_pos / batch_tokens;
        size_t epoch     = batch_idx / dl->num_batches;
        size_t slot      = batch_idx % dl->num_batches;
        if (epoch != dl->current_epoch) {
            rebuild_shuffle_order(dl, epoch);
        }

        size_t shard_idx   = 0;
        size_t local_batch = 0;
        locate_shard_batch(dl, dl->batch_order[slot], &shard_idx, &local_batch);
        read_batch_at(dl, shard_idx, local_batch * batch_tokens);
        dl->current_pos = (batch_idx + 1) * batch_tokens;
        return;
    }

    dataloader_seek(dl, dl->current_pos);

    size_t prefix = 0;
    for (size_t s = 0; s < dl->current_shard; s++) {
        prefix += dl->shards[s].num_tokens;
    }
    size_t local = dl->current_pos - prefix;
    read_batch_at(dl, dl->current_shard, local);

    size_t shard_tokens = dl->shards[dl->current_shard].num_tokens;
    size_t next_local   = local + batch_tokens;
    if (next_local + batch_tokens + 1 <= shard_tokens) {
        dl->current_pos = prefix + next_local;
    } else if (dl->current_shard + 1 < dl->num_shards) {
        dl->current_pos = prefix + shard_tokens;
    } else {
        dl->current_pos = 0;
    }
}

void dataloader_free(DataLoader *dl) {
    if (!dl) return;
    if (dl->file) fclose(dl->file);
    if (dl->shards) {
        for (size_t i = 0; i < dl->num_shards; i++) {
            free(dl->shards[i].path);
        }
        free(dl->shards);
    }
    free(dl->batch_order);
    free(dl->inputs);
    free(dl->targets);
    free(dl->read_buf);
    memset(dl, 0, sizeof(DataLoader));
}
