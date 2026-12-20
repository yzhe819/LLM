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
 *     [1] version    = 1        (LLMC_DATA_VERSION)
 *     [2] num_tokens = number of uint16 token IDs that follow
 *   Body: uint16_t tokens[num_tokens]
 *
 * Each batch reads (batch_size * seq_len + 1) consecutive uint16 tokens:
 *   inputs[i] = tokens[i], targets[i] = tokens[i + 1].
 * Supports single files (even with '[' or '?') and wildcard globs ("data/train_*.bin"),
 * plus deterministic Fisher-Yates per-epoch shuffling with exact checkpoint resume.
 */

static LlmStatus parse_shard_header(FILE *file, const char *path, size_t file_bytes,
                                    size_t *out_data_offset, size_t *out_num_tokens) {
    size_t header_bytes = LLM_HEADER_INTS * sizeof(int32_t);
    *out_data_offset = 0;
    *out_num_tokens  = file_bytes / sizeof(uint16_t);

    if (file_bytes < header_bytes) return LLM_STATUS_OK;

    int32_t header[LLM_HEADER_INTS];
    if (fread(header, sizeof(int32_t), LLM_HEADER_INTS, file) != LLM_HEADER_INTS ||
        header[LLM_DATA_HDR_MAGIC] != LLMC_DATA_MAGIC) {
        return LLM_STATUS_OK;
    }

    size_t available_tokens = (file_bytes - header_bytes) / sizeof(uint16_t);
    int32_t claimed_tokens  = header[LLM_DATA_HDR_NUM_TOKENS];
    if (header[LLM_DATA_HDR_VERSION] != LLMC_DATA_VERSION ||
        claimed_tokens <= 0 || (size_t)claimed_tokens > available_tokens) {
        fprintf(stderr, "[ERROR] Invalid or truncated dataset shard '%s'.\n", path);
        return LLM_STATUS_ERROR;
    }

    *out_data_offset = header_bytes;
    *out_num_tokens  = (size_t)claimed_tokens;
    return LLM_STATUS_OK;
}

static LlmStatus inspect_shard(const char *path, size_t batch_tokens,
                               DataShard *out_shard) {
    FILE *file = fopen(path, "rb");
    if (!file) {
        fprintf(stderr, "[ERROR] Could not open dataset file '%s'.\n", path);
        return LLM_STATUS_ERROR;
    }

    if (fseeko(file, 0, SEEK_END) != 0) {
        fclose(file);
        return LLM_STATUS_ERROR;
    }
    off_t signed_size = ftello(file);
    if (signed_size <= 0 || fseeko(file, 0, SEEK_SET) != 0) {
        fprintf(stderr, "[ERROR] Dataset file '%s' is empty.\n", path);
        fclose(file);
        return LLM_STATUS_ERROR;
    }

    size_t data_offset = 0;
    size_t num_tokens  = 0;
    LlmStatus status = parse_shard_header(file, path, (size_t)signed_size,
                                          &data_offset, &num_tokens);
    fclose(file);
    if (status != LLM_STATUS_OK) return LLM_STATUS_ERROR;

    size_t min_tokens = batch_tokens + LLM_CAUSAL_TARGET_OFFSET;
    if (num_tokens < min_tokens) {
        fprintf(stderr, "[ERROR] Dataset '%s' has %zu tokens, need >= %zu.\n",
                path, num_tokens, min_tokens);
        return LLM_STATUS_ERROR;
    }

    size_t path_bytes = strlen(path) + 1;
    out_shard->path        = (char *)MALLOC_CHECK(path_bytes);
    memcpy(out_shard->path, path, path_bytes);
    out_shard->data_offset = data_offset;
    out_shard->num_tokens  = num_tokens;
    out_shard->num_batches = (num_tokens - LLM_CAUSAL_TARGET_OFFSET) / batch_tokens;
    return LLM_STATUS_OK;
}

static LlmStatus discover_dataset_shards(DataLoader *loader, const char *pattern,
                                         size_t batch_tokens) {
    if (llm_file_exists(pattern)) {
        loader->shards     = (DataShard *)CALLOC_CHECK(1, sizeof(DataShard));
        loader->num_shards = 1;
        if (inspect_shard(pattern, batch_tokens, &loader->shards[0]) != LLM_STATUS_OK) {
            return LLM_STATUS_ERROR;
        }
        loader->num_tokens  = loader->shards[0].num_tokens;
        loader->num_batches = loader->shards[0].num_batches;
        return LLM_STATUS_OK;
    }

    glob_t glob_matches;
    memset(&glob_matches, 0, sizeof(glob_matches));
    if (glob(pattern, 0, NULL, &glob_matches) != 0 || glob_matches.gl_pathc == 0) {
        fprintf(stderr, "[ERROR] Could not open dataset file '%s'.\n", pattern);
        globfree(&glob_matches);
        return LLM_STATUS_ERROR;
    }

    loader->shards     = (DataShard *)CALLOC_CHECK(glob_matches.gl_pathc, sizeof(DataShard));
    loader->num_shards = glob_matches.gl_pathc;

    for (size_t index = 0; index < glob_matches.gl_pathc; index++) {
        DataShard *shard = &loader->shards[index];
        if (inspect_shard(glob_matches.gl_pathv[index], batch_tokens, shard) !=
                LLM_STATUS_OK ||
            shard->num_tokens > SIZE_MAX - loader->num_tokens) {
            globfree(&glob_matches);
            return LLM_STATUS_ERROR;
        }
        loader->num_tokens  += shard->num_tokens;
        loader->num_batches += shard->num_batches;
    }

    globfree(&glob_matches);
    return LLM_STATUS_OK;
}

static void open_shard(DataLoader *loader, size_t shard_index) {
    if (loader->file && loader->current_shard == shard_index) return;
    if (loader->file) fclose(loader->file);
    loader->file          = FOPEN_CHECK(loader->shards[shard_index].path, "rb");
    loader->current_shard = shard_index;
    loader->data_offset   = loader->shards[shard_index].data_offset;
}

static void rebuild_shuffle_order(DataLoader *loader, size_t epoch) {
    size_t batch_count = loader->num_batches;
    for (size_t index = 0; index < batch_count; index++) {
        loader->batch_order[index] = index;
    }

    uint64_t rng_state = loader->shuffle_seed ^ ((uint64_t)epoch * LLM_RNG_FALLBACK_SEED);
    for (size_t upper = batch_count; upper > 1; upper--) {
        uint64_t high_bits = (uint64_t)llm_rand_u32(&rng_state) << LLM_RNG_OUT_SHIFT;
        uint64_t random_64 = high_bits | (uint64_t)llm_rand_u32(&rng_state);
        size_t swap_index  = (size_t)(random_64 % upper);

        size_t saved                   = loader->batch_order[upper - 1];
        loader->batch_order[upper - 1] = loader->batch_order[swap_index];
        loader->batch_order[swap_index] = saved;
    }
    loader->current_epoch = epoch;
}

/* Convert a global batch index across all shards into (shard_index, local_batch). */
static void locate_shuffled_batch(const DataLoader *loader, size_t global_batch,
                                  size_t *out_shard_index, size_t *out_local_batch) {
    size_t remaining = global_batch;
    for (size_t shard_idx = 0; shard_idx < loader->num_shards; shard_idx++) {
        if (remaining < loader->shards[shard_idx].num_batches) {
            *out_shard_index = shard_idx;
            *out_local_batch = remaining;
            return;
        }
        remaining -= loader->shards[shard_idx].num_batches;
    }
    *out_shard_index = 0;
    *out_local_batch = 0;
}

/* Resolve a global sequential token cursor into a valid shard and local token offset. */
static void resolve_sequential_position(const DataLoader *loader, size_t requested_pos,
                                        size_t *out_normalized_pos,
                                        size_t *out_shard_index,
                                        size_t *out_local_offset) {
    size_t batch_tokens  = (size_t)loader->batch_size * (size_t)loader->seq_len;
    size_t min_needed    = batch_tokens + LLM_CAUSAL_TARGET_OFFSET;
    size_t shard_prefix  = 0;
    size_t candidate_pos = requested_pos;

    for (size_t shard_idx = 0; shard_idx < loader->num_shards; shard_idx++) {
        size_t shard_tokens = loader->shards[shard_idx].num_tokens;
        if (candidate_pos < shard_prefix + shard_tokens) {
            size_t local_offset = candidate_pos - shard_prefix;
            if (local_offset + min_needed <= shard_tokens) {
                *out_normalized_pos = candidate_pos;
                *out_shard_index    = shard_idx;
                *out_local_offset   = local_offset;
                return;
            }
            /* Past the last full batch of this shard -> advance to next shard */
            candidate_pos = shard_prefix + shard_tokens;
        }
        shard_prefix += shard_tokens;
    }

    *out_normalized_pos = 0;
    *out_shard_index    = 0;
    *out_local_offset   = 0;
}

static void read_batch_at(DataLoader *loader, size_t shard_index, size_t local_offset) {
    size_t batch_tokens = (size_t)loader->batch_size * (size_t)loader->seq_len;
    open_shard(loader, shard_index);

    int64_t target_byte_offset =
        (int64_t)(loader->data_offset + local_offset * sizeof(uint16_t));
    if (ftello(loader->file) != (off_t)target_byte_offset) {
        FSEEK_CHECK(loader->file, target_byte_offset, SEEK_SET);
    }
    FREAD_CHECK(loader->read_buffer, sizeof(uint16_t),
                batch_tokens + LLM_CAUSAL_TARGET_OFFSET, loader->file);

    for (size_t token_idx = 0; token_idx < batch_tokens; token_idx++) {
        loader->inputs[token_idx]  = (int)loader->read_buffer[token_idx];
        loader->targets[token_idx] =
            (int)loader->read_buffer[token_idx + LLM_CAUSAL_TARGET_OFFSET];
    }
}

LlmStatus dataloader_init(DataLoader *loader, const char *pattern,
                          int batch_size, int seq_len) {
    if (!loader) return LLM_STATUS_ERROR;
    memset(loader, 0, sizeof(DataLoader));

    if (!pattern || pattern[0] == '\0' ||
        batch_size <= 0 || batch_size > LLM_MAX_ALLOWED_BATCH ||
        seq_len <= 0 || seq_len > LLM_MAX_ALLOWED_SEQ_LEN ||
        batch_size > INT_MAX / seq_len) {
        fprintf(stderr, "[ERROR] Invalid DataLoader arguments.\n");
        return LLM_STATUS_ERROR;
    }
    if (llm_copy_str(loader->filepath, sizeof(loader->filepath), pattern) !=
        LLM_STATUS_OK) {
        fprintf(stderr, "[ERROR] Dataset pattern exceeds max path length.\n");
        return LLM_STATUS_ERROR;
    }

    size_t batch_tokens = (size_t)batch_size * (size_t)seq_len;
    if (discover_dataset_shards(loader, pattern, batch_tokens) != LLM_STATUS_OK) {
        dataloader_free(loader);
        return LLM_STATUS_ERROR;
    }

    loader->batch_size    = batch_size;
    loader->seq_len       = seq_len;
    loader->current_epoch = LLM_DATALOADER_EPOCH_NONE;
    loader->inputs        = (int *)MALLOC_CHECK(batch_tokens * sizeof(int));
    loader->targets       = (int *)MALLOC_CHECK(batch_tokens * sizeof(int));
    loader->read_buffer   = (uint16_t *)MALLOC_CHECK(
        (batch_tokens + LLM_CAUSAL_TARGET_OFFSET) * sizeof(uint16_t));

    open_shard(loader, 0);
    dataloader_reset(loader);
    return LLM_STATUS_OK;
}

void dataloader_set_shuffle(DataLoader *loader, bool enable, uint64_t seed) {
    if (!loader || loader->num_batches == 0) return;

    loader->shuffle       = enable;
    loader->shuffle_seed  = seed;
    loader->current_epoch = LLM_DATALOADER_EPOCH_NONE;

    if (loader->shuffle) {
        if (!loader->batch_order) {
            loader->batch_order =
                (size_t *)MALLOC_CHECK(loader->num_batches * sizeof(size_t));
        }
        size_t batch_tokens = (size_t)loader->batch_size * (size_t)loader->seq_len;
        size_t epoch        = (loader->current_pos / batch_tokens) / loader->num_batches;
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
    if (!loader || loader->num_batches == 0) return;
    size_t batch_tokens = (size_t)loader->batch_size * (size_t)loader->seq_len;

    if (loader->shuffle) {
        size_t batch_index = token_pos / batch_tokens;
        size_t epoch       = batch_index / loader->num_batches;
        if (epoch != loader->current_epoch) {
            rebuild_shuffle_order(loader, epoch);
        }
        loader->current_pos = batch_index * batch_tokens;
        return;
    }

    size_t normalized_pos = 0;
    size_t shard_index    = 0;
    size_t local_offset   = 0;
    resolve_sequential_position(loader, token_pos, &normalized_pos,
                                &shard_index, &local_offset);
    loader->current_pos = normalized_pos;
    open_shard(loader, shard_index);
    int64_t byte_offset = (int64_t)(loader->data_offset + local_offset * sizeof(uint16_t));
    FSEEK_CHECK(loader->file, byte_offset, SEEK_SET);
}

void dataloader_next_batch(DataLoader *loader) {
    if (!loader || loader->num_batches == 0) return;
    size_t batch_tokens = (size_t)loader->batch_size * (size_t)loader->seq_len;

    if (loader->shuffle) {
        size_t batch_index = loader->current_pos / batch_tokens;
        size_t epoch       = batch_index / loader->num_batches;
        size_t order_slot  = batch_index % loader->num_batches;
        if (epoch != loader->current_epoch) {
            rebuild_shuffle_order(loader, epoch);
        }

        size_t shard_index = 0;
        size_t local_batch = 0;
        locate_shuffled_batch(loader, loader->batch_order[order_slot],
                              &shard_index, &local_batch);
        read_batch_at(loader, shard_index, local_batch * batch_tokens);
        loader->current_pos = (batch_index + 1) * batch_tokens;
        return;
    }

    size_t normalized_pos = 0;
    size_t shard_index    = 0;
    size_t local_offset   = 0;
    resolve_sequential_position(loader, loader->current_pos, &normalized_pos,
                                &shard_index, &local_offset);
    read_batch_at(loader, shard_index, local_offset);

    size_t shard_prefix = normalized_pos - local_offset;
    size_t shard_tokens = loader->shards[shard_index].num_tokens;
    size_t next_local   = local_offset + batch_tokens;
    if (next_local + batch_tokens + LLM_CAUSAL_TARGET_OFFSET <= shard_tokens) {
        loader->current_pos = shard_prefix + next_local;
    } else if (shard_index + 1 < loader->num_shards) {
        loader->current_pos = shard_prefix + shard_tokens;
    } else {
        loader->current_pos = 0;
    }
}

void dataloader_free(DataLoader *loader) {
    if (!loader) return;
    if (loader->file) fclose(loader->file);
    if (loader->shards) {
        for (size_t shard_idx = 0; shard_idx < loader->num_shards; shard_idx++) {
            free(loader->shards[shard_idx].path);
        }
        free(loader->shards);
    }
    free(loader->batch_order);
    free(loader->inputs);
    free(loader->targets);
    free(loader->read_buffer);
    memset(loader, 0, sizeof(DataLoader));
}
