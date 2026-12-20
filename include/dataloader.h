#ifndef LLM_DATALOADER_H
#define LLM_DATALOADER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include "constants.h"

/* Sentinel indicating no shuffled epoch permutation has been built yet. */
#define LLM_DATALOADER_EPOCH_NONE SIZE_MAX

/* Metadata for one binary dataset shard. */
typedef struct {
    char  *path;
    size_t data_offset; /* Byte offset where uint16 token stream begins */
    size_t num_tokens;  /* Total tokens in this shard                   */
    size_t num_batches; /* Complete (batch_size * seq_len) batches      */
} DataShard;

/* Multi-shard streaming uint16 DataLoader with optional deterministic epoch shuffling. */
typedef struct {
    FILE      *file;
    char       filepath[LLM_MAX_PATH_LEN];
    DataShard *shards;
    size_t     num_shards;
    size_t     current_shard;
    int        batch_size;
    int        seq_len;
    size_t     data_offset;
    size_t     num_tokens;
    size_t     current_pos;   /* Monotonic token cursor for checkpoint resume */
    size_t     num_batches;   /* Full batches per epoch across all shards     */

    bool       shuffle;
    uint64_t   shuffle_seed;
    size_t     current_epoch;
    size_t    *batch_order;

    int       *inputs;        /* Current batch inputs  (batch_size * seq_len) */
    int       *targets;       /* Current batch targets (batch_size * seq_len) */
    uint16_t  *read_buffer;   /* Raw read buffer   (batch_size * seq_len + 1) */
} DataLoader;

LlmStatus dataloader_init(DataLoader *loader, const char *pattern,
                          int batch_size, int seq_len);
void      dataloader_set_shuffle(DataLoader *loader, bool enable, uint64_t seed);
void      dataloader_reset(DataLoader *loader);
void      dataloader_seek(DataLoader *loader, size_t token_pos);
void      dataloader_next_batch(DataLoader *loader);
void      dataloader_free(DataLoader *loader);

#endif /* LLM_DATALOADER_H */
