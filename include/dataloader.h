#ifndef LLM_DATALOADER_H
#define LLM_DATALOADER_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include "constants.h"

/* Metadata for one binary dataset shard. */
typedef struct {
    char  *path;
    size_t data_offset; /* Byte offset where uint16 token stream begins */
    size_t num_tokens;  /* Total tokens in this shard                   */
    size_t num_batches; /* Complete (B * T) batches in this shard       */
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

    int        shuffle;
    uint64_t   shuffle_seed;
    size_t     current_epoch;
    size_t    *batch_order;

    int       *inputs;        /* Current batch inputs  (B * T)                */
    int       *targets;       /* Current batch targets (B * T)                */
    uint16_t  *read_buf;      /* Raw read buffer       (B * T + 1)            */
} DataLoader;

int  dataloader_init(DataLoader *loader, const char *pattern, int B, int T);
void dataloader_set_shuffle(DataLoader *loader, int enable, uint64_t seed);
void dataloader_reset(DataLoader *loader);
void dataloader_seek(DataLoader *loader, size_t token_pos);
void dataloader_next_batch(DataLoader *loader);
void dataloader_free(DataLoader *loader);

#endif /* LLM_DATALOADER_H */
