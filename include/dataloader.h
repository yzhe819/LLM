#ifndef LLM_DATALOADER_H
#define LLM_DATALOADER_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include "constants.h"

/* Multi-shard streaming uint16 token DataLoader with optional deterministic epoch shuffling. */
typedef struct {
    char  *path;
    size_t data_offset, num_tokens, num_batches;
} DataShard;

typedef struct {
    FILE      *file;
    char       filepath[LLM_MAX_PATH_LEN];
    DataShard *shards;
    size_t     num_shards, current_shard;
    int        batch_size, seq_len;
    size_t     data_offset, num_tokens, current_pos, num_batches;
    int        shuffle;
    uint64_t   shuffle_seed;
    size_t     current_epoch;
    size_t    *batch_order;
    int       *inputs, *targets;
    uint16_t  *read_buf;
} DataLoader;

int  dataloader_init(DataLoader *loader, const char *pattern, int B, int T);
void dataloader_set_shuffle(DataLoader *loader, int enable, uint64_t seed);
void dataloader_reset(DataLoader *loader);
void dataloader_seek(DataLoader *loader, size_t token_pos);
void dataloader_next_batch(DataLoader *loader);
void dataloader_free(DataLoader *loader);

#endif /* LLM_DATALOADER_H */
