#ifndef LLM_DATALOADER_H
#define LLM_DATALOADER_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include "constants.h"

/*
 * Streaming binary token DataLoader compatible with karpathy/llm.c dataset shards.
 * Supports single files or wildcard shard patterns (e.g. "data/train_*.bin")
 * and optional deterministic per-epoch batch shuffling with exact checkpoint seek.
 */

typedef struct {
    char  *path;
    size_t data_offset; /* Byte offset where uint16 token stream begins */
    size_t num_tokens;  /* Token count in this shard                    */
    size_t num_batches; /* Full (B * T) batches in this shard           */
} DataShard;

typedef struct {
    FILE      *file;
    char       filepath[LLM_MAX_PATH_LEN];
    DataShard *shards;
    size_t     num_shards;
    size_t     current_shard;
    int        batch_size;     /* B */
    int        seq_len;        /* T */
    size_t     data_offset;    /* Active shard byte offset */
    size_t     num_tokens;     /* Total tokens across all shards */
    size_t     current_pos;    /* Monotonic token cursor (used for checkpoint resume) */
    size_t     num_batches;    /* Total full batches per epoch across all shards */

    /* Deterministic per-epoch shuffling state */
    int        shuffle;
    uint64_t   shuffle_seed;
    size_t     current_epoch;
    size_t    *batch_order;

    /* Current batch buffers (size B * T each) */
    int       *inputs;
    int       *targets;
    uint16_t  *read_buf;       /* Temporary buffer of size B * T + 1 */
} DataLoader;

/* Open a dataset file or glob pattern (e.g. "data/train_*.bin"). Returns 0 on success. */
int  dataloader_init(DataLoader *loader, const char *pattern, int B, int T);

/* Enable or disable deterministic per-epoch batch shuffling across all shards. */
void dataloader_set_shuffle(DataLoader *loader, int enable, uint64_t seed);

/* Reset cursor back to the beginning of epoch 0. */
void dataloader_reset(DataLoader *loader);

/* Restore cursor to an exact token index (used when resuming from checkpoint). */
void dataloader_seek(DataLoader *loader, size_t token_pos);

/* Populate loader->inputs and loader->targets with the next (B, T) batch. */
void dataloader_next_batch(DataLoader *loader);

/* Release file handle, shard metadata, and batch buffers. */
void dataloader_free(DataLoader *loader);

#endif /* LLM_DATALOADER_H */
