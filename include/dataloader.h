#ifndef LLM_DATALOADER_H
#define LLM_DATALOADER_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include "constants.h"

/*
 * Streaming binary token DataLoader compatible with karpathy/llm.c dataset shards.
 * Format constants (LLMC_DATA_MAGIC, LLMC_DATA_VERSION) live in include/constants.h.
 */

typedef struct {
    FILE    *file;
    char     filepath[LLM_MAX_PATH_LEN];
    int      batch_size;       /* B */
    int      seq_len;          /* T */
    size_t   data_offset;      /* Byte offset where token stream starts */
    size_t   num_tokens;       /* Total number of tokens in file */
    size_t   current_pos;      /* Current token cursor inside [0, num_tokens) */
    size_t   num_batches;      /* Full batches per epoch */

    /* Current batch buffers (size B * T each) */
    int     *inputs;
    int     *targets;
    uint16_t *read_buf;        /* Temporary buffer of size B * T + 1 */
} DataLoader;

/* Open a token dataset file and allocate batch buffers. Returns 0 on success. */
int  dataloader_init(DataLoader *loader, const char *filepath, int B, int T);

/* Reset cursor back to the beginning of the dataset. */
void dataloader_reset(DataLoader *loader);

/* Restore cursor to an exact token index (used when resuming from checkpoint). */
void dataloader_seek(DataLoader *loader, size_t token_pos);

/* Populate loader->inputs and loader->targets with the next (B, T) batch. */
void dataloader_next_batch(DataLoader *loader);

/* Release file handle and batch buffers. */
void dataloader_free(DataLoader *loader);

#endif /* LLM_DATALOADER_H */
