#ifndef LLM_BPE_H
#define LLM_BPE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "constants.h"
#include "tokenizer.h"

/* Opaque open-addressing hash-table entry defined inside src/data/bpe.c. */
typedef struct BPEHashEntry BPEHashEntry;

typedef struct {
    BPEHashEntry *entries;
    size_t        capacity;
} BPEHashTable;

/* Pure-C GPT-2 byte-level BPE encoder backed by O(1) FNV-1a hash tables. */
typedef struct {
    const Tokenizer *tokenizer;
    BPEHashTable     vocab_map;
    BPEHashTable     merge_ranks;
    char            *merge_key_arena;
    size_t           num_merges;
    int              byte_to_id[LLM_BPE_BYTE_VOCAB];
    int              max_token_len;
    bool             has_merges;
} BPEEncoder;

LlmStatus bpe_init(BPEEncoder *encoder, const Tokenizer *tokenizer,
                   const char *merges_path);
int       bpe_encode(const BPEEncoder *encoder, const char *text,
                     int *out_tokens, int max_tokens);
void      bpe_free(BPEEncoder *encoder);

#endif /* LLM_BPE_H */
