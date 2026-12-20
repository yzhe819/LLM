#ifndef LLM_BPE_H
#define LLM_BPE_H

#include <stddef.h>
#include <stdint.h>
#include "tokenizer.h"

/* Pure-C GPT-2 byte-level BPE encoder backed by O(1) FNV-1a hash tables. */
typedef struct {
    const char *key;
    uint32_t    len;
    int32_t     val;
} BPEHashEntry;

typedef struct {
    BPEHashEntry *entries;
    size_t        capacity;
} BPEHashTable;

typedef struct {
    const Tokenizer *tok;
    BPEHashTable     vocab_map;
    BPEHashTable     merge_ranks;
    char            *merge_key_arena;
    size_t           num_merges;
    int              byte_to_id[LLM_BPE_BYTE_VOCAB];
    int              max_token_len;
    int              has_merges;
} BPEEncoder;

int  bpe_init(BPEEncoder *bpe, const Tokenizer *tok, const char *merges_path);
int  bpe_encode(const BPEEncoder *bpe, const char *text, int *out_tokens, int max_tokens);
void bpe_free(BPEEncoder *bpe);

#endif /* LLM_BPE_H */
