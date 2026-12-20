#ifndef LLM_BPE_H
#define LLM_BPE_H

#include <stddef.h>
#include <stdint.h>
#include "tokenizer.h"

/*
 * Fast Pure-C Byte-Level BPE Encoder
 *
 * Uses O(1) FNV-1a hash tables for vocabulary lookup and GPT-2 BPE merge ranks:
 *   - With `merges_path` (HuggingFace merges.txt): exact lowest-rank-first GPT-2
 *     byte-level BPE encoding matching OpenAI / HuggingFace tokenizers.
 *   - Without `merges_path` (NULL): O(1) hash-accelerated longest-match with
 *     guaranteed 256-byte fallback so bytes are never silently dropped.
 */

typedef struct {
    const char *key;
    uint32_t    len;
    int32_t     val;    /* token ID or merge rank (-1 = empty slot) */
} BPEHashEntry;

typedef struct {
    BPEHashEntry *entries;
    size_t        capacity; /* Power of 2 */
} BPEHashTable;

typedef struct {
    const Tokenizer *tok;
    BPEHashTable     vocab_map;                    /* raw bytes -> token_id    */
    BPEHashTable     merge_ranks;                  /* pair key -> merge rank   */
    char            *merge_key_arena;              /* Single contiguous buffer */
    size_t           num_merges;
    int              byte_to_id[LLM_BPE_BYTE_VOCAB]; /* 1-byte fallback table  */
    int              max_token_len;
    int              has_merges;
} BPEEncoder;

/* Initialize BPEEncoder from a loaded Tokenizer and optional merges.txt path. Returns 0 on success. */
int  bpe_init(BPEEncoder *bpe, const Tokenizer *tok, const char *merges_path);

/* Encode UTF-8 text into token IDs (up to max_tokens). Returns token count written. */
int  bpe_encode(const BPEEncoder *bpe, const char *text, int *out_tokens, int max_tokens);

/* Free all hash tables and merge buffers owned by `bpe`. */
void bpe_free(BPEEncoder *bpe);

#endif /* LLM_BPE_H */
