#ifndef LLM_KV_CACHE_H
#define LLM_KV_CACHE_H

#include <stddef.h>
#include "config.h"

/* Single-token incremental KV cache and inference scratch arena. */
typedef struct {
    GPT2Config config;
    int        seq_len;
    float     *memory;
    size_t     total_floats;
    float     *k_cache, *v_cache;
    float     *x, *ln, *qkv, *atty, *proj, *fch, *fch_gelu, *att_scores, *logits;
} KVCache;

int  kv_cache_init(KVCache *cache, GPT2Config config);
void kv_cache_reset(KVCache *cache);
void kv_cache_shift_left(KVCache *cache);
void kv_cache_free(KVCache *cache);

#endif /* LLM_KV_CACHE_H */
