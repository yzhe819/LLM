#ifndef LLM_KV_CACHE_H
#define LLM_KV_CACHE_H

#include <stddef.h>
#include "config.h"

/*
 * Lightweight Inference KV Cache (Single-Token Incremental Decoding)
 *
 * Stores cached Keys and Values across all layers for positions [0, seq_len),
 * plus tiny single-token (B=1, T=1) scratch buffers so generation runs in
 * O(T) attention per token using ~1/60th the RAM of training activations.
 */
typedef struct {
    GPT2Config config;
    int        seq_len;    /* Number of cached positions currently filled */

    /* Contiguous arena holding K/V caches and single-token scratch buffers */
    float *memory;
    size_t total_floats;

    /* Layer KV caches: each (L, maxT, C) */
    float *k_cache;
    float *v_cache;

    /* Single-token (B=1, T=1) inference scratch slices */
    float *x;              /* (C)      residual stream            */
    float *ln;             /* (C)      LayerNorm output           */
    float *qkv;            /* (3*C)    Q, K, V projection         */
    float *atty;           /* (C)      attention head output      */
    float *proj;           /* (C)      projection output          */
    float *fch;            /* (4*C)    MLP hidden pre-GELU        */
    float *fch_gelu;       /* (4*C)    MLP hidden post-GELU       */
    float *att_scores;     /* (maxT)   per-head attention weights */
    float *logits;         /* (Vp)     final vocabulary logits    */
} KVCache;

/* Allocate KV cache and single-token inference scratch arena. Returns 0 on success. */
int  kv_cache_init(KVCache *cache, GPT2Config config);

/* Reset cached sequence length back to 0 without freeing memory. */
void kv_cache_reset(KVCache *cache);

/*
 * Drop the oldest cached position (index 0) and shift [1..seq_len-1] left by 1
 * across all layers, enabling sliding-window generation beyond max_seq_len.
 */
void kv_cache_shift_left(KVCache *cache);

/* Free all memory owned by `cache`. */
void kv_cache_free(KVCache *cache);

#endif /* LLM_KV_CACHE_H */
