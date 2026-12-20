#ifndef LLM_KV_CACHE_H
#define LLM_KV_CACHE_H

#include <stddef.h>
#include "config.h"

/* Single-token incremental KV cache and inference scratch arena. */
typedef struct {
    GPT2Config config;
    int        seq_len;     /* Cached token count currently populated */
    float     *memory;      /* Owning contiguous float arena          */
    size_t     total_floats;

    /* Layer KV caches stored head-major: (L, NH, maxT, hs) for contiguous head scans */
    float     *k_cache;
    float     *v_cache;

    /* Single-token (B=1, T=1) scratch slices */
    float     *x;           /* (C)      residual stream               */
    float     *ln;          /* (C)      LayerNorm output              */
    float     *qkv;         /* (3*C)    Q, K, V projection            */
    float     *atty;        /* (C)      attention output              */
    float     *proj;        /* (C)      linear projection output      */
    float     *fch;         /* (4*C)    MLP hidden pre-GELU           */
    float     *fch_gelu;    /* (4*C)    MLP hidden post-GELU          */
    float     *att_scores;  /* (maxT)   per-head attention weights    */
    float     *logits;      /* (Vp)     final vocabulary logits       */
} KVCache;

int  kv_cache_init(KVCache *cache, GPT2Config config);
void kv_cache_reset(KVCache *cache);
void kv_cache_shift_left(KVCache *cache);
void kv_cache_free(KVCache *cache);

#endif /* LLM_KV_CACHE_H */
