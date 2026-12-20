#ifndef LLM_KV_CACHE_H
#define LLM_KV_CACHE_H

#include <stddef.h>
#include "config.h"
#include "constants.h"

/*
 * Single-Token Incremental KV Cache and Inference Scratch Arena
 *
 * `kv_cache_shift_left` drops the oldest cached token to support unbounded
 * sliding-window generation once `seq_len` reaches `config.max_seq_len`
 * (an approximation under GPT-2's learned absolute position embeddings).
 */
typedef struct {
    GPT2Config config;
    int        seq_len;          /* Cached token count currently populated      */
    float     *memory;           /* Owning contiguous float arena               */
    size_t     total_floats;

    /* Layer KV caches stored head-major: (L, NH, maxT, head_dim) */
    float     *key_cache;
    float     *value_cache;

    /* Single-token (batch=1, seq=1) inference scratch slices */
    float     *residual_stream;  /* (C)    active hidden state                  */
    float     *norm_buffer;      /* (C)    LayerNorm output                     */
    float     *qkv_buffer;       /* (3*C)  interleaved Q, K, V projection       */
    float     *attn_output;      /* (C)    multi-head attention output          */
    float     *proj_output;      /* (C)    linear projection output             */
    float     *mlp_hidden;       /* (4*C)  MLP hidden pre-GELU                  */
    float     *mlp_activated;    /* (4*C)  MLP hidden post-GELU                 */
    float     *attn_scores;      /* (maxT) per-head causal attention scores     */
    float     *logits;           /* (Vp)   final vocabulary logits              */
} KVCache;

_Static_assert(offsetof(KVCache, logits) - offsetof(KVCache, key_cache) ==
                   (LLM_KV_CACHE_NUM_SLICES - 1) * sizeof(float *),
               "KVCache slice pointer count must match LLM_KV_CACHE_NUM_SLICES");

LlmStatus kv_cache_init(KVCache *cache, GPT2Config config);
void      kv_cache_reset(KVCache *cache);
void      kv_cache_shift_left(KVCache *cache);
void      kv_cache_free(KVCache *cache);

#endif /* LLM_KV_CACHE_H */
