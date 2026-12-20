#include "kv_cache.h"
#include "tensor.h"

#include <stdlib.h>
#include <string.h>

/* Single-token KV cache arena allocator and sliding-window shift (head-major layout). */

int kv_cache_init(KVCache *cache, GPT2Config c) {
    if (!cache || !gpt2_config_is_valid(&c)) return -1;
    memset(cache, 0, sizeof(KVCache));
    cache->config = c;

    size_t L    = (size_t)c.num_layers;
    size_t maxT = (size_t)c.max_seq_len;
    size_t C    = (size_t)c.channels;
    size_t Vp   = (size_t)c.padded_vocab_size;

    const size_t sizes[LLM_KV_CACHE_NUM_SLICES] = {
        L * maxT * C,          /* k_cache: (L, NH, maxT, hs) */
        L * maxT * C,          /* v_cache: (L, NH, maxT, hs) */
        C,                     /* x                          */
        C,                     /* ln                         */
        LLM_QKV_FACTOR * C,    /* qkv                        */
        C,                     /* atty                       */
        C,                     /* proj                       */
        LLM_MLP_EXPANSION * C, /* fch                        */
        LLM_MLP_EXPANSION * C, /* fch_gelu                   */
        maxT,                  /* att_scores                 */
        Vp                     /* logits                     */
    };
    float **ptrs[LLM_KV_CACHE_NUM_SLICES] = {
        &cache->k_cache, &cache->v_cache,
        &cache->x, &cache->ln, &cache->qkv, &cache->atty, &cache->proj,
        &cache->fch, &cache->fch_gelu, &cache->att_scores, &cache->logits
    };

    cache->memory = tensor_alloc_arena(ptrs, sizes, LLM_KV_CACHE_NUM_SLICES, &cache->total_floats);
    return 0;
}

void kv_cache_reset(KVCache *cache) {
    if (cache) cache->seq_len = 0;
}

void kv_cache_shift_left(KVCache *cache) {
    if (!cache || cache->seq_len <= 1) return;

    size_t L     = (size_t)cache->config.num_layers;
    size_t NH    = (size_t)cache->config.num_heads;
    size_t maxT  = (size_t)cache->config.max_seq_len;
    size_t hs    = (size_t)(cache->config.channels / cache->config.num_heads);
    size_t stride = maxT * hs;
    size_t bytes = (size_t)(cache->seq_len - 1) * hs * sizeof(float);

    for (size_t l = 0; l < L; l++) {
        for (size_t h = 0; h < NH; h++) {
            size_t off = (l * NH + h) * stride;
            memmove(cache->k_cache + off, cache->k_cache + off + hs, bytes);
            memmove(cache->v_cache + off, cache->v_cache + off + hs, bytes);
        }
    }
    cache->seq_len--;
}

void kv_cache_free(KVCache *cache) {
    if (!cache) return;
    free(cache->memory);
    memset(cache, 0, sizeof(KVCache));
}
