#include "kv_cache.h"
#include "utils.h"

#include <stdlib.h>
#include <string.h>

/*
 * Lightweight KV Cache Arena Allocator & Sliding-Window Management
 */

int kv_cache_init(KVCache *cache, GPT2Config config) {
    if (!cache || !gpt2_config_is_valid(&config)) return -1;
    memset(cache, 0, sizeof(KVCache));
    cache->config = config;

    size_t L    = (size_t)config.num_layers;
    size_t maxT = (size_t)config.max_seq_len;
    size_t C    = (size_t)config.channels;
    size_t Vp   = (size_t)config.padded_vocab_size;

    const size_t sizes[11] = {
        L * maxT * C,               /* k_cache    */
        L * maxT * C,               /* v_cache    */
        C,                          /* x          */
        C,                          /* ln         */
        LLM_QKV_FACTOR * C,         /* qkv        */
        C,                          /* atty       */
        C,                          /* proj       */
        LLM_MLP_EXPANSION * C,      /* fch        */
        LLM_MLP_EXPANSION * C,      /* fch_gelu   */
        maxT,                       /* att_scores */
        Vp                          /* logits     */
    };

    size_t total = 0;
    for (int i = 0; i < 11; i++) total += sizes[i];
    cache->total_floats = total;
    cache->memory = (float *)CALLOC_CHECK(total, sizeof(float));

    float **ptrs[11] = {
        &cache->k_cache, &cache->v_cache,
        &cache->x, &cache->ln, &cache->qkv, &cache->atty, &cache->proj,
        &cache->fch, &cache->fch_gelu, &cache->att_scores, &cache->logits
    };
    float *cursor = cache->memory;
    for (int i = 0; i < 11; i++) {
        *(ptrs[i]) = cursor;
        cursor += sizes[i];
    }
    return 0;
}

void kv_cache_reset(KVCache *cache) {
    if (cache) cache->seq_len = 0;
}

void kv_cache_shift_left(KVCache *cache) {
    if (!cache || cache->seq_len <= 1) return;

    size_t L    = (size_t)cache->config.num_layers;
    size_t maxT = (size_t)cache->config.max_seq_len;
    size_t C    = (size_t)cache->config.channels;
    size_t move_floats = (size_t)(cache->seq_len - 1) * C;

    for (size_t l = 0; l < L; l++) {
        float *kl = cache->k_cache + l * maxT * C;
        float *vl = cache->v_cache + l * maxT * C;
        memmove(kl, kl + C, move_floats * sizeof(float));
        memmove(vl, vl + C, move_floats * sizeof(float));
    }
    cache->seq_len--;
}

void kv_cache_free(KVCache *cache) {
    if (!cache) return;
    free(cache->memory);
    memset(cache, 0, sizeof(KVCache));
}
