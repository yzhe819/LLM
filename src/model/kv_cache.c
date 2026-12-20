#include "kv_cache.h"
#include "tensor.h"

#include <stdlib.h>
#include <string.h>

int kv_cache_init(KVCache *cache, GPT2Config c) {
    if (!cache || !gpt2_config_is_valid(&c)) return -1;
    memset(cache, 0, sizeof(KVCache));
    cache->config = c;

    size_t L = (size_t)c.num_layers, maxT = (size_t)c.max_seq_len;
    size_t C = (size_t)c.channels, Vp = (size_t)c.padded_vocab_size;
    const size_t sizes[LLM_KV_CACHE_NUM_SLICES] = {
        L * maxT * C, L * maxT * C, C, C, LLM_QKV_FACTOR * C, C, C,
        LLM_MLP_EXPANSION * C, LLM_MLP_EXPANSION * C, maxT, Vp
    };
    float **ptrs[LLM_KV_CACHE_NUM_SLICES] = {
        &cache->k_cache, &cache->v_cache, &cache->x, &cache->ln, &cache->qkv,
        &cache->atty, &cache->proj, &cache->fch, &cache->fch_gelu,
        &cache->att_scores, &cache->logits
    };
    cache->memory = tensor_alloc_arena(ptrs, sizes, LLM_KV_CACHE_NUM_SLICES, &cache->total_floats);
    return 0;
}

void kv_cache_reset(KVCache *cache) {
    if (cache) cache->seq_len = 0;
}

void kv_cache_shift_left(KVCache *cache) {
    if (!cache || cache->seq_len <= 1) return;
    size_t L = (size_t)cache->config.num_layers, maxT = (size_t)cache->config.max_seq_len;
    size_t C = (size_t)cache->config.channels, bytes = (size_t)(cache->seq_len - 1) * C * sizeof(float);
    for (size_t l = 0; l < L; l++) {
        float *kl = cache->k_cache + l * maxT * C, *vl = cache->v_cache + l * maxT * C;
        memmove(kl, kl + C, bytes);
        memmove(vl, vl + C, bytes);
    }
    cache->seq_len--;
}

void kv_cache_free(KVCache *cache) {
    if (!cache) return;
    free(cache->memory);
    memset(cache, 0, sizeof(KVCache));
}
