#include "kv_cache.h"
#include "tensor.h"

#include <stdlib.h>
#include <string.h>

/*
 * Single-Token KV Cache Arena Allocator and Sliding-Window Shift (head-major layout).
 *
 * `kv_cache_shift_left` drops the oldest cached token to support unbounded generation
 * once `seq_len` reaches `config.max_seq_len` (an approximation under GPT-2's learned
 * absolute position embeddings, whose cached keys retain their original position offsets).
 */

_Static_assert(offsetof(KVCache, logits) - offsetof(KVCache, key_cache) ==
                   (LLM_KV_CACHE_NUM_SLICES - 1) * sizeof(float *),
               "KVCache slice table must match LLM_KV_CACHE_NUM_SLICES");

LlmStatus kv_cache_init(KVCache *cache, GPT2Config config) {
    if (!cache || !gpt2_config_is_valid(&config)) return LLM_STATUS_ERROR;

    memset(cache, 0, sizeof(KVCache));
    cache->config = config;

    size_t num_layers        = (size_t)config.num_layers;
    size_t max_seq_len       = (size_t)config.max_seq_len;
    size_t channels          = (size_t)config.channels;
    size_t padded_vocab_size = (size_t)config.padded_vocab_size;

    const size_t slice_sizes[LLM_KV_CACHE_NUM_SLICES] = {
        num_layers * max_seq_len * channels, /* key_cache       : (L, NH, maxT, head_dim) */
        num_layers * max_seq_len * channels, /* value_cache     : (L, NH, maxT, head_dim) */
        channels,                            /* residual_stream : (C)                     */
        channels,                            /* norm_buffer     : (C)                     */
        LLM_QKV_FACTOR * channels,           /* qkv_buffer      : (3*C)                   */
        channels,                            /* attn_output     : (C)                     */
        channels,                            /* proj_output     : (C)                     */
        LLM_MLP_EXPANSION * channels,        /* mlp_hidden      : (4*C)                   */
        LLM_MLP_EXPANSION * channels,        /* mlp_activated   : (4*C)                   */
        max_seq_len,                         /* attn_scores     : (maxT)                  */
        padded_vocab_size                    /* logits          : (Vp)                    */
    };
    const TensorSlot slots[LLM_KV_CACHE_NUM_SLICES] = {
        &cache->key_cache,       &cache->value_cache,
        &cache->residual_stream, &cache->norm_buffer,
        &cache->qkv_buffer,      &cache->attn_output,
        &cache->proj_output,     &cache->mlp_hidden,
        &cache->mlp_activated,   &cache->attn_scores,
        &cache->logits
    };
    _Static_assert(sizeof(slots) / sizeof(slots[0]) == LLM_KV_CACHE_NUM_SLICES,
                   "KVCache slot initializer count must match LLM_KV_CACHE_NUM_SLICES");

    cache->memory =
        tensor_alloc_arena(slots, slice_sizes, LLM_KV_CACHE_NUM_SLICES, &cache->total_floats);
    if (!cache->memory) {
        memset(cache, 0, sizeof(KVCache));
        return LLM_STATUS_ERROR;
    }
    return LLM_STATUS_OK;
}

void kv_cache_reset(KVCache *cache) {
    if (cache) cache->seq_len = 0;
}

void kv_cache_shift_left(KVCache *cache) {
    if (!cache || !cache->memory || cache->seq_len <= 1) return;
    if (cache->config.num_heads <= 0) return;

    size_t num_layers      = (size_t)cache->config.num_layers;
    size_t num_heads       = (size_t)cache->config.num_heads;
    size_t max_seq_len     = (size_t)cache->config.max_seq_len;
    size_t head_dim        = (size_t)(cache->config.channels / cache->config.num_heads);
    size_t head_stride     = max_seq_len * head_dim;
    size_t retained_tokens = (size_t)(cache->seq_len - 1);
    size_t shift_bytes     = retained_tokens * head_dim * sizeof(float);

    for (size_t layer_idx = 0; layer_idx < num_layers; layer_idx++) {
        for (size_t head_idx = 0; head_idx < num_heads; head_idx++) {
            size_t head_offset = (layer_idx * num_heads + head_idx) * head_stride;
            memmove(cache->key_cache + head_offset,
                    cache->key_cache + head_offset + head_dim, shift_bytes);
            memmove(cache->value_cache + head_offset,
                    cache->value_cache + head_offset + head_dim, shift_bytes);
        }
    }
    cache->seq_len--;
}

void kv_cache_free(KVCache *cache) {
    if (!cache) return;
    free(cache->memory);
    memset(cache, 0, sizeof(KVCache));
}
