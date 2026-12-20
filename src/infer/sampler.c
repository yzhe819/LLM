#include "sampler.h"
#include "kv_cache.h"
#include "signal_handler.h"
#include "utils.h"

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

/*
 * Autoregressive KV-Cached Text Sampler
 *
 * Supports greedy decoding (temperature <= 0 or overflowing 1/temperature) and
 * numerically stable temperature-scaled softmax with optional Top-K and Top-P
 * (nucleus) truncation. Subtracts the unscaled maximum logit prior to dividing
 * by temperature so tiny positive temperatures never overflow to (+Inf) - (+Inf) = NaN.
 * When 0 < top_k <= LLM_SAMPLER_FAST_TOPK_LIMIT, extracts finite Top-K candidates in
 * O(V * K) without sorting the full vocabulary while computing the exact full-vocabulary
 * softmax denominator when Top-P is active.
 */

typedef struct {
    int   token_id;
    float value;
} TokenCandidate;

static int compare_candidates_descending(const void *left_ptr, const void *right_ptr) {
    const TokenCandidate *left  = (const TokenCandidate *)left_ptr;
    const TokenCandidate *right = (const TokenCandidate *)right_ptr;
    if (left->value > right->value) return -1;
    if (left->value < right->value) return 1;
    return (left->token_id > right->token_id) - (left->token_id < right->token_id);
}

static int sample_argmax(const float *logits, int vocab_size) {
    int   best_token   = LLM_FALLBACK_EOT_TOKEN;
    float best_logit   = -FLT_MAX;
    bool  found_finite = false;

    for (int token_id = 0; token_id < vocab_size; token_id++) {
        float score = logits[token_id];
        if (!isfinite(score)) continue;
        if (!found_finite || score > best_logit) {
            best_logit   = score;
            best_token   = token_id;
            found_finite = true;
        }
    }
    return best_token;
}

static bool normalize_candidates(TokenCandidate *candidates, int count) {
    if (count <= 0) return false;

    float prob_sum = 0.0f;
    for (int slot = 0; slot < count; slot++) {
        prob_sum += candidates[slot].value;
    }
    if (prob_sum <= 0.0f || !isfinite(prob_sum)) return false;

    float inv_sum = 1.0f / prob_sum;
    if (!isfinite(inv_sum)) return false;

    for (int slot = 0; slot < count; slot++) {
        candidates[slot].value *= inv_sum;
    }
    return true;
}

static int apply_top_p_cutoff(const TokenCandidate *candidates, int count, float top_p) {
    float cumulative_prob = 0.0f;
    for (int slot = 0; slot < count; slot++) {
        cumulative_prob += candidates[slot].value;
        if (cumulative_prob >= top_p) {
            return slot + 1;
        }
    }
    return count;
}

static int select_top_k(const float *logits, int vocab_size,
                        int top_k, TokenCandidate *candidates) {
    int count = 0;
    for (int token_id = 0; token_id < vocab_size; token_id++) {
        float score = logits[token_id];
        if (!isfinite(score)) continue;

        if (count < top_k || score > candidates[top_k - 1].value) {
            int slot = (count < top_k) ? count++ : (top_k - 1);
            while (slot > 0 && score > candidates[slot - 1].value) {
                candidates[slot] = candidates[slot - 1];
                slot--;
            }
            candidates[slot].token_id = token_id;
            candidates[slot].value    = score;
        }
    }
    return count;
}

static bool requires_softmax_sampling(const SampleConfig *config) {
    if (config->temperature <= 0.0f) return false;
    return isfinite(1.0f / config->temperature);
}

static bool should_use_fast_topk(const SampleConfig *config, int vocab_size) {
    return config->top_k > 0 &&
           config->top_k <= LLM_SAMPLER_FAST_TOPK_LIMIT &&
           config->top_k < vocab_size;
}

static size_t sampler_scratch_capacity(const SampleConfig *config, int vocab_size) {
    int capacity = should_use_fast_topk(config, vocab_size) ? config->top_k : vocab_size;
    return (size_t)capacity;
}

/* Fast O(V * K) path when top_k is small: avoids sorting the full vocabulary. */
static int prepare_fast_topk(const float *logits, int vocab_size, float inv_temperature,
                             const SampleConfig *config, TokenCandidate *candidates) {
    int count = select_top_k(logits, vocab_size, config->top_k, candidates);
    if (count <= 0) return 0;

    float raw_max_logit = candidates[0].value;
    bool  use_top_p     = (config->top_p > 0.0f && config->top_p < 1.0f);
    float inv_full_sum  = 1.0f;

    if (use_top_p) {
        float full_vocab_sum = 0.0f;
        for (int token_id = 0; token_id < vocab_size; token_id++) {
            float score = logits[token_id];
            if (isfinite(score)) {
                full_vocab_sum += expf((score - raw_max_logit) * inv_temperature);
            }
        }
        if (full_vocab_sum <= 0.0f || !isfinite(full_vocab_sum)) return 0;
        inv_full_sum = 1.0f / full_vocab_sum;
        if (!isfinite(inv_full_sum)) return 0;
    }

    for (int slot = 0; slot < count; slot++) {
        float shifted = (candidates[slot].value - raw_max_logit) * inv_temperature;
        candidates[slot].value = expf(shifted) * inv_full_sum;
    }
    if (use_top_p) {
        count = apply_top_p_cutoff(candidates, count, config->top_p);
    }
    return normalize_candidates(candidates, count) ? count : 0;
}

/* General path: full-vocabulary softmax followed by optional Top-K and Top-P sorting. */
static int prepare_full_vocab(const float *logits, int vocab_size, float inv_temperature,
                              const SampleConfig *config, TokenCandidate *candidates) {
    float raw_max_logit = -FLT_MAX;
    bool  found_finite  = false;
    for (int token_id = 0; token_id < vocab_size; token_id++) {
        float score = logits[token_id];
        if (!isfinite(score)) continue;
        if (!found_finite || score > raw_max_logit) {
            raw_max_logit = score;
            found_finite  = true;
        }
    }
    if (!found_finite) return 0;

    for (int token_id = 0; token_id < vocab_size; token_id++) {
        float score = logits[token_id];
        candidates[token_id].token_id = token_id;
        candidates[token_id].value    = isfinite(score)
                                      ? expf((score - raw_max_logit) * inv_temperature)
                                      : 0.0f;
    }
    if (!normalize_candidates(candidates, vocab_size)) return 0;

    bool use_top_k = (config->top_k > 0 && config->top_k < vocab_size);
    bool use_top_p = (config->top_p > 0.0f && config->top_p < 1.0f);
    int  count     = vocab_size;

    if (use_top_k || use_top_p) {
        qsort(candidates, (size_t)vocab_size, sizeof(TokenCandidate),
              compare_candidates_descending);
        if (use_top_k && config->top_k < count) {
            count = config->top_k;
        }
        if (use_top_p) {
            count = apply_top_p_cutoff(candidates, count, config->top_p);
        }
        if (!normalize_candidates(candidates, count)) return 0;
    }
    return count;
}

static int sample_from_cdf(const TokenCandidate *candidates, int count,
                           uint64_t *rng_state) {
    float random_draw    = llm_rand_f32(rng_state);
    float cumulative_cdf = 0.0f;

    for (int slot = 0; slot < count; slot++) {
        cumulative_cdf += candidates[slot].value;
        if (random_draw < cumulative_cdf) {
            return candidates[slot].token_id;
        }
    }
    return candidates[count - 1].token_id;
}

static int sample_with_scratch(const float *logits, int vocab_size,
                               const SampleConfig *config, uint64_t *rng_state,
                               TokenCandidate *scratch) {
    if (!requires_softmax_sampling(config)) {
        return sample_argmax(logits, vocab_size);
    }

    float inv_temperature = 1.0f / config->temperature;
    int   candidate_count = should_use_fast_topk(config, vocab_size)
                          ? prepare_fast_topk(logits, vocab_size, inv_temperature,
                                              config, scratch)
                          : prepare_full_vocab(logits, vocab_size, inv_temperature,
                                               config, scratch);
    if (candidate_count <= 0) {
        return sample_argmax(logits, vocab_size);
    }
    return sample_from_cdf(scratch, candidate_count, rng_state);
}

static void emit_decoded_token(const Tokenizer *tokenizer, int token_id,
                               SamplerTokenCallback on_token, void *user_data) {
    const char *piece = NULL;
    if (tokenizer && tokenizer->is_initialized && token_id >= 0) {
        piece = tokenizer_decode(tokenizer, (uint32_t)token_id);
    }
    on_token(piece, token_id, user_data);
}

static const float *prefill_context_window(
    const GPT2 *model, KVCache *cache, const Tokenizer *tokenizer,
    const int *prompt_tokens, int prompt_len, int fallback_seed_token,
    SamplerTokenCallback on_token, void *user_data, int *out_cache_pos) {
    int max_seq_len = model->config.max_seq_len;
    int vocab_size  = model->config.vocab_size;
    int cache_pos   = 0;

    if (prompt_tokens && prompt_len > 0) {
        for (int prompt_idx = 0; prompt_idx < prompt_len; prompt_idx++) {
            int token_id = prompt_tokens[prompt_idx];
            if (token_id < 0 || token_id >= vocab_size) return NULL;
        }

        int start_idx       = (prompt_len > max_seq_len) ? (prompt_len - max_seq_len) : 0;
        const float *logits = NULL;
        for (int prompt_idx = start_idx; prompt_idx < prompt_len; prompt_idx++) {
            int token_id = prompt_tokens[prompt_idx];
            logits = gpt2_forward_step(model, cache, token_id, cache_pos);
            if (!logits) return NULL;
            cache_pos++;
            emit_decoded_token(tokenizer, token_id, on_token, user_data);
        }
        *out_cache_pos = cache_pos;
        return logits;
    }

    const float *logits = gpt2_forward_step(model, cache, fallback_seed_token, cache_pos);
    if (!logits) return NULL;
    *out_cache_pos = cache_pos + 1;
    return logits;
}

static void stdout_token_callback(const char *piece, int token_id, void *user_data) {
    (void)user_data;
    if (piece != NULL) {
        tokenizer_safe_print(piece);
        fflush(stdout);
    } else {
        printf("%d ", token_id);
        fflush(stdout);
    }
}

int sampler_sample_token(const float *logits, int vocab_size,
                         const SampleConfig *config, uint64_t *rng_state) {
    if (!logits || vocab_size <= 0 || !config || !rng_state) {
        return LLM_TOKEN_ID_NONE;
    }
    if (!requires_softmax_sampling(config)) {
        return sample_argmax(logits, vocab_size);
    }

    size_t scratch_bytes    = sampler_scratch_capacity(config, vocab_size) *
                              sizeof(TokenCandidate);
    TokenCandidate *scratch = (TokenCandidate *)MALLOC_CHECK(scratch_bytes);
    int chosen_token        = sample_with_scratch(logits, vocab_size, config,
                                                  rng_state, scratch);
    free(scratch);
    return chosen_token;
}

void sampler_generate_with_callback(GPT2 *model, const Tokenizer *tokenizer,
                                    const int *prompt_tokens, int prompt_len,
                                    const SampleConfig *config,
                                    SamplerTokenCallback on_token, void *user_data) {
    if (!model || !model->params_memory || !gpt2_config_is_valid(&model->config) ||
        !config || config->max_new_tokens < 0 || !on_token ||
        prompt_len < 0 || (prompt_len > 0 && !prompt_tokens)) {
        return;
    }

    int  max_seq_len   = model->config.max_seq_len;
    int  vocab_size    = model->config.vocab_size;
    bool has_tokenizer = (tokenizer != NULL && tokenizer->is_initialized);
    int  stop_eot_id   = (has_tokenizer && tokenizer->eot_token >= 0 &&
                          tokenizer->eot_token < vocab_size)
                       ? tokenizer->eot_token
                       : LLM_TOKEN_ID_NONE;
    int  seed_token    = (stop_eot_id != LLM_TOKEN_ID_NONE)
                       ? stop_eot_id
                       : LLM_FALLBACK_EOT_TOKEN;

    KVCache cache = {0};
    if (kv_cache_init(&cache, model->config) != LLM_STATUS_OK) return;

    TokenCandidate *scratch = NULL;
    if (requires_softmax_sampling(config)) {
        size_t scratch_bytes = sampler_scratch_capacity(config, vocab_size) *
                               sizeof(TokenCandidate);
        scratch = (TokenCandidate *)MALLOC_CHECK(scratch_bytes);
    }

    int cache_pos = 0;
    const float *logits = prefill_context_window(
        model, &cache, tokenizer, prompt_tokens, prompt_len,
        seed_token, on_token, user_data, &cache_pos);

    uint64_t rng_state = config->seed;
    for (int step = 0; step < config->max_new_tokens && logits; step++) {
        if (signal_stop_requested()) break;

        int next_token = sample_with_scratch(logits, vocab_size, config,
                                             &rng_state, scratch);
        if (stop_eot_id != LLM_TOKEN_ID_NONE && next_token == stop_eot_id) {
            break;
        }
        emit_decoded_token(tokenizer, next_token, on_token, user_data);

        if (step + 1 >= config->max_new_tokens) break;
        if (cache_pos >= max_seq_len) {
            kv_cache_shift_left(&cache);
            cache_pos = max_seq_len - 1;
        }
        logits = gpt2_forward_step(model, &cache, next_token, cache_pos);
        cache_pos++;
    }

    free(scratch);
    kv_cache_free(&cache);
}

void sampler_generate(GPT2 *model, const Tokenizer *tokenizer,
                      const int *prompt_tokens, int prompt_len,
                      const SampleConfig *config) {
    if (!model || !config) return;

    sampler_generate_with_callback(model, tokenizer, prompt_tokens, prompt_len,
                                   config, stdout_token_callback, NULL);
    if (signal_stop_requested()) {
        printf("\n[Stopped generation gracefully]\n");
    } else {
        printf("\n");
    }
    fflush(stdout);
}
