#include "sampler.h"
#include "kv_cache.h"
#include "signal_handler.h"
#include "utils.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>

/*
 * Autoregressive KV-Cached Text Sampler
 *
 * Supports greedy decoding (temperature == 0) and temperature-scaled softmax
 * with optional Top-K and Top-P (nucleus) truncation. When 0 < top_k <= 64,
 * extracts Top-K in O(V * K) without sorting the full vocabulary while still
 * computing the exact full-vocab softmax denominator when Top-P is active.
 */

typedef struct {
    int   id;
    float prob;
} ProbIndex;

static int cmp_prob_desc(const void *a, const void *b) {
    const ProbIndex *pa = (const ProbIndex *)a;
    const ProbIndex *pb = (const ProbIndex *)b;
    if (pa->prob != pb->prob) {
        return (pa->prob > pb->prob) ? -1 : 1;
    }
    return pa->id - pb->id;
}

static int argmax_token(const float *logits, int vocab_size) {
    int best_id = 0;
    for (int i = 1; i < vocab_size; i++) {
        if (logits[i] > logits[best_id]) {
            best_id = i;
        }
    }
    return best_id;
}

static void normalize_probs(ProbIndex *items, int count) {
    float sum = 0.0f;
    for (int i = 0; i < count; i++) {
        sum += items[i].prob;
    }
    float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
    for (int i = 0; i < count; i++) {
        items[i].prob *= inv_sum;
    }
}

static int apply_top_p(const ProbIndex *items, int count, float top_p) {
    float cumulative = 0.0f;
    for (int i = 0; i < count; i++) {
        cumulative += items[i].prob;
        if (cumulative >= top_p) {
            return i + 1;
        }
    }
    return count;
}

static int select_top_k(const float *logits, int vocab_size, int k, ProbIndex *out) {
    int count = 0;
    for (int i = 0; i < vocab_size; i++) {
        float score = logits[i];
        if (count < k || score > out[k - 1].prob) {
            int pos = (count < k) ? count++ : (k - 1);
            while (pos > 0 && score > out[pos - 1].prob) {
                out[pos] = out[pos - 1];
                pos--;
            }
            out[pos].id   = i;
            out[pos].prob = score;
        }
    }
    return count;
}

static int use_fast_topk(const SampleConfig *cfg, int vocab_size) {
    return cfg->top_k > 0
        && cfg->top_k <= LLM_SAMPLER_FAST_TOPK_LIMIT
        && cfg->top_k < vocab_size;
}

/* Fast O(V * K) path when top_k is small: no full-vocabulary sort needed. */
static int prepare_fast_topk(const float *logits, int vocab_size,
                             const SampleConfig *cfg, ProbIndex *items) {
    float inv_temp = 1.0f / cfg->temperature;
    int   use_top_p = (cfg->top_p > 0.0f && cfg->top_p < 1.0f);

    int   count     = select_top_k(logits, vocab_size, cfg->top_k, items);
    float max_logit = items[0].prob * inv_temp;
    float inv_full  = 1.0f;

    if (use_top_p) {
        float full_sum = 0.0f;
        for (int i = 0; i < vocab_size; i++) {
            full_sum += expf(logits[i] * inv_temp - max_logit);
        }
        if (full_sum > 0.0f) {
            inv_full = 1.0f / full_sum;
        }
    }

    for (int i = 0; i < count; i++) {
        items[i].prob = expf(items[i].prob * inv_temp - max_logit) * inv_full;
    }
    if (use_top_p) {
        count = apply_top_p(items, count, cfg->top_p);
    }
    normalize_probs(items, count);
    return count;
}

/* General path: full-vocab softmax, followed by optional Top-K and Top-P sorting. */
static int prepare_full_vocab(const float *logits, int vocab_size,
                              const SampleConfig *cfg, ProbIndex *items) {
    float inv_temp  = 1.0f / cfg->temperature;
    int   use_top_k = (cfg->top_k > 0 && cfg->top_k < vocab_size);
    int   use_top_p = (cfg->top_p > 0.0f && cfg->top_p < 1.0f);

    float max_logit = -FLT_MAX;
    for (int i = 0; i < vocab_size; i++) {
        float scaled = logits[i] * inv_temp;
        if (scaled > max_logit) {
            max_logit = scaled;
        }
    }

    for (int i = 0; i < vocab_size; i++) {
        items[i].id   = i;
        items[i].prob = expf(logits[i] * inv_temp - max_logit);
    }
    normalize_probs(items, vocab_size);

    int count = vocab_size;
    if (use_top_k || use_top_p) {
        qsort(items, (size_t)vocab_size, sizeof(ProbIndex), cmp_prob_desc);
        if (use_top_k && cfg->top_k < count) {
            count = cfg->top_k;
        }
        if (use_top_p) {
            count = apply_top_p(items, count, cfg->top_p);
        }
        normalize_probs(items, count);
    }
    return count;
}

static int sample_from_cdf(const ProbIndex *items, int count, uint64_t *rng_state) {
    float coin = llm_rand_f32(rng_state);
    float cdf  = 0.0f;
    for (int i = 0; i < count; i++) {
        cdf += items[i].prob;
        if (coin < cdf) {
            return items[i].id;
        }
    }
    return items[count - 1].id;
}

static int sample_with_scratch(const float *logits, int vocab_size,
                               const SampleConfig *cfg, uint64_t *rng_state,
                               ProbIndex *scratch) {
    if (cfg->temperature <= 0.0f) {
        return argmax_token(logits, vocab_size);
    }

    int count = use_fast_topk(cfg, vocab_size)
              ? prepare_fast_topk(logits, vocab_size, cfg, scratch)
              : prepare_full_vocab(logits, vocab_size, cfg, scratch);
    return sample_from_cdf(scratch, count, rng_state);
}

static void print_token(const Tokenizer *tok, int token_id) {
    if (tok && tok->init_ok) {
        tokenizer_safe_print(tokenizer_decode(tok, (uint32_t)token_id));
    } else {
        printf("%d ", token_id);
        fflush(stdout);
    }
}

int sampler_sample_token(const float *logits, int vocab_size,
                         const SampleConfig *cfg, uint64_t *rng_state) {
    if (!logits || vocab_size <= 0 || !cfg || !rng_state) return -1;

    if (cfg->temperature <= 0.0f) {
        return argmax_token(logits, vocab_size);
    }

    int scratch_len = use_fast_topk(cfg, vocab_size) ? cfg->top_k : vocab_size;
    ProbIndex *scratch = (ProbIndex *)MALLOC_CHECK((size_t)scratch_len * sizeof(ProbIndex));
    int chosen = sample_with_scratch(logits, vocab_size, cfg, rng_state, scratch);
    free(scratch);
    return chosen;
}

void sampler_generate(GPT2 *model, const Tokenizer *tok,
                      const int *prompt_tokens, int prompt_len,
                      const SampleConfig *cfg) {
    if (!model || !cfg) return;

    int maxT = model->config.max_seq_len;
    int V    = model->config.vocab_size;
    int pos  = 0;

    KVCache cache;
    if (kv_cache_init(&cache, model->config) != 0) return;

    ProbIndex *scratch = NULL;
    if (cfg->temperature > 0.0f) {
        int scratch_len = use_fast_topk(cfg, V) ? cfg->top_k : V;
        scratch = (ProbIndex *)MALLOC_CHECK((size_t)scratch_len * sizeof(ProbIndex));
    }

    /* Prefill prompt tokens (or a single EOT seed token when no prompt is given). */
    const float *logits = NULL;
    if (prompt_tokens && prompt_len > 0) {
        int start = (prompt_len > maxT) ? (prompt_len - maxT) : 0;
        for (int i = start; i < prompt_len; i++) {
            print_token(tok, prompt_tokens[i]);
            logits = gpt2_forward_step(model, &cache, prompt_tokens[i], pos);
            pos++;
            if (!logits) break;
        }
    } else {
        int seed_tok = 0;
        if (tok && tok->init_ok && tok->eot_token >= 0 && tok->eot_token < V) {
            seed_tok = tok->eot_token;
        }
        logits = gpt2_forward_step(model, &cache, seed_tok, pos);
        pos++;
    }

    /* Autoregressive decode loop with sliding KV window when context reaches maxT. */
    uint64_t rng_state = cfg->seed;
    for (int step = 0; step < cfg->max_new_tokens && logits; step++) {
        if (signal_stop_requested()) {
            printf("\n[Stopped generation gracefully]\n");
            break;
        }

        int next_token = sample_with_scratch(logits, V, cfg, &rng_state, scratch);
        if (tok && tok->init_ok && next_token == tok->eot_token) {
            break;
        }

        print_token(tok, next_token);
        if (pos >= maxT) {
            kv_cache_shift_left(&cache);
            pos = maxT - 1;
        }
        logits = gpt2_forward_step(model, &cache, next_token, pos);
        pos++;
    }

    printf("\n");
    free(scratch);
    kv_cache_free(&cache);
}
