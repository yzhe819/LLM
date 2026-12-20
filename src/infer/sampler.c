#include "sampler.h"
#include "kv_cache.h"
#include "signal_handler.h"
#include "utils.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/*
 * Fast Autoregressive Text Sampler (KV-Cached + Reusable Scratch + Fast Top-K/Top-P)
 */

typedef struct {
    int   id;
    float prob;
} ProbIndex;

static int compare_prob_desc(const void *a, const void *b) {
    const ProbIndex *pa = (const ProbIndex *)a;
    const ProbIndex *pb = (const ProbIndex *)b;
    if (pa->prob != pb->prob) return (pa->prob > pb->prob) ? -1 : 1;
    return pa->id - pb->id;
}

static void normalize_probs(ProbIndex *items, int count) {
    float sum = 0.0f;
    for (int i = 0; i < count; i++) sum += items[i].prob;
    float inv = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
    for (int i = 0; i < count; i++) items[i].prob *= inv;
}

/* Trim sorted descending probabilities to the smallest nucleus with cumsum >= top_p. */
static int apply_top_p_cutoff(const ProbIndex *items, int count, float top_p) {
    float cum = 0.0f;
    for (int i = 0; i < count; i++) {
        cum += items[i].prob;
        if (cum >= top_p) return i + 1;
    }
    return count;
}

static void print_token(const Tokenizer *tok, int token_id) {
    if (tok && tok->init_ok) {
        tokenizer_safe_print(tokenizer_decode(tok, (uint32_t)token_id));
    } else {
        printf("%d ", token_id);
        fflush(stdout);
    }
}

/* Fast O(V * K) top-K extraction on raw logits (avoids full O(V log V) qsort). */
static int select_top_k_logits(const float *logits, int vocab_size, int k, ProbIndex *out) {
    int count = 0;
    for (int i = 0; i < vocab_size; i++) {
        float val = logits[i];
        if (count < k || val > out[k - 1].prob) {
            int pos = (count < k) ? count++ : (k - 1);
            while (pos > 0 && val > out[pos - 1].prob) {
                out[pos] = out[pos - 1];
                pos--;
            }
            out[pos].id   = i;
            out[pos].prob = val;
        }
    }
    return count;
}

static int can_use_fast_topk(const SampleConfig *cfg, int vocab_size) {
    return (cfg->top_k > 0 && cfg->top_k <= LLM_SAMPLER_FAST_TOPK_LIMIT &&
            cfg->top_k < vocab_size);
}

static int sample_with_scratch(const float *logits, int vocab_size,
                               const SampleConfig *cfg, uint64_t *rng_state,
                               ProbIndex *items) {
    if (cfg->temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < vocab_size; i++) {
            if (logits[i] > logits[best]) best = i;
        }
        return best;
    }

    float inv_temp = 1.0f / cfg->temperature;
    int use_top_p  = (cfg->top_p > 0.0f && cfg->top_p < 1.0f);
    int count      = vocab_size;

    if (can_use_fast_topk(cfg, vocab_size)) {
        count = select_top_k_logits(logits, vocab_size, cfg->top_k, items);
        float maxval = items[0].prob * inv_temp;

        if (use_top_p) {
            /* Exact full-vocab denominator so nucleus cutoff matches full-sort top-P */
            float full_sum = 0.0f;
            for (int i = 0; i < vocab_size; i++) {
                full_sum += expf(logits[i] * inv_temp - maxval);
            }
            float inv_full = (full_sum > 0.0f) ? (1.0f / full_sum) : 1.0f;
            for (int i = 0; i < count; i++) {
                items[i].prob = expf(items[i].prob * inv_temp - maxval) * inv_full;
            }
            count = apply_top_p_cutoff(items, count, cfg->top_p);
        } else {
            for (int i = 0; i < count; i++) {
                items[i].prob = expf(items[i].prob * inv_temp - maxval);
            }
        }
        normalize_probs(items, count);
    } else {
        float maxval = -FLT_MAX;
        for (int i = 0; i < vocab_size; i++) {
            float v = logits[i] * inv_temp;
            if (v > maxval) maxval = v;
        }
        for (int i = 0; i < vocab_size; i++) {
            items[i].id   = i;
            items[i].prob = expf(logits[i] * inv_temp - maxval);
        }
        normalize_probs(items, vocab_size);

        int need_sort = (cfg->top_k > 0 && cfg->top_k < vocab_size) || use_top_p;
        if (need_sort) {
            qsort(items, (size_t)vocab_size, sizeof(ProbIndex), compare_prob_desc);
            if (cfg->top_k > 0 && cfg->top_k < count) count = cfg->top_k;
            if (use_top_p) count = apply_top_p_cutoff(items, count, cfg->top_p);
            normalize_probs(items, count);
        }
    }

    float coin = llm_rand_f32(rng_state);
    float cdf = 0.0f;
    int chosen = items[count - 1].id;
    for (int i = 0; i < count; i++) {
        cdf += items[i].prob;
        if (coin < cdf) {
            chosen = items[i].id;
            break;
        }
    }
    return chosen;
}

int sampler_sample_token(const float *logits, int vocab_size,
                         const SampleConfig *cfg, uint64_t *rng_state) {
    if (cfg->temperature <= 0.0f) {
        return sample_with_scratch(logits, vocab_size, cfg, rng_state, NULL);
    }
    int scratch_len = can_use_fast_topk(cfg, vocab_size) ? cfg->top_k : vocab_size;
    ProbIndex *items = (ProbIndex *)MALLOC_CHECK((size_t)scratch_len * sizeof(ProbIndex));
    int chosen = sample_with_scratch(logits, vocab_size, cfg, rng_state, items);
    free(items);
    return chosen;
}

void sampler_generate(GPT2 *model, const Tokenizer *tok,
                      const int *prompt_tokens, int prompt_len,
                      const SampleConfig *cfg) {
    int maxT = model->config.max_seq_len;
    int V    = model->config.vocab_size;

    KVCache cache;
    if (kv_cache_init(&cache, model->config) != 0) return;

    /* Single reusable sampling scratch buffer (sized to K when fast top-K applies) */
    ProbIndex *scratch = NULL;
    if (cfg->temperature > 0.0f) {
        int scratch_len = can_use_fast_topk(cfg, V) ? cfg->top_k : V;
        scratch = (ProbIndex *)MALLOC_CHECK((size_t)scratch_len * sizeof(ProbIndex));
    }

    const float *logits = NULL;
    int pos = 0;

    /* 1. Prefill prompt tokens (or EOT seed) into KV cache */
    if (prompt_tokens != NULL && prompt_len > 0) {
        int start = (prompt_len > maxT) ? (prompt_len - maxT) : 0;
        for (int i = start; i < prompt_len; i++) {
            print_token(tok, prompt_tokens[i]);
            logits = gpt2_forward_step(model, &cache, prompt_tokens[i], pos++);
            if (!logits) break;
        }
    } else {
        int start_tok = (tok && tok->init_ok && tok->eot_token >= 0 && tok->eot_token < V)
                      ? tok->eot_token : 0;
        logits = gpt2_forward_step(model, &cache, start_tok, pos++);
    }

    /* 2. Incremental O(T)-per-token autoregressive generation */
    uint64_t rng = cfg->seed;
    for (int step = 0; step < cfg->max_new_tokens && logits != NULL; step++) {
        if (signal_stop_requested()) {
            printf("\n[Stopped generation gracefully]\n");
            break;
        }

        int next_token = sample_with_scratch(logits, V, cfg, &rng, scratch);
        if (tok && tok->init_ok && next_token == tok->eot_token) break;
        print_token(tok, next_token);

        /* Sliding window when sequence reaches max_seq_len */
        if (pos >= maxT) {
            kv_cache_shift_left(&cache);
            pos = maxT - 1;
        }
        logits = gpt2_forward_step(model, &cache, next_token, pos++);
    }

    printf("\n");
    free(scratch);
    kv_cache_free(&cache);
}
