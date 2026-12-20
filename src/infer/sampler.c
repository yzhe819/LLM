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

typedef struct { int id; float prob; } ProbIndex;

static int cmp_prob_desc(const void *a, const void *b) {
    const ProbIndex *pa = (const ProbIndex *)a, *pb = (const ProbIndex *)b;
    if (pa->prob != pb->prob) return (pa->prob > pb->prob) ? -1 : 1;
    return pa->id - pb->id;
}

static void normalize_probs(ProbIndex *items, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += items[i].prob;
    float inv = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
    for (int i = 0; i < n; i++) items[i].prob *= inv;
}

static int apply_top_p(const ProbIndex *items, int n, float top_p) {
    float cum = 0.0f;
    for (int i = 0; i < n; i++) {
        cum += items[i].prob;
        if (cum >= top_p) return i + 1;
    }
    return n;
}

static int select_top_k(const float *logits, int V, int k, ProbIndex *out) {
    int count = 0;
    for (int i = 0; i < V; i++) {
        float v = logits[i];
        if (count < k || v > out[k - 1].prob) {
            int pos = (count < k) ? count++ : (k - 1);
            while (pos > 0 && v > out[pos - 1].prob) { out[pos] = out[pos - 1]; pos--; }
            out[pos] = (ProbIndex){i, v};
        }
    }
    return count;
}

static int use_fast_topk(const SampleConfig *cfg, int V) {
    return cfg->top_k > 0 && cfg->top_k <= LLM_SAMPLER_FAST_TOPK_LIMIT && cfg->top_k < V;
}

static void print_token(const Tokenizer *tok, int id) {
    if (tok && tok->init_ok) tokenizer_safe_print(tokenizer_decode(tok, (uint32_t)id));
    else { printf("%d ", id); fflush(stdout); }
}

static int sample_with_scratch(const float *logits, int V, const SampleConfig *cfg,
                               uint64_t *rng, ProbIndex *items) {
    if (cfg->temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }

    float inv_t = 1.0f / cfg->temperature;
    int top_p = (cfg->top_p > 0.0f && cfg->top_p < 1.0f), count = V;

    if (use_fast_topk(cfg, V)) {
        count = select_top_k(logits, V, cfg->top_k, items);
        float maxv = items[0].prob * inv_t, inv_full = 1.0f;
        if (top_p) {
            float full_sum = 0.0f;
            for (int i = 0; i < V; i++) full_sum += expf(logits[i] * inv_t - maxv);
            if (full_sum > 0.0f) inv_full = 1.0f / full_sum;
        }
        for (int i = 0; i < count; i++) items[i].prob = expf(items[i].prob * inv_t - maxv) * inv_full;
        if (top_p) count = apply_top_p(items, count, cfg->top_p);
        normalize_probs(items, count);
    } else {
        float maxv = -FLT_MAX;
        for (int i = 0; i < V; i++) if (logits[i] * inv_t > maxv) maxv = logits[i] * inv_t;
        for (int i = 0; i < V; i++) items[i] = (ProbIndex){i, expf(logits[i] * inv_t - maxv)};
        normalize_probs(items, V);
        if ((cfg->top_k > 0 && cfg->top_k < V) || top_p) {
            qsort(items, (size_t)V, sizeof(ProbIndex), cmp_prob_desc);
            if (cfg->top_k > 0 && cfg->top_k < count) count = cfg->top_k;
            if (top_p) count = apply_top_p(items, count, cfg->top_p);
            normalize_probs(items, count);
        }
    }

    float coin = llm_rand_f32(rng), cdf = 0.0f;
    for (int i = 0; i < count; i++) {
        cdf += items[i].prob;
        if (coin < cdf) return items[i].id;
    }
    return items[count - 1].id;
}

int sampler_sample_token(const float *logits, int vocab_size,
                         const SampleConfig *cfg, uint64_t *rng_state) {
    if (!logits || vocab_size <= 0 || !cfg || !rng_state) return -1;
    if (cfg->temperature <= 0.0f) return sample_with_scratch(logits, vocab_size, cfg, rng_state, NULL);
    int slen = use_fast_topk(cfg, vocab_size) ? cfg->top_k : vocab_size;
    ProbIndex *items = (ProbIndex *)MALLOC_CHECK((size_t)slen * sizeof(ProbIndex));
    int chosen = sample_with_scratch(logits, vocab_size, cfg, rng_state, items);
    free(items);
    return chosen;
}

void sampler_generate(GPT2 *model, const Tokenizer *tok,
                      const int *prompt_tokens, int prompt_len, const SampleConfig *cfg) {
    if (!model || !cfg) return;
    int maxT = model->config.max_seq_len, V = model->config.vocab_size, pos = 0;
    KVCache cache;
    if (kv_cache_init(&cache, model->config) != 0) return;

    ProbIndex *scratch = NULL;
    if (cfg->temperature > 0.0f) {
        int slen = use_fast_topk(cfg, V) ? cfg->top_k : V;
        scratch = (ProbIndex *)MALLOC_CHECK((size_t)slen * sizeof(ProbIndex));
    }

    const float *logits = NULL;
    if (prompt_tokens && prompt_len > 0) {
        int start = (prompt_len > maxT) ? (prompt_len - maxT) : 0;
        for (int i = start; i < prompt_len; i++) {
            print_token(tok, prompt_tokens[i]);
            logits = gpt2_forward_step(model, &cache, prompt_tokens[i], pos++);
            if (!logits) break;
        }
    } else {
        int seed_tok = (tok && tok->init_ok && tok->eot_token >= 0 && tok->eot_token < V) ? tok->eot_token : 0;
        logits = gpt2_forward_step(model, &cache, seed_tok, pos++);
    }

    uint64_t rng = cfg->seed;
    for (int step = 0; step < cfg->max_new_tokens && logits; step++) {
        if (signal_stop_requested()) { printf("\n[Stopped generation gracefully]\n"); break; }
        int next = sample_with_scratch(logits, V, cfg, &rng, scratch);
        if (tok && tok->init_ok && next == tok->eot_token) break;
        print_token(tok, next);
        if (pos >= maxT) { kv_cache_shift_left(&cache); pos = maxT - 1; }
        logits = gpt2_forward_step(model, &cache, next, pos++);
    }
    printf("\n");
    free(scratch);
    kv_cache_free(&cache);
}
