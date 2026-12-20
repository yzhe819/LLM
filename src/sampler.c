#include "sampler.h"
#include "signal_handler.h"
#include "utils.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Autoregressive Text Sampler (greedy, temperature, top-k, top-p)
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
    if (cfg->temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < vocab_size; i++) {
            if (logits[i] > logits[best]) best = i;
        }
        return best;
    }

    float inv_temp = 1.0f / cfg->temperature;
    float maxval = -FLT_MAX;
    for (int i = 0; i < vocab_size; i++) {
        float v = logits[i] * inv_temp;
        if (v > maxval) maxval = v;
    }

    ProbIndex *items = (ProbIndex *)MALLOC_CHECK((size_t)vocab_size * sizeof(ProbIndex));
    for (int i = 0; i < vocab_size; i++) {
        items[i].id   = i;
        items[i].prob = expf(logits[i] * inv_temp - maxval);
    }
    normalize_probs(items, vocab_size);

    int count = vocab_size;
    int need_sort = (cfg->top_k > 0 && cfg->top_k < vocab_size)
                 || (cfg->top_p > 0.0f && cfg->top_p < 1.0f);

    if (need_sort) {
        qsort(items, (size_t)vocab_size, sizeof(ProbIndex), compare_prob_desc);
        if (cfg->top_k > 0 && cfg->top_k < count) count = cfg->top_k;

        if (cfg->top_p > 0.0f && cfg->top_p < 1.0f) {
            float cum = 0.0f;
            for (int i = 0; i < count; i++) {
                cum += items[i].prob;
                if (cum >= cfg->top_p) {
                    count = i + 1;
                    break;
                }
            }
        }
        normalize_probs(items, count);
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

    free(items);
    return chosen;
}

void sampler_generate(GPT2 *model, const Tokenizer *tok,
                      const int *prompt_tokens, int prompt_len,
                      const SampleConfig *cfg) {
    int maxT = model->config.max_seq_len;
    int V    = model->config.vocab_size;
    int Vp   = model->config.padded_vocab_size;

    int *ctx = (int *)CALLOC_CHECK((size_t)maxT, sizeof(int));
    int ctx_len = 0;

    if (prompt_tokens != NULL && prompt_len > 0) {
        int start = (prompt_len > maxT) ? (prompt_len - maxT) : 0;
        ctx_len = prompt_len - start;
        memcpy(ctx, prompt_tokens + start, (size_t)ctx_len * sizeof(int));
        for (int i = 0; i < ctx_len; i++) print_token(tok, ctx[i]);
    } else {
        ctx[0] = (tok && tok->init_ok && tok->eot_token >= 0 && tok->eot_token < V)
               ? tok->eot_token : 0;
        ctx_len = 1;
    }

    uint64_t rng = cfg->seed;
    for (int step = 0; step < cfg->max_new_tokens; step++) {
        if (signal_stop_requested()) {
            printf("\n[Stopped generation gracefully]\n");
            break;
        }

        if (gpt2_forward(model, ctx, NULL, 1, ctx_len) != 0) break;
        const float *last_logits = model->acts.logits + (size_t)(ctx_len - 1) * Vp;
        int next_token = sampler_sample_token(last_logits, V, cfg, &rng);

        if (tok && tok->init_ok && next_token == tok->eot_token) break;
        print_token(tok, next_token);

        if (ctx_len < maxT) {
            ctx[ctx_len++] = next_token;
        } else {
            memmove(ctx, ctx + 1, (size_t)(maxT - 1) * sizeof(int));
            ctx[maxT - 1] = next_token;
        }
    }

    printf("\n");
    free(ctx);
}
