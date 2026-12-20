#include "sampler.h"
#include "signal_handler.h"
#include "utils.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Autoregressive Text Sampler
 *
 * Supports:
 *   - Greedy decoding (temperature <= 0)
 *   - Temperature scaling
 *   - Top-K truncation
 *   - Top-P (nucleus) truncation
 */

typedef struct {
    int   id;
    float prob;
} ProbIndex;

static int compare_prob_desc(const void *a, const void *b) {
    const ProbIndex *pa = (const ProbIndex *)a;
    const ProbIndex *pb = (const ProbIndex *)b;
    if (pa->prob > pb->prob) return -1;
    if (pa->prob < pb->prob) return 1;
    return pa->id - pb->id;
}

int sampler_sample_token(const float *logits, int vocab_size,
                         const SampleConfig *cfg, uint64_t *rng_state) {
    /* Greedy argmax when temperature <= 0 */
    if (cfg->temperature <= 0.0f) {
        int best_id = 0;
        float best_val = logits[0];
        for (int i = 1; i < vocab_size; i++) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_id = i;
            }
        }
        return best_id;
    }

    float inv_temp = 1.0f / cfg->temperature;

    /* Numerically stable temperature-scaled softmax */
    float maxval = -FLT_MAX;
    for (int i = 0; i < vocab_size; i++) {
        float v = logits[i] * inv_temp;
        if (v > maxval) maxval = v;
    }

    ProbIndex *items = (ProbIndex *)MALLOC_CHECK((size_t)vocab_size * sizeof(ProbIndex));
    float sum = 0.0f;
    for (int i = 0; i < vocab_size; i++) {
        float p = expf(logits[i] * inv_temp - maxval);
        items[i].id = i;
        items[i].prob = p;
        sum += p;
    }
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < vocab_size; i++) {
        items[i].prob *= inv_sum;
    }

    int count = vocab_size;
    int need_sort = (cfg->top_k > 0 && cfg->top_k < vocab_size)
                 || (cfg->top_p > 0.0f && cfg->top_p < 1.0f);

    if (need_sort) {
        qsort(items, (size_t)vocab_size, sizeof(ProbIndex), compare_prob_desc);

        /* Apply top-k cutoff */
        if (cfg->top_k > 0 && cfg->top_k < count) {
            count = cfg->top_k;
        }

        /* Apply top-p (nucleus) cutoff */
        if (cfg->top_p > 0.0f && cfg->top_p < 1.0f) {
            float cumulative = 0.0f;
            int cutoff = count;
            for (int i = 0; i < count; i++) {
                cumulative += items[i].prob;
                if (cumulative >= cfg->top_p) {
                    cutoff = i + 1;
                    break;
                }
            }
            count = cutoff;
        }

        /* Renormalize truncated distribution */
        float trunc_sum = 0.0f;
        for (int i = 0; i < count; i++) {
            trunc_sum += items[i].prob;
        }
        float inv_trunc = (trunc_sum > 0.0f) ? (1.0f / trunc_sum) : 1.0f;
        for (int i = 0; i < count; i++) {
            items[i].prob *= inv_trunc;
        }
    }

    /* Sample from categorical distribution using inverse CDF */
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
        /* If prompt exceeds max_seq_len, keep the most recent max_seq_len tokens */
        int start = (prompt_len > maxT) ? (prompt_len - maxT) : 0;
        ctx_len = prompt_len - start;
        for (int i = 0; i < ctx_len; i++) {
            ctx[i] = prompt_tokens[start + i];
        }
        /* Echo prompt tokens */
        for (int i = 0; i < ctx_len; i++) {
            if (tok && tok->init_ok) {
                tokenizer_safe_print(tokenizer_decode(tok, (uint32_t)ctx[i]));
            } else {
                printf("%d ", ctx[i]);
            }
        }
    } else {
        int start_tok = (tok && tok->init_ok && tok->eot_token >= 0 && tok->eot_token < V)
                      ? tok->eot_token : 0;
        ctx[0] = start_tok;
        ctx_len = 1;
    }

    uint64_t rng = cfg->seed;
    for (int step = 0; step < cfg->max_new_tokens; step++) {
        if (signal_stop_requested()) {
            printf("\n[Stopped generation gracefully]\n");
            break;
        }

        /* Run forward pass on current context (B = 1, T = ctx_len) */
        gpt2_forward(model, ctx, NULL, 1, ctx_len);

        /* Extract logits for the final position (ctx_len - 1) */
        const float *last_logits = model->acts.logits + (size_t)(ctx_len - 1) * Vp;
        int next_token = sampler_sample_token(last_logits, V, cfg, &rng);

        /* Stop cleanly on EOT token if tokenizer defines one */
        if (tok && tok->init_ok && next_token == tok->eot_token) {
            break;
        }

        /* Print decoded token immediately */
        if (tok && tok->init_ok) {
            tokenizer_safe_print(tokenizer_decode(tok, (uint32_t)next_token));
        } else {
            printf("%d ", next_token);
            fflush(stdout);
        }

        /* Append next_token (with sliding window if context hits max_seq_len) */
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
