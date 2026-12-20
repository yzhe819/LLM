#include "layers.h"
#include "constants.h"
#include "parallel.h"

#include <float.h>
#include <math.h>
#include <string.h>

#if defined(USE_ACCELERATE)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#endif

/*
 * Layer 7: Softmax & Cross-Entropy Loss (padded-vocabulary aware)
 *
 * Softmax runs over real vocabulary [0, vocab_size); padded slots [vocab_size, padded_vocab_size)
 * receive zero probability and zero gradient.
 * Standalone API: softmax_forward, cross_entropy_forward, cross_entropy_softmax_backward
 *                 (accumulates += into grad_logits[0..vocab_size), zeros padded tail).
 * Fused API     : cross_entropy_logits_forward and cross_entropy_logits_backward avoid
 *                 allocating an intermediate (B, T, Vp) probability buffer;
 *                 cross_entropy_logits_backward overwrites (=) grad_logits across [0..Vp).
 */

static float find_row_max(const float *values, int count) {
    float max_val = -FLT_MAX;
    for (int idx = 0; idx < count; idx++) {
        if (values[idx] > max_val) max_val = values[idx];
    }
    return max_val;
}

/* Compute output[0..count-1] = exp(logits[0..count-1] - max_val) and return sum(output). */
static float exp_shifted_row(float *output, const float *logits, int count, float max_val) {
    float exp_sum = 0.0f;
#if defined(USE_ACCELERATE)
    for (int idx = 0; idx < count; idx++) {
        output[idx] = logits[idx] - max_val;
    }
    vvexpf(output, output, &count);
    for (int idx = 0; idx < count; idx++) {
        exp_sum += output[idx];
    }
#else
    for (int idx = 0; idx < count; idx++) {
        float exp_val = expf(logits[idx] - max_val);
        output[idx]   = exp_val;
        exp_sum      += exp_val;
    }
#endif
    return exp_sum;
}

typedef struct {
    float       *probs;
    const float *logits;
    int          vocab_size;
    int          padded_vocab_size;
} SoftmaxForwardCtx;

static void softmax_forward_worker(size_t start_token, size_t end_token,
                                   int worker_id, void *raw_context) {
    (void)worker_id;
    const SoftmaxForwardCtx *ctx = (const SoftmaxForwardCtx *)raw_context;
    int    vocab_size        = ctx->vocab_size;
    int    padded_vocab_size = ctx->padded_vocab_size;
    size_t row_stride        = (size_t)padded_vocab_size;

    for (size_t token_idx = start_token; token_idx < end_token; token_idx++) {
        const float *logits_row = ctx->logits + token_idx * row_stride;
        float       *probs_row  = ctx->probs + token_idx * row_stride;

        float max_logit = find_row_max(logits_row, vocab_size);
        float exp_sum   = exp_shifted_row(probs_row, logits_row, vocab_size, max_logit);
        float inv_sum   = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;

        for (int vocab_idx = 0; vocab_idx < vocab_size; vocab_idx++) {
            probs_row[vocab_idx] *= inv_sum;
        }
        if (padded_vocab_size > vocab_size) {
            size_t pad_count = (size_t)(padded_vocab_size - vocab_size);
            memset(probs_row + vocab_size, 0, pad_count * sizeof(float));
        }
    }
}

void softmax_forward(float *probs, const float *logits,
                     int batch_size, int seq_len, int vocab_size, int padded_vocab_size) {
    if (batch_size <= 0 || seq_len <= 0 || vocab_size <= 0 || padded_vocab_size < vocab_size) {
        return;
    }

    size_t num_tokens = (size_t)batch_size * (size_t)seq_len;
    SoftmaxForwardCtx ctx = {
        .probs             = probs,
        .logits            = logits,
        .vocab_size        = vocab_size,
        .padded_vocab_size = padded_vocab_size
    };
    size_t min_rows = llm_parallel_min_rows((size_t)vocab_size);
    llm_parallel_for(num_tokens, min_rows, softmax_forward_worker, &ctx);
}

void cross_entropy_forward(float *losses, const float *probs, const int *targets,
                           int batch_size, int seq_len, int padded_vocab_size) {
    if (batch_size <= 0 || seq_len <= 0 || padded_vocab_size <= 0) return;

    size_t num_tokens = (size_t)batch_size * (size_t)seq_len;
    size_t row_stride = (size_t)padded_vocab_size;

    for (size_t token_idx = 0; token_idx < num_tokens; token_idx++) {
        int target_token = targets[token_idx];
        if (target_token < 0 || target_token >= padded_vocab_size) continue;

        float target_prob = probs[token_idx * row_stride + (size_t)target_token];
        if (target_prob < LLM_LOSS_PROB_EPSILON) target_prob = LLM_LOSS_PROB_EPSILON;
        losses[token_idx] = -logf(target_prob);
    }
}

typedef struct {
    float       *grad_logits;
    const float *grad_losses;
    const float *probs;
    const int   *targets;
    int          vocab_size;
    int          padded_vocab_size;
} CrossEntropyProbBackwardCtx;

static void cross_entropy_prob_backward_worker(size_t start_token, size_t end_token,
                                               int worker_id, void *raw_context) {
    (void)worker_id;
    const CrossEntropyProbBackwardCtx *ctx = (const CrossEntropyProbBackwardCtx *)raw_context;
    int    vocab_size        = ctx->vocab_size;
    int    padded_vocab_size = ctx->padded_vocab_size;
    size_t row_stride        = (size_t)padded_vocab_size;

    for (size_t token_idx = start_token; token_idx < end_token; token_idx++) {
        float       *grad_logits_row = ctx->grad_logits + token_idx * row_stride;
        const float *probs_row       = ctx->probs + token_idx * row_stride;
        float        grad_loss       = ctx->grad_losses[token_idx];
        int          target_token    = ctx->targets[token_idx];

        for (int vocab_idx = 0; vocab_idx < vocab_size; vocab_idx++) {
            grad_logits_row[vocab_idx] += probs_row[vocab_idx] * grad_loss;
        }
        if (target_token >= 0 && target_token < vocab_size) {
            grad_logits_row[target_token] -= grad_loss;
        }
        if (padded_vocab_size > vocab_size) {
            size_t pad_count = (size_t)(padded_vocab_size - vocab_size);
            memset(grad_logits_row + vocab_size, 0, pad_count * sizeof(float));
        }
    }
}

void cross_entropy_softmax_backward(float *grad_logits, const float *grad_losses,
                                    const float *probs, const int *targets,
                                    int batch_size, int seq_len,
                                    int vocab_size, int padded_vocab_size) {
    if (batch_size <= 0 || seq_len <= 0 || vocab_size <= 0 || padded_vocab_size < vocab_size) {
        return;
    }

    size_t num_tokens = (size_t)batch_size * (size_t)seq_len;
    CrossEntropyProbBackwardCtx ctx = {
        .grad_logits       = grad_logits,
        .grad_losses       = grad_losses,
        .probs             = probs,
        .targets           = targets,
        .vocab_size        = vocab_size,
        .padded_vocab_size = padded_vocab_size
    };
    size_t min_rows = llm_parallel_min_rows((size_t)vocab_size);
    llm_parallel_for(num_tokens, min_rows, cross_entropy_prob_backward_worker, &ctx);
}

typedef struct {
    float       *losses;
    const float *logits;
    const int   *targets;
    int          vocab_size;
    int          padded_vocab_size;
} CrossEntropyLogitsForwardCtx;

static void cross_entropy_logits_forward_worker(size_t start_token, size_t end_token,
                                                int worker_id, void *raw_context) {
    (void)worker_id;
    const CrossEntropyLogitsForwardCtx *ctx = (const CrossEntropyLogitsForwardCtx *)raw_context;
    int    vocab_size        = ctx->vocab_size;
    int    padded_vocab_size = ctx->padded_vocab_size;
    size_t row_stride        = (size_t)padded_vocab_size;
    float  exp_tile[LLM_VECTOR_TILE_SIZE];

    for (size_t token_idx = start_token; token_idx < end_token; token_idx++) {
        const float *logits_row   = ctx->logits + token_idx * row_stride;
        int          target_token = ctx->targets[token_idx];
        if (target_token < 0 || target_token >= vocab_size) continue;

        float max_logit = find_row_max(logits_row, vocab_size);
        float sum_exp   = 0.0f;

        /* Tiled log-sum-exp keeps working memory in L1 cache without a (B, T, Vp) probs arena. */
        for (int tile_base = 0; tile_base < vocab_size; tile_base += LLM_VECTOR_TILE_SIZE) {
            int remaining = vocab_size - tile_base;
            int tile_len  = (remaining < LLM_VECTOR_TILE_SIZE) ? remaining : LLM_VECTOR_TILE_SIZE;
            sum_exp += exp_shifted_row(exp_tile, logits_row + tile_base, tile_len, max_logit);
        }

        ctx->losses[token_idx] = (max_logit - logits_row[target_token]) + logf(sum_exp);
    }
}

void cross_entropy_logits_forward(float *losses, const float *logits, const int *targets,
                                  int batch_size, int seq_len,
                                  int vocab_size, int padded_vocab_size) {
    if (batch_size <= 0 || seq_len <= 0 || vocab_size <= 0 || padded_vocab_size < vocab_size) {
        return;
    }

    size_t num_tokens = (size_t)batch_size * (size_t)seq_len;
    CrossEntropyLogitsForwardCtx ctx = {
        .losses            = losses,
        .logits            = logits,
        .targets           = targets,
        .vocab_size        = vocab_size,
        .padded_vocab_size = padded_vocab_size
    };
    size_t min_rows = llm_parallel_min_rows((size_t)vocab_size);
    llm_parallel_for(num_tokens, min_rows, cross_entropy_logits_forward_worker, &ctx);
}

typedef struct {
    float       *grad_logits;
    const float *grad_losses;
    const float *logits;
    const int   *targets;
    int          vocab_size;
    int          padded_vocab_size;
} CrossEntropyLogitsBackwardCtx;

static void cross_entropy_logits_backward_worker(size_t start_token, size_t end_token,
                                                 int worker_id, void *raw_context) {
    (void)worker_id;
    const CrossEntropyLogitsBackwardCtx *ctx = (const CrossEntropyLogitsBackwardCtx *)raw_context;
    int    vocab_size        = ctx->vocab_size;
    int    padded_vocab_size = ctx->padded_vocab_size;
    size_t row_stride        = (size_t)padded_vocab_size;

    for (size_t token_idx = start_token; token_idx < end_token; token_idx++) {
        const float *logits_row      = ctx->logits + token_idx * row_stride;
        float       *grad_logits_row = ctx->grad_logits + token_idx * row_stride;
        float        grad_loss       = ctx->grad_losses[token_idx];
        int          target_token    = ctx->targets[token_idx];

        float max_logit  = find_row_max(logits_row, vocab_size);
        float sum_exp    = exp_shifted_row(grad_logits_row, logits_row, vocab_size, max_logit);
        float grad_scale = (sum_exp > 0.0f) ? (grad_loss / sum_exp) : 0.0f;

        for (int vocab_idx = 0; vocab_idx < vocab_size; vocab_idx++) {
            grad_logits_row[vocab_idx] *= grad_scale;
        }
        if (target_token >= 0 && target_token < vocab_size) {
            grad_logits_row[target_token] -= grad_loss;
        }
        if (padded_vocab_size > vocab_size) {
            size_t pad_count = (size_t)(padded_vocab_size - vocab_size);
            memset(grad_logits_row + vocab_size, 0, pad_count * sizeof(float));
        }
    }
}

void cross_entropy_logits_backward(float *grad_logits, const float *grad_losses,
                                   const float *logits, const int *targets,
                                   int batch_size, int seq_len,
                                   int vocab_size, int padded_vocab_size) {
    if (batch_size <= 0 || seq_len <= 0 || vocab_size <= 0 || padded_vocab_size < vocab_size) {
        return;
    }

    size_t num_tokens = (size_t)batch_size * (size_t)seq_len;
    CrossEntropyLogitsBackwardCtx ctx = {
        .grad_logits       = grad_logits,
        .grad_losses       = grad_losses,
        .logits            = logits,
        .targets           = targets,
        .vocab_size        = vocab_size,
        .padded_vocab_size = padded_vocab_size
    };
    size_t min_rows = llm_parallel_min_rows((size_t)vocab_size);
    llm_parallel_for(num_tokens, min_rows, cross_entropy_logits_backward_worker, &ctx);
}
