#include "layers.h"
#include "constants.h"
#include "parallel.h"

#include <float.h>
#include <math.h>
#include <string.h>

#if defined(USE_ACCELERATE)
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif

/*
 * Layer 7: Softmax & Cross-Entropy Loss (padded-vocab aware)
 *
 * Softmax runs strictly over real vocab [0, V); padded slots [V, Vp) get prob=0, grad=0.
 * Standalone API: softmax_forward, crossentropy_forward, crossentropy_softmax_backward.
 * Fused API     : crossentropy_logits_forward / crossentropy_logits_backward avoid
 *                 allocating an intermediate (B, T, Vp) probability buffer during training.
 */

static size_t vocab_min_tokens(int V) {
    if (V <= 0 || V >= LLM_PARALLEL_MIN_ELEMS) return 1;
    return (size_t)(LLM_PARALLEL_MIN_ELEMS / V) + 1;
}

/* Compute out[0..V-1] = exp(logits[0..V-1] - maxval) and return sum(out). */
static float exp_shifted_row(float *out, const float *logits, int V, float maxval) {
    float sum = 0.0f;
#if defined(USE_ACCELERATE)
    for (int i = 0; i < V; i++) {
        out[i] = logits[i] - maxval;
    }
    vvexpf(out, out, &V);
    for (int i = 0; i < V; i++) {
        sum += out[i];
    }
#else
    for (int i = 0; i < V; i++) {
        float e = expf(logits[i] - maxval);
        out[i] = e;
        sum += e;
    }
#endif
    return sum;
}

typedef struct {
    float       *probs;
    const float *logits;
    int          V;
    int          Vp;
} SoftmaxCtx;

static void softmax_fwd_worker(size_t start, size_t end, int worker_id, void *raw_ctx) {
    (void)worker_id;
    const SoftmaxCtx *ctx = (const SoftmaxCtx *)raw_ctx;
    int V  = ctx->V;
    int Vp = ctx->Vp;

    for (size_t bt = start; bt < end; bt++) {
        const float *logits_bt = ctx->logits + bt * (size_t)Vp;
        float       *probs_bt  = ctx->probs + bt * (size_t)Vp;

        float maxval = -FLT_MAX;
        for (int i = 0; i < V; i++) {
            if (logits_bt[i] > maxval) maxval = logits_bt[i];
        }

        float sum     = exp_shifted_row(probs_bt, logits_bt, V, maxval);
        float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (int i = 0; i < V; i++) {
            probs_bt[i] *= inv_sum;
        }
        if (Vp > V) {
            memset(probs_bt + V, 0, (size_t)(Vp - V) * sizeof(float));
        }
    }
}

void softmax_forward(float *probs, const float *logits, int B, int T, int V, int Vp) {
    size_t num_tokens = (size_t)B * (size_t)T;
    SoftmaxCtx ctx = {.probs = probs, .logits = logits, .V = V, .Vp = Vp};
    llm_parallel_for(num_tokens, vocab_min_tokens(V), softmax_fwd_worker, &ctx);
}

void crossentropy_forward(float *losses, const float *probs, const int *targets,
                          int B, int T, int Vp) {
    size_t num_tokens = (size_t)B * (size_t)T;
    for (size_t bt = 0; bt < num_tokens; bt++) {
        float prob = probs[bt * (size_t)Vp + (size_t)targets[bt]];
        if (prob < LLM_LOSS_PROB_EPS) prob = LLM_LOSS_PROB_EPS;
        losses[bt] = -logf(prob);
    }
}

typedef struct {
    float       *dlogits;
    const float *dlosses;
    const float *probs;
    const int   *targets;
    int          V;
    int          Vp;
} CeProbBwdCtx;

static void ce_prob_bwd_worker(size_t start, size_t end, int worker_id, void *raw_ctx) {
    (void)worker_id;
    const CeProbBwdCtx *ctx = (const CeProbBwdCtx *)raw_ctx;
    int V  = ctx->V;
    int Vp = ctx->Vp;

    for (size_t bt = start; bt < end; bt++) {
        float       *dlogits_bt = ctx->dlogits + bt * (size_t)Vp;
        const float *probs_bt   = ctx->probs + bt * (size_t)Vp;
        float dloss  = ctx->dlosses[bt];
        int   target = ctx->targets[bt];

        for (int i = 0; i < V; i++) {
            dlogits_bt[i] += probs_bt[i] * dloss;
        }
        dlogits_bt[target] -= dloss;
        if (Vp > V) {
            memset(dlogits_bt + V, 0, (size_t)(Vp - V) * sizeof(float));
        }
    }
}

void crossentropy_softmax_backward(float *dlogits, const float *dlosses,
                                   const float *probs, const int *targets,
                                   int B, int T, int V, int Vp) {
    size_t num_tokens = (size_t)B * (size_t)T;
    CeProbBwdCtx ctx = {
        .dlogits = dlogits, .dlosses = dlosses, .probs = probs,
        .targets = targets, .V = V, .Vp = Vp
    };
    llm_parallel_for(num_tokens, vocab_min_tokens(V), ce_prob_bwd_worker, &ctx);
}

typedef struct {
    float       *losses;
    float       *dlogits;
    const float *dlosses;
    const float *logits;
    const int   *targets;
    int          V;
    int          Vp;
} CeLogitsCtx;

static void ce_logits_fwd_worker(size_t start, size_t end, int worker_id, void *raw_ctx) {
    (void)worker_id;
    const CeLogitsCtx *ctx = (const CeLogitsCtx *)raw_ctx;
    int V  = ctx->V;
    int Vp = ctx->Vp;

    float tile[LLM_VEC_BLOCK_SIZE];
    for (size_t bt = start; bt < end; bt++) {
        const float *logits_bt = ctx->logits + bt * (size_t)Vp;

        float maxval = -FLT_MAX;
        for (int i = 0; i < V; i++) {
            if (logits_bt[i] > maxval) maxval = logits_bt[i];
        }

        /* Tiled log-sum-exp keeps working memory in L1 cache (zero (B, T, Vp) probs buffer). */
        float sum_exp = 0.0f;
        for (int base = 0; base < V; base += LLM_VEC_BLOCK_SIZE) {
            int count = (V - base < LLM_VEC_BLOCK_SIZE) ? (V - base) : LLM_VEC_BLOCK_SIZE;
            sum_exp += exp_shifted_row(tile, logits_bt + base, count, maxval);
        }

        int target = ctx->targets[bt];
        ctx->losses[bt] = (maxval - logits_bt[target]) + logf(sum_exp);
    }
}

void crossentropy_logits_forward(float *losses, const float *logits, const int *targets,
                                 int B, int T, int V, int Vp) {
    size_t num_tokens = (size_t)B * (size_t)T;
    CeLogitsCtx ctx = {
        .losses = losses, .logits = logits, .targets = targets, .V = V, .Vp = Vp
    };
    llm_parallel_for(num_tokens, vocab_min_tokens(V), ce_logits_fwd_worker, &ctx);
}

static void ce_logits_bwd_worker(size_t start, size_t end, int worker_id, void *raw_ctx) {
    (void)worker_id;
    const CeLogitsCtx *ctx = (const CeLogitsCtx *)raw_ctx;
    int V  = ctx->V;
    int Vp = ctx->Vp;

    for (size_t bt = start; bt < end; bt++) {
        const float *logits_bt  = ctx->logits + bt * (size_t)Vp;
        float       *dlogits_bt = ctx->dlogits + bt * (size_t)Vp;
        float dloss  = ctx->dlosses[bt];
        int   target = ctx->targets[bt];

        float maxval = -FLT_MAX;
        for (int i = 0; i < V; i++) {
            if (logits_bt[i] > maxval) maxval = logits_bt[i];
        }

        float sum_exp = exp_shifted_row(dlogits_bt, logits_bt, V, maxval);
        float scale   = (sum_exp > 0.0f) ? (dloss / sum_exp) : 0.0f;
        for (int i = 0; i < V; i++) {
            dlogits_bt[i] *= scale;
        }
        dlogits_bt[target] -= dloss;
        if (Vp > V) {
            memset(dlogits_bt + V, 0, (size_t)(Vp - V) * sizeof(float));
        }
    }
}

void crossentropy_logits_backward(float *dlogits, const float *dlosses,
                                  const float *logits, const int *targets,
                                  int B, int T, int V, int Vp) {
    size_t num_tokens = (size_t)B * (size_t)T;
    CeLogitsCtx ctx = {
        .dlogits = dlogits, .dlosses = dlosses, .logits = logits,
        .targets = targets, .V = V, .Vp = Vp
    };
    llm_parallel_for(num_tokens, vocab_min_tokens(V), ce_logits_bwd_worker, &ctx);
}
