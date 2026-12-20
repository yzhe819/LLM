#include "optimizer.h"
#include "parallel.h"
#include "utils.h"

#include <math.h>

/*
 * AdamW Optimizer, Global Gradient Norm Clipping & Warmup + Cosine LR Schedule
 *
 * Decoupled AdamW update at 1-based step t:
 *   m_t   = beta1 * m_{t-1} + (1 - beta1) * g_t
 *   v_t   = beta2 * v_{t-1} + (1 - beta2) * g_t^2
 *   m_hat = m_t / (1 - beta1^t)
 *   v_hat = v_t / (1 - beta2^t)
 *   p_t   = p_{t-1} - lr * (m_hat / (sqrt(v_hat) + eps) + wd * p_{t-1})
 *
 * Weight decay applies only to 2D weight matrices and embeddings (not 1D LayerNorm
 * scales or bias vectors). Heavy parameter sweeps run in parallel via llm_parallel_for.
 */

float optimizer_get_lr(const TrainConfig *cfg, int step) {
    if (!cfg) return 0.0f;

    float max_lr = cfg->learning_rate;
    float min_lr = cfg->min_learning_rate;
    if (min_lr < 0.0f || min_lr > max_lr) {
        min_lr = max_lr;
    }

    if (cfg->warmup_steps > 0 && step <= cfg->warmup_steps) {
        return max_lr * ((float)step / (float)cfg->warmup_steps);
    }
    if (cfg->max_steps <= 0 || cfg->max_steps <= cfg->warmup_steps) {
        return max_lr;
    }
    if (step >= cfg->max_steps) {
        return min_lr;
    }

    float progress = (float)(step - cfg->warmup_steps)
                   / (float)(cfg->max_steps - cfg->warmup_steps);
    float cosine = 0.5f * (1.0f + cosf((float)LLM_PI * progress));
    return min_lr + cosine * (max_lr - min_lr);
}

typedef struct {
    float *grads;
    float  scale;
} ScaleGradsCtx;

static void scale_grads_worker(size_t start, size_t end, int worker_id, void *raw_ctx) {
    (void)worker_id;
    const ScaleGradsCtx *ctx = (const ScaleGradsCtx *)raw_ctx;
    float scale = ctx->scale;
    for (size_t i = start; i < end; i++) {
        ctx->grads[i] *= scale;
    }
}

void optimizer_scale_grads(GPT2 *model, float scale) {
    if (!model || !model->grads_memory || scale == 1.0f) return;

    ScaleGradsCtx ctx = {.grads = model->grads_memory, .scale = scale};
    llm_parallel_for(model->num_parameters, LLM_PARALLEL_MIN_ELEMS, scale_grads_worker, &ctx);
}

typedef struct {
    const float *grads;
    double       partial_sq[LLM_PARALLEL_MAX_THREADS];
} GradNormCtx;

static void grad_norm_worker(size_t start, size_t end, int worker_id, void *raw_ctx) {
    GradNormCtx *ctx = (GradNormCtx *)raw_ctx;
    double sum = 0.0;
    for (size_t i = start; i < end; i++) {
        double g = (double)ctx->grads[i];
        sum += g * g;
    }
    ctx->partial_sq[worker_id] = sum;
}

float optimizer_clip_grad_norm(GPT2 *model, float max_grad_norm) {
    if (!model || !model->grads_memory) return 0.0f;

    GradNormCtx ctx = {.grads = model->grads_memory};
    llm_parallel_for(model->num_parameters, LLM_PARALLEL_MIN_ELEMS, grad_norm_worker, &ctx);

    double norm_sq = 0.0;
    int n_threads = llm_parallel_num_threads();
    for (int w = 0; w < n_threads; w++) {
        norm_sq += ctx.partial_sq[w];
    }

    float total_norm = (float)sqrt(norm_sq);
    if (max_grad_norm > 0.0f && total_norm > max_grad_norm) {
        float scale = max_grad_norm / (total_norm + LLM_GRAD_CLIP_EPS);
        optimizer_scale_grads(model, scale);
    }
    return total_norm;
}

/*
 * Per-tensor weight decay mask matching the 16 ParameterTensors in include/model.h.
 * 1 = apply weight decay (2D weights & embeddings), 0 = skip (1D biases & LayerNorm).
 */
static const int PARAM_DECAY_MASK[NUM_PARAMETER_TENSORS] = {
    1, /*  0: wte      (V, C)       */
    1, /*  1: wpe      (maxT, C)    */
    0, /*  2: ln1w     (L, C)       */
    0, /*  3: ln1b     (L, C)       */
    1, /*  4: qkvw     (L, 3C, C)   */
    0, /*  5: qkvb     (L, 3C)      */
    1, /*  6: attprojw (L, C, C)    */
    0, /*  7: attprojb (L, C)       */
    0, /*  8: ln2w     (L, C)       */
    0, /*  9: ln2b     (L, C)       */
    1, /* 10: fcw      (L, 4C, C)   */
    0, /* 11: fcb      (L, 4C)      */
    1, /* 12: fcprojw  (L, C, 4C)   */
    0, /* 13: fcprojb  (L, C)       */
    0, /* 14: lnfw     (C)          */
    0  /* 15: lnfb     (C)          */
};

typedef struct {
    float       *params;
    float       *m_buf;
    float       *v_buf;
    const float *grads;
    size_t       tensor_ends[NUM_PARAMETER_TENSORS];
    float        lr;
    float        beta1;
    float        one_minus_b1;
    float        beta2;
    float        one_minus_b2;
    float        inv_bc1;
    float        inv_bc2;
    float        eps;
    float        weight_decay;
} AdamWCtx;

static void adamw_worker(size_t start, size_t end, int worker_id, void *raw_ctx) {
    (void)worker_id;
    const AdamWCtx *ctx = (const AdamWCtx *)raw_ctx;

    float       *params       = ctx->params;
    float       *m_buf        = ctx->m_buf;
    float       *v_buf        = ctx->v_buf;
    const float *grads        = ctx->grads;
    float        lr           = ctx->lr;
    float        beta1        = ctx->beta1;
    float        one_minus_b1 = ctx->one_minus_b1;
    float        beta2        = ctx->beta2;
    float        one_minus_b2 = ctx->one_minus_b2;
    float        inv_bc1      = ctx->inv_bc1;
    float        inv_bc2      = ctx->inv_bc2;
    float        eps          = ctx->eps;

    size_t t = 0;
    while (t < NUM_PARAMETER_TENSORS && ctx->tensor_ends[t] <= start) {
        t++;
    }

    size_t i = start;
    while (i < end && t < NUM_PARAMETER_TENSORS) {
        size_t seg_end = (ctx->tensor_ends[t] < end) ? ctx->tensor_ends[t] : end;
        float  wd      = PARAM_DECAY_MASK[t] ? ctx->weight_decay : 0.0f;

        for (; i < seg_end; i++) {
            float g = grads[i];
            float m = beta1 * m_buf[i] + one_minus_b1 * g;
            float v = beta2 * v_buf[i] + one_minus_b2 * g * g;
            m_buf[i] = m;
            v_buf[i] = v;

            float m_hat  = m * inv_bc1;
            float v_hat  = v * inv_bc2;
            float update = m_hat / (sqrtf(v_hat) + eps) + wd * params[i];
            params[i] -= lr * update;
        }
        t++;
    }
}

void optimizer_adamw_step(GPT2 *model, float learning_rate,
                          float beta1, float beta2, float eps,
                          float weight_decay, int step) {
    if (!model || !model->grads_memory) return;
    if (beta1 <= 0.0f || beta1 >= 1.0f ||
        beta2 <= 0.0f || beta2 >= 1.0f ||
        eps <= 0.0f) {
        return;
    }

    if (step < 1) step = 1;
    gpt2_ensure_optimizer_state(model);

    float bias_corr1 = 1.0f - powf(beta1, (float)step);
    float bias_corr2 = 1.0f - powf(beta2, (float)step);
    if (bias_corr1 <= 0.0f || bias_corr2 <= 0.0f) return;

    AdamWCtx ctx = {
        .params       = model->params_memory,
        .m_buf        = model->m_memory,
        .v_buf        = model->v_memory,
        .grads        = model->grads_memory,
        .lr           = learning_rate,
        .beta1        = beta1,
        .one_minus_b1 = 1.0f - beta1,
        .beta2        = beta2,
        .one_minus_b2 = 1.0f - beta2,
        .inv_bc1      = 1.0f / bias_corr1,
        .inv_bc2      = 1.0f / bias_corr2,
        .eps          = eps,
        .weight_decay = weight_decay
    };

    size_t running = 0;
    for (size_t t = 0; t < NUM_PARAMETER_TENSORS; t++) {
        running += model->param_sizes[t];
        ctx.tensor_ends[t] = running;
    }

    llm_parallel_for(model->num_parameters, LLM_PARALLEL_MIN_ELEMS, adamw_worker, &ctx);
}
