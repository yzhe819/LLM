#include "optimizer.h"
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
 * scales or bias vectors).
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

void optimizer_scale_grads(GPT2 *model, float scale) {
    if (!model || !model->grads_memory || scale == 1.0f) return;

    for (size_t i = 0; i < model->num_parameters; i++) {
        model->grads_memory[i] *= scale;
    }
}

float optimizer_clip_grad_norm(GPT2 *model, float max_grad_norm) {
    if (!model || !model->grads_memory) return 0.0f;

    double norm_sq = 0.0;
    for (size_t i = 0; i < model->num_parameters; i++) {
        double g = (double)model->grads_memory[i];
        norm_sq += g * g;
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

    float *params = model->params_memory;
    float *m_buf  = model->m_memory;
    float *v_buf  = model->v_memory;
    const float *grads = model->grads_memory;

    size_t offset = 0;
    for (size_t t = 0; t < NUM_PARAMETER_TENSORS; t++) {
        size_t count = model->param_sizes[t];
        float wd = PARAM_DECAY_MASK[t] ? weight_decay : 0.0f;

        for (size_t i = offset; i < offset + count; i++) {
            float g = grads[i];
            float m = beta1 * m_buf[i] + (1.0f - beta1) * g;
            float v = beta2 * v_buf[i] + (1.0f - beta2) * g * g;
            m_buf[i] = m;
            v_buf[i] = v;

            float m_hat  = m / bias_corr1;
            float v_hat  = v / bias_corr2;
            float update = m_hat / (sqrtf(v_hat) + eps) + wd * params[i];
            params[i] -= learning_rate * update;
        }
        offset += count;
    }
}
