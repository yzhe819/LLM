#include "optimizer.h"
#include "utils.h"
#include <math.h>

/*
 * AdamW Optimizer, Global Gradient Norm Clipping & Warmup + Cosine LR Schedule
 *
 * Decoupled AdamW update at 1-based step t:
 *   m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
 *   v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
 *   m_hat = m_t / (1 - beta1^t),   v_hat = v_t / (1 - beta2^t)
 *   p_t = p_{t-1} - lr * (m_hat / (sqrt(v_hat) + eps) + wd * p_{t-1})
 * Weight decay applies only to 2D weight matrices & embeddings (not 1D LayerNorm/bias).
 */

float optimizer_get_lr(const TrainConfig *cfg, int step) {
    if (!cfg) return 0.0f;
    float max_lr = cfg->learning_rate;
    float min_lr = (cfg->min_learning_rate < 0.0f || cfg->min_learning_rate > max_lr)
                 ? max_lr : cfg->min_learning_rate;
    if (cfg->warmup_steps > 0 && step <= cfg->warmup_steps) {
        return max_lr * ((float)step / (float)cfg->warmup_steps);
    }
    if (cfg->max_steps <= 0 || cfg->max_steps <= cfg->warmup_steps) return max_lr;
    if (step >= cfg->max_steps) return min_lr;
    float prog = (float)(step - cfg->warmup_steps) / (float)(cfg->max_steps - cfg->warmup_steps);
    return min_lr + 0.5f * (1.0f + cosf((float)LLM_PI * prog)) * (max_lr - min_lr);
}

void optimizer_scale_grads(GPT2 *model, float scale) {
    if (!model || !model->grads_memory || scale == 1.0f) return;
    for (size_t i = 0; i < model->num_parameters; i++) model->grads_memory[i] *= scale;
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
        optimizer_scale_grads(model, max_grad_norm / (total_norm + LLM_GRAD_CLIP_EPS));
    }
    return total_norm;
}

/* Weight decay applies to 2D weights & embeddings only (not 1D LayerNorm scales/biases). */
static const int PARAM_DECAY_MASK[NUM_PARAMETER_TENSORS] = {
    1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0
};

void optimizer_adamw_step(GPT2 *model, float learning_rate,
                          float beta1, float beta2, float eps,
                          float weight_decay, int step) {
    if (!model || !model->grads_memory) return;
    if (beta1 <= 0.0f || beta1 >= 1.0f || beta2 <= 0.0f || beta2 >= 1.0f || eps <= 0.0f) return;
    if (step < 1) step = 1;
    gpt2_ensure_optimizer_state(model);

    float bc1 = 1.0f - powf(beta1, (float)step);
    float bc2 = 1.0f - powf(beta2, (float)step);
    if (bc1 <= 0.0f || bc2 <= 0.0f) return;
    float *p = model->params_memory, *m_buf = model->m_memory, *v_buf = model->v_memory;
    const float *g = model->grads_memory;

    for (size_t t = 0, off = 0; t < NUM_PARAMETER_TENSORS; off += model->param_sizes[t++]) {
        float wd = PARAM_DECAY_MASK[t] ? weight_decay : 0.0f;
        for (size_t i = off; i < off + model->param_sizes[t]; i++) {
            float m = beta1 * m_buf[i] + (1.0f - beta1) * g[i];
            float v = beta2 * v_buf[i] + (1.0f - beta2) * g[i] * g[i];
            m_buf[i] = m;
            v_buf[i] = v;
            p[i] -= learning_rate * ((m / bc1) / (sqrtf(v / bc2) + eps) + wd * p[i]);
        }
    }
}
