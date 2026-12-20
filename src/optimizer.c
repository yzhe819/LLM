#include "optimizer.h"
#include <math.h>
#include <stddef.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/*
 * AdamW Optimizer, Gradient Norm Clipping, and Cosine LR Schedule.
 *
 * Follows karpathy/llm.c's decoupled AdamW update, adding optional warmup +
 * cosine decay and global gradient norm clipping for stable training.
 */

float optimizer_get_lr(const TrainConfig *cfg, int step) {
    float max_lr = cfg->learning_rate;
    float min_lr = cfg->min_learning_rate;
    if (min_lr < 0.0f || min_lr > max_lr) {
        min_lr = max_lr;
    }

    /* 1. Linear warmup */
    if (cfg->warmup_steps > 0 && step <= cfg->warmup_steps) {
        return max_lr * ((float)step / (float)cfg->warmup_steps);
    }

    /* 2. Indefinite training (max_steps == 0): hold peak learning rate */
    if (cfg->max_steps <= 0 || cfg->max_steps <= cfg->warmup_steps) {
        return max_lr;
    }

    /* 3. Beyond max_steps: floor at min_lr */
    if (step >= cfg->max_steps) {
        return min_lr;
    }

    /* 4. Cosine decay from max_lr down to min_lr */
    float progress = (float)(step - cfg->warmup_steps)
                   / (float)(cfg->max_steps - cfg->warmup_steps);
    float cosine = 0.5f * (1.0f + cosf((float)M_PI * progress));
    return min_lr + cosine * (max_lr - min_lr);
}

float optimizer_clip_grad_norm(GPT2 *model, float max_grad_norm) {
    if (model->grads_memory == NULL) return 0.0f;

    double norm_sq = 0.0;
    for (size_t i = 0; i < model->num_parameters; i++) {
        double g = (double)model->grads_memory[i];
        norm_sq += g * g;
    }
    float total_norm = (float)sqrt(norm_sq);

    if (max_grad_norm > 0.0f && total_norm > max_grad_norm) {
        float scale = max_grad_norm / (total_norm + 1e-6f);
        for (size_t i = 0; i < model->num_parameters; i++) {
            model->grads_memory[i] *= scale;
        }
    }
    return total_norm;
}

void optimizer_adamw_step(GPT2 *model, float learning_rate,
                          float beta1, float beta2, float eps,
                          float weight_decay, int step) {
    gpt2_ensure_optimizer_state(model);

    float bias_correction1 = 1.0f - powf(beta1, (float)step);
    float bias_correction2 = 1.0f - powf(beta2, (float)step);

    float *params = model->params_memory;
    const float *grads = model->grads_memory;
    float *m_buf  = model->m_memory;
    float *v_buf  = model->v_memory;
    size_t N      = model->num_parameters;

    for (size_t i = 0; i < N; i++) {
        float p = params[i];
        float g = grads[i];

        /* Exponential moving averages of gradient and squared gradient */
        float m = beta1 * m_buf[i] + (1.0f - beta1) * g;
        float v = beta2 * v_buf[i] + (1.0f - beta2) * g * g;
        m_buf[i] = m;
        v_buf[i] = v;

        /* Bias-corrected moments */
        float m_hat = m / bias_correction1;
        float v_hat = v / bias_correction2;

        /* Decoupled weight decay + adaptive step */
        params[i] = p - learning_rate * (m_hat / (sqrtf(v_hat) + eps) + weight_decay * p);
    }
}
