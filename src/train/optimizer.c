#include "optimizer.h"
#include "utils.h"
#include <math.h>
#include <stddef.h>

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
    if (model->grads_memory == NULL) return 0.0f;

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

/* Apply weight decay only to 2D matrices/embeddings (not 1D LayerNorm scales or biases). */
static const int PARAM_DECAY_MASK[NUM_PARAMETER_TENSORS] = {
    1, 1, /* wte, wpe           */
    0, 0, /* ln1w, ln1b         */
    1, 0, /* qkvw, qkvb         */
    1, 0, /* attprojw, attprojb */
    0, 0, /* ln2w, ln2b         */
    1, 0, /* fcw, fcb           */
    1, 0, /* fcprojw, fcprojb   */
    0, 0  /* lnfw, lnfb         */
};

void optimizer_adamw_step(GPT2 *model, float learning_rate,
                          float beta1, float beta2, float eps,
                          float weight_decay, int step) {
    if (!model || !model->grads_memory) return;
    if (step < 1) step = 1;

    gpt2_ensure_optimizer_state(model);

    float bias_correction1 = 1.0f - powf(beta1, (float)step);
    float bias_correction2 = 1.0f - powf(beta2, (float)step);

    float       *params = model->params_memory;
    const float *grads  = model->grads_memory;
    float       *m_buf  = model->m_memory;
    float       *v_buf  = model->v_memory;

    size_t offset = 0;
    for (int t = 0; t < NUM_PARAMETER_TENSORS; t++) {
        size_t len = model->param_sizes[t];
        float wd = PARAM_DECAY_MASK[t] ? weight_decay : 0.0f;

        for (size_t i = offset; i < offset + len; i++) {
            float p = params[i];
            float g = grads[i];

            float m = beta1 * m_buf[i] + (1.0f - beta1) * g;
            float v = beta2 * v_buf[i] + (1.0f - beta2) * g * g;
            m_buf[i] = m;
            v_buf[i] = v;

            float m_hat = m / bias_correction1;
            float v_hat = v / bias_correction2;
            params[i] = p - learning_rate * (m_hat / (sqrtf(v_hat) + eps) + wd * p);
        }
        offset += len;
    }
}
