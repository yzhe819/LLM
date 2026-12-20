#include "optimizer.h"
#include "parallel.h"

#include <math.h>
#include <stdbool.h>

/*
 * AdamW Optimizer, Global Gradient Norm Clipping & Warmup + Cosine LR Schedule
 *
 * Decoupled AdamW update at 1-based step:
 *   m_t   = beta1 * m_{t-1} + (1 - beta1) * g_t
 *   v_t   = beta2 * v_{t-1} + (1 - beta2) * g_t^2
 *   m_hat = m_t / (1 - beta1^step)
 *   v_hat = v_t / (1 - beta2^step)
 *   p_t   = p_{t-1} - lr * (m_hat / (sqrt(v_hat) + epsilon) + weight_decay * p_{t-1})
 *
 * Bias-correction denominators (1 - beta^step) are evaluated in FP64 before casting to
 * FP32 to prevent catastrophic cancellation when beta2 approaches 1.0 (e.g. 0.9999).
 * Weight decay applies only to 2D weight matrices and embeddings (never 1D LayerNorm
 * scales or bias vectors). Heavy parameter sweeps run in parallel via llm_parallel_for.
 */

float optimizer_schedule_lr(const TrainConfig *config, int step) {
    if (!config) return 0.0f;

    int   clamped_step = (step < 0) ? 0 : step;
    int   warmup_steps = (config->warmup_steps > 0) ? config->warmup_steps : 0;
    float peak_lr      = config->learning_rate;
    float floor_lr     = config->min_learning_rate;
    if (floor_lr < 0.0f || floor_lr > peak_lr) {
        floor_lr = peak_lr;
    }

    if (warmup_steps > 0 && clamped_step <= warmup_steps) {
        float warmup_fraction = (float)clamped_step / (float)warmup_steps;
        return peak_lr * warmup_fraction;
    }
    if (config->max_steps <= 0 || config->max_steps <= warmup_steps) {
        return peak_lr;
    }
    if (clamped_step >= config->max_steps) {
        return floor_lr;
    }

    float decay_span     = (float)(config->max_steps - warmup_steps);
    float decay_progress = (float)(clamped_step - warmup_steps) / decay_span;
    float cosine_weight  = LLM_COSINE_HALF * (1.0f + cosf((float)LLM_PI * decay_progress));
    return floor_lr + cosine_weight * (peak_lr - floor_lr);
}

typedef struct {
    float *gradients;
    float  scale;
} GradScaleContext;

static void scale_gradients_worker(size_t start_index, size_t end_index,
                                   int worker_id, void *raw_context) {
    (void)worker_id;
    const GradScaleContext *context = (const GradScaleContext *)raw_context;
    float *gradients = context->gradients;
    float  scale     = context->scale;

    for (size_t param_idx = start_index; param_idx < end_index; param_idx++) {
        gradients[param_idx] *= scale;
    }
}

void optimizer_scale_grads(GPT2 *model, float scale) {
    if (!model || !model->grads_memory || scale == 1.0f) return;

    GradScaleContext context = {
        .gradients = model->grads_memory,
        .scale     = scale
    };
    llm_parallel_for(model->num_parameters, LLM_PARALLEL_MIN_ELEMENTS,
                     scale_gradients_worker, &context);
}

typedef struct {
    const float *gradients;
    double       worker_squared_sums[LLM_PARALLEL_MAX_THREADS];
} GradNormReductionContext;

static void grad_norm_worker(size_t start_index, size_t end_index,
                             int worker_id, void *raw_context) {
    GradNormReductionContext *context = (GradNormReductionContext *)raw_context;
    const float *gradients   = context->gradients;
    double       squared_sum = 0.0;

    for (size_t param_idx = start_index; param_idx < end_index; param_idx++) {
        double gradient = (double)gradients[param_idx];
        squared_sum += gradient * gradient;
    }
    context->worker_squared_sums[worker_id] = squared_sum;
}

float optimizer_clip_grad_norm(GPT2 *model, float max_grad_norm) {
    if (!model || !model->grads_memory) return 0.0f;

    GradNormReductionContext context = {
        .gradients = model->grads_memory
    };
    llm_parallel_for(model->num_parameters, LLM_PARALLEL_MIN_ELEMENTS,
                     grad_norm_worker, &context);

    double total_squared_norm = 0.0;
    int    num_threads        = llm_parallel_num_threads();
    for (int worker_idx = 0; worker_idx < num_threads; worker_idx++) {
        total_squared_norm += context.worker_squared_sums[worker_idx];
    }

    float total_norm = (float)sqrt(total_squared_norm);
    if (max_grad_norm > 0.0f && total_norm > max_grad_norm) {
        float clip_scale = max_grad_norm / (total_norm + LLM_GRAD_CLIP_EPSILON);
        optimizer_scale_grads(model, clip_scale);
    }
    return total_norm;
}

/*
 * Per-tensor decoupled weight decay mask matching ParameterTensors in include/tensor.h.
 * true = decay 2D weight matrices and embeddings; false = skip 1D biases and LayerNorms.
 */
static const bool PARAMETER_WEIGHT_DECAY_MASK[LLM_NUM_PARAMETER_TENSORS] = {
    [LLM_PARAM_TOKEN_EMBEDDING]    = true,  /* (Vp, C)     token embeddings    */
    [LLM_PARAM_POSITION_EMBEDDING] = true,  /* (maxT, C)   position embeddings */
    [LLM_PARAM_ATTN_NORM_WEIGHT]   = false, /* (L, C)      attn norm weights   */
    [LLM_PARAM_ATTN_NORM_BIAS]     = false, /* (L, C)      attn norm biases    */
    [LLM_PARAM_QKV_WEIGHT]         = true,  /* (L, 3*C, C) QKV weights         */
    [LLM_PARAM_QKV_BIAS]           = false, /* (L, 3*C)    QKV biases          */
    [LLM_PARAM_ATTN_PROJ_WEIGHT]   = true,  /* (L, C, C)   attn proj weights   */
    [LLM_PARAM_ATTN_PROJ_BIAS]     = false, /* (L, C)      attn proj biases    */
    [LLM_PARAM_MLP_NORM_WEIGHT]    = false, /* (L, C)      MLP norm weights    */
    [LLM_PARAM_MLP_NORM_BIAS]      = false, /* (L, C)      MLP norm biases     */
    [LLM_PARAM_MLP_UP_WEIGHT]      = true,  /* (L, 4*C, C) MLP up weights      */
    [LLM_PARAM_MLP_UP_BIAS]        = false, /* (L, 4*C)    MLP up biases       */
    [LLM_PARAM_MLP_DOWN_WEIGHT]    = true,  /* (L, C, 4*C) MLP down weights    */
    [LLM_PARAM_MLP_DOWN_BIAS]      = false, /* (L, C)      MLP down biases     */
    [LLM_PARAM_FINAL_NORM_WEIGHT]  = false, /* (C)         final norm weights  */
    [LLM_PARAM_FINAL_NORM_BIAS]    = false  /* (C)         final norm biases   */
};

typedef struct {
    float       *parameters;
    float       *first_moments;
    float       *second_moments;
    const float *gradients;
    size_t       tensor_end_offsets[LLM_NUM_PARAMETER_TENSORS];
    float        learning_rate;
    float        beta1;
    float        one_minus_beta1;
    float        beta2;
    float        one_minus_beta2;
    float        inv_bias_correction1;
    float        inv_bias_correction2;
    float        epsilon;
    float        weight_decay;
} AdamWContext;

static void adamw_worker(size_t start_index, size_t end_index,
                         int worker_id, void *raw_context) {
    (void)worker_id;
    const AdamWContext *context = (const AdamWContext *)raw_context;

    float       *parameters           = context->parameters;
    float       *first_moments        = context->first_moments;
    float       *second_moments       = context->second_moments;
    const float *gradients            = context->gradients;
    float        learning_rate        = context->learning_rate;
    float        beta1                = context->beta1;
    float        one_minus_beta1      = context->one_minus_beta1;
    float        beta2                = context->beta2;
    float        one_minus_beta2      = context->one_minus_beta2;
    float        inv_bias_correction1 = context->inv_bias_correction1;
    float        inv_bias_correction2 = context->inv_bias_correction2;
    float        epsilon              = context->epsilon;

    size_t tensor_slot = 0;
    while (tensor_slot < LLM_NUM_PARAMETER_TENSORS &&
           context->tensor_end_offsets[tensor_slot] <= start_index) {
        tensor_slot++;
    }

    size_t param_idx = start_index;
    while (param_idx < end_index && tensor_slot < LLM_NUM_PARAMETER_TENSORS) {
        size_t tensor_end  = context->tensor_end_offsets[tensor_slot];
        size_t segment_end = (tensor_end < end_index) ? tensor_end : end_index;
        float  decay_rate  = PARAMETER_WEIGHT_DECAY_MASK[tensor_slot]
                           ? context->weight_decay
                           : 0.0f;

        for (; param_idx < segment_end; param_idx++) {
            float gradient = gradients[param_idx];
            float moment1  = beta1 * first_moments[param_idx] + one_minus_beta1 * gradient;
            float moment2  = beta2 * second_moments[param_idx]
                           + one_minus_beta2 * gradient * gradient;
            first_moments[param_idx]  = moment1;
            second_moments[param_idx] = moment2;

            float corrected_moment1 = moment1 * inv_bias_correction1;
            float corrected_moment2 = moment2 * inv_bias_correction2;
            float param_update      = corrected_moment1 / (sqrtf(corrected_moment2) + epsilon)
                                    + decay_rate * parameters[param_idx];
            parameters[param_idx] -= learning_rate * param_update;
        }
        tensor_slot++;
    }
}

void optimizer_adamw_step(GPT2 *model, float learning_rate, float beta1, float beta2,
                          float epsilon, float weight_decay, int step) {
    if (!model || !model->grads_memory) return;
    if (beta1 <= 0.0f || beta1 >= 1.0f ||
        beta2 <= 0.0f || beta2 >= 1.0f ||
        epsilon <= 0.0f) {
        return;
    }

    int effective_step = (step < 1) ? 1 : step;
    gpt2_ensure_optimizer_state(model);

    float bias_correction1 = (float)(1.0 - pow((double)beta1, (double)effective_step));
    float bias_correction2 = (float)(1.0 - pow((double)beta2, (double)effective_step));
    if (bias_correction1 <= 0.0f || bias_correction2 <= 0.0f) return;

    float inv_bias_correction1 = 1.0f / bias_correction1;
    float inv_bias_correction2 = 1.0f / bias_correction2;
    if (!isfinite(inv_bias_correction1) || !isfinite(inv_bias_correction2)) return;

    AdamWContext context = {
        .parameters           = model->params_memory,
        .first_moments        = model->first_moments,
        .second_moments       = model->second_moments,
        .gradients            = model->grads_memory,
        .learning_rate        = learning_rate,
        .beta1                = beta1,
        .one_minus_beta1      = 1.0f - beta1,
        .beta2                = beta2,
        .one_minus_beta2      = 1.0f - beta2,
        .inv_bias_correction1 = inv_bias_correction1,
        .inv_bias_correction2 = inv_bias_correction2,
        .epsilon              = epsilon,
        .weight_decay         = weight_decay
    };

    size_t cumulative_offset = 0;
    for (size_t tensor_slot = 0; tensor_slot < LLM_NUM_PARAMETER_TENSORS; tensor_slot++) {
        cumulative_offset += model->param_sizes[tensor_slot];
        context.tensor_end_offsets[tensor_slot] = cumulative_offset;
    }

    llm_parallel_for(model->num_parameters, LLM_PARALLEL_MIN_ELEMENTS,
                     adamw_worker, &context);
}
