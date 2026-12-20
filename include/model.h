#ifndef LLM_MODEL_H
#define LLM_MODEL_H

#include <stddef.h>
#include <stdint.h>
#include "config.h"
#include "constants.h"
#include "kv_cache.h"
#include "tensor.h"

/* Complete GPT-2 model state with lazy activation, gradient, and AdamW allocation. */
typedef struct {
    GPT2Config            config;

    /* Parameters and parameter gradients */
    ParameterTensors      params;
    ParameterTensors      grads;
    size_t                param_sizes[LLM_NUM_PARAMETER_TENSORS];
    float                *params_memory;
    float                *grads_memory;
    size_t                num_parameters;

    /* AdamW moment buffers (lazily allocated on first optimizer update) */
    float                *first_moments;
    float                *second_moments;

    /* Forward activations and backward scratch (lazily sized to batch_size, seq_len) */
    ActivationTensors     acts;
    size_t                act_sizes[LLM_NUM_ACTIVATION_TENSORS];
    float                *acts_memory;
    size_t                num_activations;

    GradActivationTensors act_grads;
    float                *act_grads_memory;
    size_t                num_act_grads;

    /* Cached batch shape & token buffers from the latest forward pass */
    int                   batch_size;
    int                   seq_len;
    int                  *inputs;
    int                  *targets;
    float                 mean_loss;
} GPT2;

/*
 * Allocate zero-initialized parameter arena for `config`.
 * Frees any pre-existing arenas on `*model` when `model` is already initialized
 * (callers creating a stack `GPT2` for the first time MUST zero-initialize `GPT2 model = {0};`).
 */
LlmStatus    gpt2_alloc_empty(GPT2 *model, GPT2Config config);
LlmStatus    gpt2_init_random(GPT2 *model, GPT2Config config, uint64_t *rng_state);
void         gpt2_ensure_optimizer_state(GPT2 *model);
LlmStatus    gpt2_forward(GPT2 *model, const int *inputs, const int *targets,
                          int batch_size, int seq_len);
const float *gpt2_forward_step(const GPT2 *model, KVCache *cache,
                               int token_id, int cache_pos);
void         gpt2_zero_grad(GPT2 *model);
LlmStatus    gpt2_backward(GPT2 *model);
void         gpt2_print_summary(const GPT2 *model);
void         gpt2_free(GPT2 *model);

#endif /* LLM_MODEL_H */
