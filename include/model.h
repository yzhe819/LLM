#ifndef LLM_MODEL_H
#define LLM_MODEL_H

#include <stddef.h>
#include <stdint.h>
#include "config.h"
#include "kv_cache.h"
#include "tensor.h"

/* Complete GPT-2 model state with lazy activation, gradient, and AdamW allocation. */
typedef struct {
    GPT2Config            config;

    /* Parameters and parameter gradients */
    ParameterTensors      params;
    ParameterTensors      grads;
    size_t                param_sizes[NUM_PARAMETER_TENSORS];
    float                *params_memory;
    float                *grads_memory;
    size_t                num_parameters;

    /* AdamW moment buffers (lazily allocated on first update) */
    float                *m_memory;
    float                *v_memory;

    /* Forward activations and backward scratch (lazily sized to B, T) */
    ActivationTensors     acts;
    size_t                act_sizes[NUM_ACTIVATION_TENSORS];
    float                *acts_memory;
    size_t                num_activations;

    GradActivationTensors grads_acts;
    float                *grads_acts_memory;
    size_t                num_grad_acts;

    /* Cached batch shape & inputs from the latest forward pass */
    int                   batch_size;
    int                   seq_len;
    int                  *inputs;
    int                  *targets;
    float                 mean_loss;
} GPT2;

void         gpt2_init_random(GPT2 *model, GPT2Config config, uint64_t *rng_state);
void         gpt2_alloc_empty(GPT2 *model, GPT2Config config);
void         gpt2_ensure_optimizer_state(GPT2 *model);
int          gpt2_forward(GPT2 *model, const int *inputs, const int *targets, int B, int T);
const float *gpt2_forward_step(const GPT2 *model, KVCache *cache, int token, int pos);
void         gpt2_zero_grad(GPT2 *model);
int          gpt2_backward(GPT2 *model);
void         gpt2_print_summary(const GPT2 *model);
void         gpt2_free(GPT2 *model);

#endif /* LLM_MODEL_H */
