#ifndef LLM_MODEL_H
#define LLM_MODEL_H

#include <stddef.h>
#include <stdint.h>
#include "config.h"
#include "kv_cache.h"
#include "tensor.h"

/*
 * Complete GPT-2 model state, following karpathy/llm.c.
 *
 * Memory is lazily allocated by phase:
 *   - Parameter weights are allocated on init/load.
 *   - Forward activations are allocated on the first forward() call (and
 *     automatically resized if batch_size or seq_len changes, e.g. switching
 *     between training batches and single-sequence text generation).
 *   - Gradients and AdamW optimizer states are only allocated when training
 *     (backward / optimizer update), keeping inference memory-light.
 */
typedef struct {
    GPT2Config config;

    /* Model parameters (weights) */
    ParameterTensors params;
    size_t param_sizes[NUM_PARAMETER_TENSORS];
    float *params_memory;
    size_t num_parameters;

    /* Parameter gradients (allocated on first backward pass) */
    ParameterTensors grads;
    float *grads_memory;

    /* AdamW optimizer moment buffers (allocated on first optimizer step) */
    float *m_memory;
    float *v_memory;

    /* Forward activations (allocated/resized on forward pass) */
    ActivationTensors acts;
    size_t act_sizes[NUM_ACTIVATION_TENSORS];
    float *acts_memory;
    size_t num_activations;

    /* Backward activation gradient scratch buffers */
    GradActivationTensors grads_acts;
    float *grads_acts_memory;
    size_t num_grad_acts;

    /* Cached batch/sequence dimensions of current activation buffers */
    int batch_size;
    int seq_len;

    /* Cached copies of inputs/targets from most recent forward pass */
    int *inputs;
    int *targets;

    /* Mean cross-entropy loss from the most recent forward pass with targets */
    float mean_loss;
} GPT2;

/* Allocate a brand-new GPT-2 model and initialize weights (GPT-2 scaled Gaussian). */
void gpt2_init_random(GPT2 *model, GPT2Config config, uint64_t *rng_state);

/* Allocate parameter buffer for a given config without initializing weights. */
void gpt2_alloc_empty(GPT2 *model, GPT2Config config);

/* Ensure optimizer state buffers (m, v) exist (zero-initialized). */
void gpt2_ensure_optimizer_state(GPT2 *model);

/*
 * Run forward pass on inputs[B * T].
 * If targets != NULL (shape B * T), also computes softmax probs and mean_loss.
 * If targets == NULL (inference), computes logits only (fast).
 * Returns 0 on success, -1 on invalid model state, dimensions, or out-of-range tokens.
 */
int  gpt2_forward(GPT2 *model, const int *inputs, const int *targets, int B, int T);

/*
 * Single-token incremental inference step using a KV cache (O(T) per token).
 * Feeds `token` at position `pos` (0 <= pos < max_seq_len), updates `cache`,
 * and returns a pointer to cache->logits (length padded_vocab_size), or NULL on error.
 */
const float *gpt2_forward_step(const GPT2 *model, KVCache *cache, int token, int pos);

/* Zero all parameter gradients (call before each backward pass / accumulation). */
void gpt2_zero_grad(GPT2 *model);

/* Run backward pass using cached activations & targets from gpt2_forward().
 * Returns 0 on success, -1 if gpt2_forward() was not run with targets. */
int  gpt2_backward(GPT2 *model);

/* Print a clean human-readable summary of model architecture and memory usage. */
void gpt2_print_summary(const GPT2 *model);

/* Release all memory owned by the model and reset fields to zero. */
void gpt2_free(GPT2 *model);

#endif /* LLM_MODEL_H */
