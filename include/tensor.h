#ifndef LLM_TENSOR_H
#define LLM_TENSOR_H

#include <stddef.h>
#include "config.h"
#include "constants.h"

/* Destination slot within a tensor pointer table populated by tensor_alloc_arena(). */
typedef float **TensorSlot;

/*
 * All 16 GPT-2 parameter tensors in exact karpathy/llm.c v3 binary order.
 * Do NOT reorder fields: disk serialization reads/writes this contiguous arena directly.
 */
typedef struct {
    float *token_embedding;    /* (Vp, C)     Token embeddings (tied to LM head) */
    float *position_embedding; /* (maxT, C)   Learned position embeddings        */
    float *attn_norm_weight;   /* (L, C)      Pre-attention LayerNorm weights    */
    float *attn_norm_bias;     /* (L, C)      Pre-attention LayerNorm biases     */
    float *qkv_weight;         /* (L, 3*C, C) Interleaved Q|K|V weights          */
    float *qkv_bias;           /* (L, 3*C)    Interleaved Q|K|V biases           */
    float *attn_proj_weight;   /* (L, C, C)   Attention output weights           */
    float *attn_proj_bias;     /* (L, C)      Attention output biases            */
    float *mlp_norm_weight;    /* (L, C)      Pre-MLP LayerNorm weights          */
    float *mlp_norm_bias;      /* (L, C)      Pre-MLP LayerNorm biases           */
    float *mlp_up_weight;      /* (L, 4*C, C) MLP up-projection weights          */
    float *mlp_up_bias;        /* (L, 4*C)    MLP up-projection biases           */
    float *mlp_down_weight;    /* (L, C, 4*C) MLP down-projection weights        */
    float *mlp_down_bias;      /* (L, C)      MLP down-projection biases         */
    float *final_norm_weight;  /* (C)         Final LayerNorm weights            */
    float *final_norm_bias;    /* (C)         Final LayerNorm biases             */
} ParameterTensors;

#define LLM_NUM_ACTIVATION_TENSORS 22

/*
 * Forward activations cached for backpropagation (one contiguous float arena).
 * `attn_scores` is reused across layers (backward only reads `attn_weights`), and
 * softmax probabilities are fused into cross-entropy rather than stored as (B, T, Vp).
 */
typedef struct {
    float *encoded;            /* (B, T, C)        Token + position embeddings   */
    float *attn_norm;          /* (L, B, T, C)     Pre-attention LayerNorm       */
    float *attn_norm_mean;     /* (L, B, T)        Pre-attention LayerNorm mean  */
    float *attn_norm_inv_std;  /* (L, B, T)        Pre-attention LayerNorm 1/std */
    float *qkv;                /* (L, B, T, 3*C)   Projected Q, K, V             */
    float *attn_output;        /* (L, B, T, C)     Causal attention output       */
    float *attn_scores;        /* (B, NH, T, T)    Per-layer pre-softmax scratch */
    float *attn_weights;       /* (L, B, NH, T, T) Causal attention weights      */
    float *attn_proj;          /* (L, B, T, C)     Attention output projection   */
    float *post_attn_residual; /* (L, B, T, C)     Residual stream after attn    */
    float *mlp_norm;           /* (L, B, T, C)     Pre-MLP LayerNorm             */
    float *mlp_norm_mean;      /* (L, B, T)        Pre-MLP LayerNorm mean        */
    float *mlp_norm_inv_std;   /* (L, B, T)        Pre-MLP LayerNorm 1/std       */
    float *mlp_hidden;         /* (L, B, T, 4*C)   MLP hidden pre-GELU           */
    float *mlp_activated;      /* (L, B, T, 4*C)   MLP hidden post-GELU          */
    float *mlp_proj;           /* (L, B, T, C)     MLP down-projection           */
    float *post_mlp_residual;  /* (L, B, T, C)     Residual stream after MLP     */
    float *final_norm;         /* (B, T, C)        Final LayerNorm output        */
    float *final_norm_mean;    /* (B, T)           Final LayerNorm mean          */
    float *final_norm_inv_std; /* (B, T)           Final LayerNorm 1/std         */
    float *logits;             /* (B, T, Vp)       Vocabulary logits             */
    float *losses;             /* (B, T)           Per-token cross-entropy loss  */
} ActivationTensors;

#define LLM_NUM_BLOCK_GRAD_TENSORS 10
#define LLM_NUM_GRAD_ACT_TENSORS   16

/*
 * Backward activation-gradient scratch arena.
 * The first LLM_NUM_BLOCK_GRAD_TENSORS fields are contiguous per-block scratch
 * zeroed at each transformer block via tensor_block_grad_scratch_floats().
 */
typedef struct {
    /* Per-block contiguous scratch (cleared once per transformer block) */
    float *grad_residual_input;     /* (B, T, C)     */
    float *grad_post_attn_residual; /* (B, T, C)     */
    float *grad_attn_norm;          /* (B, T, C)     */
    float *grad_qkv;                /* (B, T, 3*C)   */
    float *grad_attn_output;        /* (B, T, C)     */
    float *grad_attn_proj;          /* (B, T, C)     */
    float *grad_mlp_norm;           /* (B, T, C)     */
    float *grad_mlp_hidden;         /* (B, T, 4*C)   */
    float *grad_mlp_activated;      /* (B, T, 4*C)   */
    float *grad_mlp_proj;           /* (B, T, C)     */
    /* Cross-block & output-head scratch */
    float *grad_post_mlp_residual;  /* (B, T, C)     */
    float *grad_attn_scores;        /* (B, NH, T, T) */
    float *grad_attn_weights;       /* (B, NH, T, T) */
    float *grad_final_norm;         /* (B, T, C)     */
    float *grad_logits;             /* (B, T, Vp)    */
    float *grad_losses;             /* (B, T)        */
} GradActivationTensors;

_Static_assert(sizeof(ParameterTensors) == LLM_NUM_PARAMETER_TENSORS * sizeof(float *),
               "ParameterTensors field count must match LLM_NUM_PARAMETER_TENSORS");
_Static_assert(sizeof(ActivationTensors) == LLM_NUM_ACTIVATION_TENSORS * sizeof(float *),
               "ActivationTensors field count must match LLM_NUM_ACTIVATION_TENSORS");
_Static_assert(sizeof(GradActivationTensors) == LLM_NUM_GRAD_ACT_TENSORS * sizeof(float *),
               "GradActivationTensors field count must match LLM_NUM_GRAD_ACT_TENSORS");
_Static_assert(offsetof(GradActivationTensors, grad_post_mlp_residual) ==
                   LLM_NUM_BLOCK_GRAD_TENSORS * sizeof(float *),
               "GradActivationTensors block scratch prefix must stay contiguous");

float *tensor_alloc_arena(const TensorSlot *slots, const size_t *slice_sizes,
                          int num_slices, size_t *out_total_floats);
size_t tensor_fill_param_sizes(size_t param_sizes[LLM_NUM_PARAMETER_TENSORS],
                               GPT2Config config);
float *tensor_alloc_params(ParameterTensors *params,
                           const size_t param_sizes[LLM_NUM_PARAMETER_TENSORS]);
size_t tensor_fill_act_sizes(size_t act_sizes[LLM_NUM_ACTIVATION_TENSORS],
                             GPT2Config config, int batch_size, int seq_len);
float *tensor_alloc_acts(ActivationTensors *acts,
                         const size_t act_sizes[LLM_NUM_ACTIVATION_TENSORS]);
size_t tensor_block_grad_scratch_floats(GPT2Config config, int batch_size, int seq_len);
float *tensor_alloc_grad_acts(GradActivationTensors *act_grads, GPT2Config config,
                              int batch_size, int seq_len, size_t *out_total_floats);

#endif /* LLM_TENSOR_H */
