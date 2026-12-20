#ifndef LLM_TENSOR_H
#define LLM_TENSOR_H

#include <stddef.h>
#include "config.h"
#include "constants.h"

/*
 * All 16 parameter tensors of GPT-2, stored in the EXACT order expected by
 * karpathy/llm.c binary checkpoints (magic 20240326, version 3).
 *
 * Instead of making 16 separate malloc() calls, we compute all tensor sizes
 * once and allocate a single contiguous float buffer. Each pointer below
 * points to its slice inside that contiguous memory block.
 */
typedef struct {
    float *wte;      /* (Vp, C)         Token embeddings (also tied to lm_head) */
    float *wpe;      /* (maxT, C)       Position embeddings                     */
    float *ln1w;     /* (L, C)          Pre-attention LayerNorm weights         */
    float *ln1b;     /* (L, C)          Pre-attention LayerNorm biases          */
    float *qkvw;     /* (L, 3*C, C)     Combined Q, K, V projection weights     */
    float *qkvb;     /* (L, 3*C)        Combined Q, K, V projection biases      */
    float *attprojw; /* (L, C, C)       Attention output projection weights     */
    float *attprojb; /* (L, C)          Attention output projection biases      */
    float *ln2w;     /* (L, C)          Pre-MLP LayerNorm weights               */
    float *ln2b;     /* (L, C)          Pre-MLP LayerNorm biases                */
    float *fcw;      /* (L, 4*C, C)     MLP up-projection weights               */
    float *fcb;      /* (L, 4*C)        MLP up-projection biases                */
    float *fcprojw;  /* (L, C, 4*C)     MLP down-projection weights             */
    float *fcprojb;  /* (L, C)          MLP down-projection biases              */
    float *lnfw;     /* (C)             Final LayerNorm weights                 */
    float *lnfb;     /* (C)             Final LayerNorm biases                  */
} ParameterTensors;

/*
 * Forward activation tensors stored during a forward pass so the backward pass
 * can compute exact gradients. Allocated in one contiguous float buffer.
 */
#define NUM_ACTIVATION_TENSORS 23

typedef struct {
    float *encoded;   /* (B, T, C)          Token + position embeddings         */
    float *ln1;       /* (L, B, T, C)       Output of LayerNorm 1               */
    float *ln1_mean;  /* (L, B, T)          Saved mean for LayerNorm 1 backward */
    float *ln1_rstd;  /* (L, B, T)          Saved 1/std for LayerNorm 1 backward*/
    float *qkv;       /* (L, B, T, 3*C)     Projected Q, K, V vectors           */
    float *atty;      /* (L, B, T, C)       Attention output before projection  */
    float *preatt;    /* (L, B, NH, T, T)   Pre-softmax attention scores        */
    float *att;       /* (L, B, NH, T, T)   Post-softmax attention weights      */
    float *attproj;   /* (L, B, T, C)       Output of attention projection      */
    float *residual2; /* (L, B, T, C)       Residual stream after attention     */
    float *ln2;       /* (L, B, T, C)       Output of LayerNorm 2               */
    float *ln2_mean;  /* (L, B, T)          Saved mean for LayerNorm 2 backward */
    float *ln2_rstd;  /* (L, B, T)          Saved 1/std for LayerNorm 2 backward*/
    float *fch;       /* (L, B, T, 4*C)     MLP hidden before GELU              */
    float *fch_gelu;  /* (L, B, T, 4*C)     MLP hidden after GELU               */
    float *fcproj;    /* (L, B, T, C)       Output of MLP down-projection       */
    float *residual3; /* (L, B, T, C)       Residual stream after MLP           */
    float *lnf;       /* (B, T, C)          Output of final LayerNorm           */
    float *lnf_mean;  /* (B, T)             Saved mean for final LayerNorm      */
    float *lnf_rstd;  /* (B, T)             Saved 1/std for final LayerNorm     */
    float *logits;    /* (B, T, Vp)         Unnormalized vocabulary logits      */
    float *probs;     /* (B, T, Vp)         Softmax vocabulary probabilities    */
    float *losses;    /* (B, T)             Per-token cross-entropy loss        */
} ActivationTensors;

/*
 * Scratch activation-gradient buffers for the backward pass.
 * The first 10 fields (dresidual_in .. dfcproj) are contiguous single-layer
 * scratch buffers so model_backward can reset them in one memset().
 */
#define NUM_GRAD_ACT_TENSORS 16

typedef struct {
    /* Per-layer scratch buffers (contiguous, cleared once per transformer block) */
    float *dresidual_in;  /* (B, T, C)        Grad at input of current block    */
    float *dresidual2;    /* (B, T, C)        Grad after attention residual     */
    float *dln1;          /* (B, T, C)        Grad into LayerNorm 1             */
    float *dqkv;          /* (B, T, 3*C)      Grad into QKV projection          */
    float *datty;         /* (B, T, C)        Grad into attention output        */
    float *dattproj;      /* (B, T, C)        Grad into attention projection    */
    float *dln2;          /* (B, T, C)        Grad into LayerNorm 2             */
    float *dfch;          /* (B, T, 4*C)      Grad into MLP pre-GELU            */
    float *dfch_gelu;     /* (B, T, 4*C)      Grad into MLP post-GELU           */
    float *dfcproj;       /* (B, T, C)        Grad into MLP down-projection     */
    /* Cross-layer / head / attention-internal buffers */
    float *dresidual3;    /* (B, T, C)        Incoming grad at top of block     */
    float *dpreatt;       /* (B, NH, T, T)    Grad into pre-softmax scores      */
    float *datt;          /* (B, NH, T, T)    Grad into attention weights       */
    float *dlnf;          /* (B, T, C)        Grad into final LayerNorm         */
    float *dlogits;       /* (B, T, Vp)       Grad into logits                  */
    float *dlosses;       /* (B, T)           Grad seed for cross-entropy loss  */
} GradActivationTensors;

/* Allocate one contiguous zeroed float arena and wire each pointer in `dst_ptrs`. */
float *tensor_alloc_arena(float **const *dst_ptrs, const size_t *sizes,
                          int count, size_t *out_total);

/* Compute sizes (in floats) of all parameter tensors and return total count. */
size_t tensor_fill_param_sizes(size_t param_sizes[NUM_PARAMETER_TENSORS], GPT2Config config);

/* Allocate one contiguous buffer for parameters and wire pointers into `params`. */
float *tensor_alloc_params(ParameterTensors *params, const size_t param_sizes[NUM_PARAMETER_TENSORS]);

/* Compute sizes (in floats) of all forward activation tensors and return total count. */
size_t tensor_fill_act_sizes(size_t act_sizes[NUM_ACTIVATION_TENSORS], GPT2Config config, int B, int T);

/* Allocate one contiguous buffer for forward activations and wire pointers into `acts`. */
float *tensor_alloc_acts(ActivationTensors *acts, const size_t act_sizes[NUM_ACTIVATION_TENSORS]);

/* Allocate one contiguous buffer for backward scratch activation gradients. */
float *tensor_alloc_grad_acts(GradActivationTensors *gacts, GPT2Config config, int B, int T, size_t *out_total);

#endif /* LLM_TENSOR_H */
