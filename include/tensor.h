#ifndef LLM_TENSOR_H
#define LLM_TENSOR_H

#include <stddef.h>
#include "config.h"
#include "constants.h"

/*
 * All 16 GPT-2 parameter tensors in exact karpathy/llm.c v3 binary order.
 * Backed by one contiguous zero-initialized float arena.
 */
typedef struct {
    float *wte;      /* (Vp, C)         Token embeddings (tied to LM head) */
    float *wpe;      /* (maxT, C)       Learned position embeddings        */
    float *ln1w;     /* (L, C)          Pre-attention LayerNorm weights    */
    float *ln1b;     /* (L, C)          Pre-attention LayerNorm biases     */
    float *qkvw;     /* (L, 3*C, C)     QKV projection weights             */
    float *qkvb;     /* (L, 3*C)        QKV projection biases              */
    float *attprojw; /* (L, C, C)       Attention output weights           */
    float *attprojb; /* (L, C)          Attention output biases            */
    float *ln2w;     /* (L, C)          Pre-MLP LayerNorm weights          */
    float *ln2b;     /* (L, C)          Pre-MLP LayerNorm biases           */
    float *fcw;      /* (L, 4*C, C)     MLP up-projection weights          */
    float *fcb;      /* (L, 4*C)        MLP up-projection biases           */
    float *fcprojw;  /* (L, C, 4*C)     MLP down-projection weights        */
    float *fcprojb;  /* (L, C)          MLP down-projection biases         */
    float *lnfw;     /* (C)             Final LayerNorm weights            */
    float *lnfb;     /* (C)             Final LayerNorm biases             */
} ParameterTensors;

#define NUM_ACTIVATION_TENSORS 22

/*
 * Forward activations cached for backpropagation (one contiguous float arena).
 * `preatt` is reused across layers (backward only needs `att`), and softmax
 * probabilities are fused into cross-entropy rather than stored as (B, T, Vp).
 */
typedef struct {
    float *encoded;   /* (B, T, C)          Token + position embeddings     */
    float *ln1;       /* (L, B, T, C)       LayerNorm 1 output              */
    float *ln1_mean;  /* (L, B, T)          LayerNorm 1 mean                */
    float *ln1_rstd;  /* (L, B, T)          LayerNorm 1 inv-std             */
    float *qkv;       /* (L, B, T, 3*C)     Projected Q, K, V               */
    float *atty;      /* (L, B, T, C)       Attention output                */
    float *preatt;    /* (B, NH, T, T)      Per-layer pre-softmax scratch   */
    float *att;       /* (L, B, NH, T, T)   Attention probabilities         */
    float *attproj;   /* (L, B, T, C)       Attention projection            */
    float *residual2; /* (L, B, T, C)       Residual after attention        */
    float *ln2;       /* (L, B, T, C)       LayerNorm 2 output              */
    float *ln2_mean;  /* (L, B, T)          LayerNorm 2 mean                */
    float *ln2_rstd;  /* (L, B, T)          LayerNorm 2 inv-std             */
    float *fch;       /* (L, B, T, 4*C)     MLP hidden pre-GELU             */
    float *fch_gelu;  /* (L, B, T, 4*C)     MLP hidden post-GELU            */
    float *fcproj;    /* (L, B, T, C)       MLP down-projection             */
    float *residual3; /* (L, B, T, C)       Residual after MLP              */
    float *lnf;       /* (B, T, C)          Final LayerNorm output          */
    float *lnf_mean;  /* (B, T)             Final LayerNorm mean            */
    float *lnf_rstd;  /* (B, T)             Final LayerNorm inv-std         */
    float *logits;    /* (B, T, Vp)         Vocabulary logits               */
    float *losses;    /* (B, T)             Per-token cross-entropy loss    */
} ActivationTensors;

#define NUM_GRAD_ACT_TENSORS 16

/*
 * Backward activation-gradient scratch arena.
 * The first 10 fields (dresidual_in .. dfcproj) are contiguous so each
 * transformer block can zero them with a single memset().
 */
typedef struct {
    /* Per-layer scratch (cleared once per block) */
    float *dresidual_in;  /* (B, T, C)       */
    float *dresidual2;    /* (B, T, C)       */
    float *dln1;          /* (B, T, C)       */
    float *dqkv;          /* (B, T, 3*C)     */
    float *datty;         /* (B, T, C)       */
    float *dattproj;      /* (B, T, C)       */
    float *dln2;          /* (B, T, C)       */
    float *dfch;          /* (B, T, 4*C)     */
    float *dfch_gelu;     /* (B, T, 4*C)     */
    float *dfcproj;       /* (B, T, C)       */
    /* Cross-layer & output head scratch */
    float *dresidual3;    /* (B, T, C)       */
    float *dpreatt;       /* (B, NH, T, T)   */
    float *datt;          /* (B, NH, T, T)   */
    float *dlnf;          /* (B, T, C)       */
    float *dlogits;       /* (B, T, Vp)      */
    float *dlosses;       /* (B, T)          */
} GradActivationTensors;

float *tensor_alloc_arena(float **const *dst_ptrs, const size_t *sizes,
                          int count, size_t *out_total);
size_t tensor_fill_param_sizes(size_t param_sizes[NUM_PARAMETER_TENSORS], GPT2Config config);
float *tensor_alloc_params(ParameterTensors *params,
                           const size_t param_sizes[NUM_PARAMETER_TENSORS]);
size_t tensor_fill_act_sizes(size_t act_sizes[NUM_ACTIVATION_TENSORS],
                             GPT2Config config, int B, int T);
float *tensor_alloc_acts(ActivationTensors *acts, const size_t act_sizes[NUM_ACTIVATION_TENSORS]);
float *tensor_alloc_grad_acts(GradActivationTensors *gacts, GPT2Config config,
                              int B, int T, size_t *out_total);

#endif /* LLM_TENSOR_H */
