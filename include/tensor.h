#ifndef LLM_TENSOR_H
#define LLM_TENSOR_H

#include <stddef.h>
#include "config.h"
#include "constants.h"

/*
 * All 16 GPT-2 parameter tensors in exact karpathy/llm.c v3 binary order,
 * backed by one contiguous float arena:
 *   wte (Vp,C), wpe (maxT,C), ln1w/ln1b (L,C), qkvw (L,3C,C), qkvb (L,3C),
 *   attprojw (L,C,C), attprojb (L,C), ln2w/ln2b (L,C), fcw (L,4C,C), fcb (L,4C),
 *   fcprojw (L,C,4C), fcprojb (L,C), lnfw/lnfb (C).
 */
typedef struct {
    float *wte, *wpe, *ln1w, *ln1b, *qkvw, *qkvb, *attprojw, *attprojb;
    float *ln2w, *ln2b, *fcw, *fcb, *fcprojw, *fcprojb, *lnfw, *lnfb;
} ParameterTensors;

#define NUM_ACTIVATION_TENSORS 23
typedef struct {
    float *encoded;
    float *ln1, *ln1_mean, *ln1_rstd, *qkv, *atty, *preatt, *att, *attproj, *residual2;
    float *ln2, *ln2_mean, *ln2_rstd, *fch, *fch_gelu, *fcproj, *residual3;
    float *lnf, *lnf_mean, *lnf_rstd, *logits, *probs, *losses;
} ActivationTensors;

/* First 10 fields are contiguous per-layer scratch cleared once per backward block. */
#define NUM_GRAD_ACT_TENSORS 16
typedef struct {
    float *dresidual_in, *dresidual2, *dln1, *dqkv, *datty;
    float *dattproj, *dln2, *dfch, *dfch_gelu, *dfcproj;
    float *dresidual3, *dpreatt, *datt, *dlnf, *dlogits, *dlosses;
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
