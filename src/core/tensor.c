#include "tensor.h"
#include "utils.h"

#include <string.h>

/* Compile-time guard: ensure struct layouts match our tensor count macros. */
_Static_assert(sizeof(ParameterTensors) == NUM_PARAMETER_TENSORS * sizeof(float *),
               "ParameterTensors field count mismatch");
_Static_assert(sizeof(ActivationTensors) == NUM_ACTIVATION_TENSORS * sizeof(float *),
               "ActivationTensors field count mismatch");
_Static_assert(sizeof(GradActivationTensors) == NUM_GRAD_ACT_TENSORS * sizeof(float *),
               "GradActivationTensors field count mismatch");

static size_t sum_sizes(const size_t *sizes, int count) {
    size_t total = 0;
    for (int i = 0; i < count; i++) {
        total += sizes[i];
    }
    return total;
}

/* Allocate one contiguous zeroed float arena and wire each pointer in `dst_ptrs`. */
float *tensor_alloc_arena(float **const *dst_ptrs, const size_t *sizes,
                          int count, size_t *out_total) {
    size_t total = sum_sizes(sizes, count);
    if (out_total) *out_total = total;

    float *memory = (float *)CALLOC_CHECK(total, sizeof(float));
    float *cursor = memory;
    for (int i = 0; i < count; i++) {
        *(dst_ptrs[i]) = cursor;
        cursor += sizes[i];
    }
    return memory;
}

size_t tensor_fill_param_sizes(size_t param_sizes[NUM_PARAMETER_TENSORS], GPT2Config config) {
    size_t Vp = (size_t)config.padded_vocab_size;
    size_t C  = (size_t)config.channels;
    size_t T  = (size_t)config.max_seq_len;
    size_t L  = (size_t)config.num_layers;

    /* Exact order matching karpathy/llm.c gpt2_124M.bin (version 3). */
    const size_t sizes[NUM_PARAMETER_TENSORS] = {
        Vp * C,                             T * C,                           /* wte, wpe           */
        L * C,                              L * C,                           /* ln1w, ln1b         */
        L * LLM_QKV_FACTOR * C * C,         L * LLM_QKV_FACTOR * C,          /* qkvw, qkvb         */
        L * C * C,                          L * C,                           /* attprojw, attprojb */
        L * C,                              L * C,                           /* ln2w, ln2b         */
        L * LLM_MLP_EXPANSION * C * C,      L * LLM_MLP_EXPANSION * C,       /* fcw, fcb           */
        L * C * LLM_MLP_EXPANSION * C,      L * C,                           /* fcprojw, fcprojb   */
        C,                                  C                                /* lnfw, lnfb         */
    };
    memcpy(param_sizes, sizes, sizeof(sizes));
    return sum_sizes(param_sizes, NUM_PARAMETER_TENSORS);
}

float *tensor_alloc_params(ParameterTensors *params,
                           const size_t param_sizes[NUM_PARAMETER_TENSORS]) {
    float **ptrs[NUM_PARAMETER_TENSORS] = {
        &params->wte, &params->wpe, &params->ln1w, &params->ln1b,
        &params->qkvw, &params->qkvb, &params->attprojw, &params->attprojb,
        &params->ln2w, &params->ln2b, &params->fcw, &params->fcb,
        &params->fcprojw, &params->fcprojb, &params->lnfw, &params->lnfb
    };
    return tensor_alloc_arena(ptrs, param_sizes, NUM_PARAMETER_TENSORS, NULL);
}

size_t tensor_fill_act_sizes(size_t act_sizes[NUM_ACTIVATION_TENSORS],
                             GPT2Config config, int B_in, int T_in) {
    size_t bt     = (size_t)B_in * (size_t)T_in;
    size_t C      = (size_t)config.channels;
    size_t L      = (size_t)config.num_layers;
    size_t bnh_tt = (size_t)B_in * (size_t)config.num_heads * (size_t)T_in * (size_t)T_in;
    size_t Vp     = (size_t)config.padded_vocab_size;

    const size_t sizes[NUM_ACTIVATION_TENSORS] = {
        bt * C,                                              /* encoded               */
        L * bt * C,                  L * bt,   L * bt,       /* ln1, mean, rstd       */
        L * bt * LLM_QKV_FACTOR * C, L * bt * C,             /* qkv, atty             */
        L * bnh_tt,                  L * bnh_tt,             /* preatt, att           */
        L * bt * C,                  L * bt * C,             /* attproj, residual2    */
        L * bt * C,                  L * bt,   L * bt,       /* ln2, mean, rstd       */
        L * bt * LLM_MLP_EXPANSION * C, L * bt * LLM_MLP_EXPANSION * C, /* fch, fch_gelu */
        L * bt * C,                  L * bt * C,             /* fcproj, residual3     */
        bt * C,                      bt,       bt,           /* lnf, mean, rstd       */
        bt * Vp,                     bt * Vp,  bt            /* logits, probs, losses */
    };
    memcpy(act_sizes, sizes, sizeof(sizes));
    return sum_sizes(act_sizes, NUM_ACTIVATION_TENSORS);
}

float *tensor_alloc_acts(ActivationTensors *acts,
                         const size_t act_sizes[NUM_ACTIVATION_TENSORS]) {
    float **ptrs[NUM_ACTIVATION_TENSORS] = {
        &acts->encoded, &acts->ln1, &acts->ln1_mean, &acts->ln1_rstd,
        &acts->qkv, &acts->atty, &acts->preatt, &acts->att,
        &acts->attproj, &acts->residual2, &acts->ln2, &acts->ln2_mean,
        &acts->ln2_rstd, &acts->fch, &acts->fch_gelu, &acts->fcproj,
        &acts->residual3, &acts->lnf, &acts->lnf_mean, &acts->lnf_rstd,
        &acts->logits, &acts->probs, &acts->losses
    };
    return tensor_alloc_arena(ptrs, act_sizes, NUM_ACTIVATION_TENSORS, NULL);
}

float *tensor_alloc_grad_acts(GradActivationTensors *gacts,
                              GPT2Config config, int B_in, int T_in,
                              size_t *out_total) {
    size_t bt     = (size_t)B_in * (size_t)T_in;
    size_t C      = (size_t)config.channels;
    size_t bnh_tt = (size_t)B_in * (size_t)config.num_heads * (size_t)T_in * (size_t)T_in;
    size_t Vp     = (size_t)config.padded_vocab_size;

    const size_t sizes[NUM_GRAD_ACT_TENSORS] = {
        /* 10 contiguous per-layer scratch buffers */
        bt * C, bt * C, bt * C, bt * LLM_QKV_FACTOR * C, bt * C,
        bt * C, bt * C, bt * LLM_MLP_EXPANSION * C, bt * LLM_MLP_EXPANSION * C, bt * C,
        /* Cross-layer & head buffers */
        bt * C, bnh_tt, bnh_tt, bt * C, bt * Vp, bt
    };
    float **ptrs[NUM_GRAD_ACT_TENSORS] = {
        &gacts->dresidual_in, &gacts->dresidual2, &gacts->dln1, &gacts->dqkv, &gacts->datty,
        &gacts->dattproj, &gacts->dln2, &gacts->dfch, &gacts->dfch_gelu, &gacts->dfcproj,
        &gacts->dresidual3, &gacts->dpreatt, &gacts->datt, &gacts->dlnf,
        &gacts->dlogits, &gacts->dlosses
    };
    return tensor_alloc_arena(ptrs, sizes, NUM_GRAD_ACT_TENSORS, out_total);
}
