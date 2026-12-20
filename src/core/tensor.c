#include "tensor.h"
#include "utils.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(ParameterTensors) == NUM_PARAMETER_TENSORS * sizeof(float *),
               "ParameterTensors field count mismatch");
_Static_assert(sizeof(ActivationTensors) == NUM_ACTIVATION_TENSORS * sizeof(float *),
               "ActivationTensors field count mismatch");
_Static_assert(sizeof(GradActivationTensors) == NUM_GRAD_ACT_TENSORS * sizeof(float *),
               "GradActivationTensors field count mismatch");

static size_t checked_mul(size_t a, size_t b) {
    if (a != 0 && b > SIZE_MAX / a) {
        fprintf(stderr, "[ERROR] Tensor size multiplication overflow.\n");
        exit(EXIT_FAILURE);
    }
    return a * b;
}

static size_t sum_sizes(const size_t *sizes, int count) {
    size_t total = 0;
    for (int i = 0; i < count; i++) {
        if (sizes[i] > SIZE_MAX - total) {
            fprintf(stderr, "[ERROR] Tensor arena size overflow.\n");
            exit(EXIT_FAILURE);
        }
        total += sizes[i];
    }
    return total;
}

float *tensor_alloc_arena(float **const *dst_ptrs, const size_t *sizes,
                          int count, size_t *out_total) {
    size_t total = sum_sizes(sizes, count);
    (void)checked_mul(total, sizeof(float));
    if (out_total) *out_total = total;

    float *memory = (float *)CALLOC_CHECK(total, sizeof(float));
    float *cursor = memory;
    for (int i = 0; i < count; i++) {
        *(dst_ptrs[i]) = cursor;
        cursor += sizes[i];
    }
    return memory;
}

size_t tensor_fill_param_sizes(size_t param_sizes[NUM_PARAMETER_TENSORS], GPT2Config c) {
    size_t Vp = (size_t)c.padded_vocab_size;
    size_t C  = (size_t)c.channels;
    size_t T  = (size_t)c.max_seq_len;
    size_t L  = (size_t)c.num_layers;

    const size_t sizes[NUM_PARAMETER_TENSORS] = {
        Vp * C,                        T * C,                        /* wte, wpe           */
        L * C,                         L * C,                        /* ln1w, ln1b         */
        L * LLM_QKV_FACTOR * C * C,    L * LLM_QKV_FACTOR * C,       /* qkvw, qkvb         */
        L * C * C,                     L * C,                        /* attprojw, attprojb */
        L * C,                         L * C,                        /* ln2w, ln2b         */
        L * LLM_MLP_EXPANSION * C * C, L * LLM_MLP_EXPANSION * C,    /* fcw, fcb           */
        L * C * LLM_MLP_EXPANSION * C, L * C,                        /* fcprojw, fcprojb   */
        C,                             C                             /* lnfw, lnfb         */
    };
    memcpy(param_sizes, sizes, sizeof(sizes));
    return sum_sizes(param_sizes, NUM_PARAMETER_TENSORS);
}

float *tensor_alloc_params(ParameterTensors *p, const size_t param_sizes[NUM_PARAMETER_TENSORS]) {
    float **ptrs[NUM_PARAMETER_TENSORS] = {
        &p->wte, &p->wpe, &p->ln1w, &p->ln1b,
        &p->qkvw, &p->qkvb, &p->attprojw, &p->attprojb,
        &p->ln2w, &p->ln2b, &p->fcw, &p->fcb,
        &p->fcprojw, &p->fcprojb, &p->lnfw, &p->lnfb
    };
    return tensor_alloc_arena(ptrs, param_sizes, NUM_PARAMETER_TENSORS, NULL);
}

size_t tensor_fill_act_sizes(size_t act_sizes[NUM_ACTIVATION_TENSORS],
                             GPT2Config c, int B, int T) {
    size_t bt       = checked_mul((size_t)B, (size_t)T);
    size_t C        = (size_t)c.channels;
    size_t L        = (size_t)c.num_layers;
    size_t Vp       = (size_t)c.padded_vocab_size;
    size_t btc      = checked_mul(bt, C);
    size_t l_bt     = checked_mul(L, bt);
    size_t l_btc    = checked_mul(L, btc);
    size_t bnh_tt   = checked_mul(checked_mul(bt, (size_t)c.num_heads), (size_t)T);
    size_t l_bnh_tt = checked_mul(L, bnh_tt);

    const size_t sizes[NUM_ACTIVATION_TENSORS] = {
        btc,                                                        /* encoded            */
        l_btc, l_bt, l_bt,                                          /* ln1, mean, rstd    */
        checked_mul(l_btc, LLM_QKV_FACTOR), l_btc,                  /* qkv, atty          */
        l_bnh_tt, l_bnh_tt,                                         /* preatt, att        */
        l_btc, l_btc,                                               /* attproj, residual2 */
        l_btc, l_bt, l_bt,                                          /* ln2, mean, rstd    */
        checked_mul(l_btc, LLM_MLP_EXPANSION),                      /* fch                */
        checked_mul(l_btc, LLM_MLP_EXPANSION),                      /* fch_gelu           */
        l_btc, l_btc,                                               /* fcproj, residual3  */
        btc, bt, bt,                                                /* lnf, mean, rstd    */
        checked_mul(bt, Vp), checked_mul(bt, Vp), bt                /* logits, probs, loss*/
    };
    memcpy(act_sizes, sizes, sizeof(sizes));
    return sum_sizes(act_sizes, NUM_ACTIVATION_TENSORS);
}

float *tensor_alloc_acts(ActivationTensors *a, const size_t act_sizes[NUM_ACTIVATION_TENSORS]) {
    float **ptrs[NUM_ACTIVATION_TENSORS] = {
        &a->encoded, &a->ln1, &a->ln1_mean, &a->ln1_rstd,
        &a->qkv, &a->atty, &a->preatt, &a->att,
        &a->attproj, &a->residual2, &a->ln2, &a->ln2_mean,
        &a->ln2_rstd, &a->fch, &a->fch_gelu, &a->fcproj,
        &a->residual3, &a->lnf, &a->lnf_mean, &a->lnf_rstd,
        &a->logits, &a->probs, &a->losses
    };
    return tensor_alloc_arena(ptrs, act_sizes, NUM_ACTIVATION_TENSORS, NULL);
}

float *tensor_alloc_grad_acts(GradActivationTensors *g, GPT2Config c,
                              int B, int T, size_t *out_total) {
    size_t bt     = checked_mul((size_t)B, (size_t)T);
    size_t C      = (size_t)c.channels;
    size_t btc    = checked_mul(bt, C);
    size_t bnh_tt = checked_mul(checked_mul(bt, (size_t)c.num_heads), (size_t)T);
    size_t Vp     = (size_t)c.padded_vocab_size;

    const size_t sizes[NUM_GRAD_ACT_TENSORS] = {
        /* 10 contiguous per-layer scratch slices */
        btc, btc, btc, checked_mul(btc, LLM_QKV_FACTOR), btc,
        btc, btc, checked_mul(btc, LLM_MLP_EXPANSION), checked_mul(btc, LLM_MLP_EXPANSION), btc,
        /* Cross-layer and output head slices */
        btc, bnh_tt, bnh_tt, btc, checked_mul(bt, Vp), bt
    };
    float **ptrs[NUM_GRAD_ACT_TENSORS] = {
        &g->dresidual_in, &g->dresidual2, &g->dln1, &g->dqkv, &g->datty,
        &g->dattproj, &g->dln2, &g->dfch, &g->dfch_gelu, &g->dfcproj,
        &g->dresidual3, &g->dpreatt, &g->datt, &g->dlnf, &g->dlogits, &g->dlosses
    };
    return tensor_alloc_arena(ptrs, sizes, NUM_GRAD_ACT_TENSORS, out_total);
}
