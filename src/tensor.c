#include "tensor.h"
#include "utils.h"

/* Compile-time guard: ensure struct layouts match our tensor count macros. */
_Static_assert(sizeof(ParameterTensors) == NUM_PARAMETER_TENSORS * sizeof(float *),
               "ParameterTensors field count mismatch");
_Static_assert(sizeof(ActivationTensors) == NUM_ACTIVATION_TENSORS * sizeof(float *),
               "ActivationTensors field count mismatch");
_Static_assert(sizeof(GradActivationTensors) == NUM_GRAD_ACT_TENSORS * sizeof(float *),
               "GradActivationTensors field count mismatch");

size_t tensor_fill_param_sizes(size_t param_sizes[NUM_PARAMETER_TENSORS], GPT2Config config) {
    size_t Vp   = (size_t)config.padded_vocab_size;
    size_t C    = (size_t)config.channels;
    size_t maxT = (size_t)config.max_seq_len;
    size_t L    = (size_t)config.num_layers;

    /* Exact order matching karpathy/llm.c gpt2_124M.bin (version 3). */
    param_sizes[0]  = Vp * C;            /* wte      */
    param_sizes[1]  = maxT * C;          /* wpe      */
    param_sizes[2]  = L * C;             /* ln1w     */
    param_sizes[3]  = L * C;             /* ln1b     */
    param_sizes[4]  = L * (3 * C) * C;   /* qkvw     */
    param_sizes[5]  = L * (3 * C);       /* qkvb     */
    param_sizes[6]  = L * C * C;         /* attprojw */
    param_sizes[7]  = L * C;             /* attprojb */
    param_sizes[8]  = L * C;             /* ln2w     */
    param_sizes[9]  = L * C;             /* ln2b     */
    param_sizes[10] = L * (4 * C) * C;   /* fcw      */
    param_sizes[11] = L * (4 * C);       /* fcb      */
    param_sizes[12] = L * C * (4 * C);   /* fcprojw  */
    param_sizes[13] = L * C;             /* fcprojb  */
    param_sizes[14] = C;                 /* lnfw     */
    param_sizes[15] = C;                 /* lnfb     */

    size_t total = 0;
    for (int i = 0; i < NUM_PARAMETER_TENSORS; i++) {
        total += param_sizes[i];
    }
    return total;
}

float *tensor_alloc_params(ParameterTensors *params,
                           const size_t param_sizes[NUM_PARAMETER_TENSORS]) {
    size_t total = 0;
    for (int i = 0; i < NUM_PARAMETER_TENSORS; i++) {
        total += param_sizes[i];
    }

    float *memory = (float *)CALLOC_CHECK(total, sizeof(float));

    float **ptrs[NUM_PARAMETER_TENSORS] = {
        &params->wte, &params->wpe,
        &params->ln1w, &params->ln1b,
        &params->qkvw, &params->qkvb,
        &params->attprojw, &params->attprojb,
        &params->ln2w, &params->ln2b,
        &params->fcw, &params->fcb,
        &params->fcprojw, &params->fcprojb,
        &params->lnfw, &params->lnfb
    };

    float *cursor = memory;
    for (int i = 0; i < NUM_PARAMETER_TENSORS; i++) {
        *(ptrs[i]) = cursor;
        cursor += param_sizes[i];
    }
    return memory;
}

size_t tensor_fill_act_sizes(size_t act_sizes[NUM_ACTIVATION_TENSORS],
                             GPT2Config config, int B_in, int T_in) {
    size_t B  = (size_t)B_in;
    size_t T  = (size_t)T_in;
    size_t C  = (size_t)config.channels;
    size_t L  = (size_t)config.num_layers;
    size_t NH = (size_t)config.num_heads;
    size_t Vp = (size_t)config.padded_vocab_size;

    act_sizes[0]  = B * T * C;               /* encoded   */
    act_sizes[1]  = L * B * T * C;           /* ln1       */
    act_sizes[2]  = L * B * T;               /* ln1_mean  */
    act_sizes[3]  = L * B * T;               /* ln1_rstd  */
    act_sizes[4]  = L * B * T * 3 * C;       /* qkv       */
    act_sizes[5]  = L * B * T * C;           /* atty      */
    act_sizes[6]  = L * B * NH * T * T;      /* preatt    */
    act_sizes[7]  = L * B * NH * T * T;      /* att       */
    act_sizes[8]  = L * B * T * C;           /* attproj   */
    act_sizes[9]  = L * B * T * C;           /* residual2 */
    act_sizes[10] = L * B * T * C;           /* ln2       */
    act_sizes[11] = L * B * T;               /* ln2_mean  */
    act_sizes[12] = L * B * T;               /* ln2_rstd  */
    act_sizes[13] = L * B * T * 4 * C;       /* fch       */
    act_sizes[14] = L * B * T * 4 * C;       /* fch_gelu  */
    act_sizes[15] = L * B * T * C;           /* fcproj    */
    act_sizes[16] = L * B * T * C;           /* residual3 */
    act_sizes[17] = B * T * C;               /* lnf       */
    act_sizes[18] = B * T;                   /* lnf_mean  */
    act_sizes[19] = B * T;                   /* lnf_rstd  */
    act_sizes[20] = B * T * Vp;              /* logits    */
    act_sizes[21] = B * T * Vp;              /* probs     */
    act_sizes[22] = B * T;                   /* losses    */

    size_t total = 0;
    for (int i = 0; i < NUM_ACTIVATION_TENSORS; i++) {
        total += act_sizes[i];
    }
    return total;
}

float *tensor_alloc_acts(ActivationTensors *acts,
                         const size_t act_sizes[NUM_ACTIVATION_TENSORS]) {
    size_t total = 0;
    for (int i = 0; i < NUM_ACTIVATION_TENSORS; i++) {
        total += act_sizes[i];
    }

    float *memory = (float *)CALLOC_CHECK(total, sizeof(float));

    float **ptrs[NUM_ACTIVATION_TENSORS] = {
        &acts->encoded,
        &acts->ln1, &acts->ln1_mean, &acts->ln1_rstd,
        &acts->qkv, &acts->atty, &acts->preatt, &acts->att,
        &acts->attproj, &acts->residual2,
        &acts->ln2, &acts->ln2_mean, &acts->ln2_rstd,
        &acts->fch, &acts->fch_gelu, &acts->fcproj, &acts->residual3,
        &acts->lnf, &acts->lnf_mean, &acts->lnf_rstd,
        &acts->logits, &acts->probs, &acts->losses
    };

    float *cursor = memory;
    for (int i = 0; i < NUM_ACTIVATION_TENSORS; i++) {
        *(ptrs[i]) = cursor;
        cursor += act_sizes[i];
    }
    return memory;
}

float *tensor_alloc_grad_acts(GradActivationTensors *gacts,
                              GPT2Config config, int B_in, int T_in,
                              size_t *out_total) {
    size_t B  = (size_t)B_in;
    size_t T  = (size_t)T_in;
    size_t C  = (size_t)config.channels;
    size_t NH = (size_t)config.num_heads;
    size_t Vp = (size_t)config.padded_vocab_size;

    size_t sizes[NUM_GRAD_ACT_TENSORS] = {
        B * T * C,          /* dresidual_in */
        B * T * C,          /* dresidual2   */
        B * T * C,          /* dresidual3   */
        B * T * C,          /* dln1         */
        B * T * 3 * C,      /* dqkv         */
        B * T * C,          /* datty        */
        B * NH * T * T,     /* dpreatt      */
        B * NH * T * T,     /* datt         */
        B * T * C,          /* dattproj     */
        B * T * C,          /* dln2         */
        B * T * 4 * C,      /* dfch         */
        B * T * 4 * C,      /* dfch_gelu    */
        B * T * C,          /* dfcproj      */
        B * T * C,          /* dlnf         */
        B * T * Vp,         /* dlogits      */
        B * T               /* dlosses      */
    };

    size_t total = 0;
    for (int i = 0; i < NUM_GRAD_ACT_TENSORS; i++) {
        total += sizes[i];
    }
    if (out_total) {
        *out_total = total;
    }

    float *memory = (float *)CALLOC_CHECK(total, sizeof(float));

    float **ptrs[NUM_GRAD_ACT_TENSORS] = {
        &gacts->dresidual_in,
        &gacts->dresidual2,
        &gacts->dresidual3,
        &gacts->dln1,
        &gacts->dqkv,
        &gacts->datty,
        &gacts->dpreatt,
        &gacts->datt,
        &gacts->dattproj,
        &gacts->dln2,
        &gacts->dfch,
        &gacts->dfch_gelu,
        &gacts->dfcproj,
        &gacts->dlnf,
        &gacts->dlogits,
        &gacts->dlosses
    };

    float *cursor = memory;
    for (int i = 0; i < NUM_GRAD_ACT_TENSORS; i++) {
        *(ptrs[i]) = cursor;
        cursor += sizes[i];
    }
    return memory;
}
