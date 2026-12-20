#include "model.h"
#include "layers.h"
#include "utils.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * GPT-2 Transformer Model Lifecycle (matching karpathy/llm.c)
 */

static void fill_normal(float *dst, size_t n, float std, uint64_t *rng) {
    for (size_t i = 0; i < n; i++) {
        dst[i] = llm_rand_normal(rng) * std;
    }
}

static void fill_const(float *dst, size_t n, float val) {
    for (size_t i = 0; i < n; i++) {
        dst[i] = val;
    }
}

/* View of one transformer block's parameter (or gradient) slices. */
typedef struct {
    float *ln1w, *ln1b;
    float *qkvw, *qkvb;
    float *attprojw, *attprojb;
    float *ln2w, *ln2b;
    float *fcw, *fcb;
    float *fcprojw, *fcprojb;
} LayerWeights;

static LayerWeights slice_layer_weights(ParameterTensors t, int l, size_t C) {
    size_t idx = (size_t)l;
    LayerWeights w = {
        .ln1w     = t.ln1w     + idx * C,
        .ln1b     = t.ln1b     + idx * C,
        .qkvw     = t.qkvw     + idx * LLM_QKV_FACTOR * C * C,
        .qkvb     = t.qkvb     + idx * LLM_QKV_FACTOR * C,
        .attprojw = t.attprojw + idx * C * C,
        .attprojb = t.attprojb + idx * C,
        .ln2w     = t.ln2w     + idx * C,
        .ln2b     = t.ln2b     + idx * C,
        .fcw      = t.fcw      + idx * LLM_MLP_EXPANSION * C * C,
        .fcb      = t.fcb      + idx * LLM_MLP_EXPANSION * C,
        .fcprojw  = t.fcprojw  + idx * C * LLM_MLP_EXPANSION * C,
        .fcprojb  = t.fcprojb  + idx * C
    };
    return w;
}

/* View of one transformer block's activation slices. */
typedef struct {
    float *ln1, *ln1_mean, *ln1_rstd;
    float *qkv, *atty, *preatt, *att, *attproj, *residual2;
    float *ln2, *ln2_mean, *ln2_rstd;
    float *fch, *fch_gelu, *fcproj, *residual3;
} LayerActs;

static LayerActs slice_layer_acts(ActivationTensors a, int l, size_t bt, size_t C, size_t bnh_tt) {
    size_t idx = (size_t)l;
    size_t btc = bt * C;
    LayerActs s = {
        .ln1       = a.ln1       + idx * btc,
        .ln1_mean  = a.ln1_mean  + idx * bt,
        .ln1_rstd  = a.ln1_rstd  + idx * bt,
        .qkv       = a.qkv       + idx * LLM_QKV_FACTOR * btc,
        .atty      = a.atty      + idx * btc,
        .preatt    = a.preatt    + idx * bnh_tt,
        .att       = a.att       + idx * bnh_tt,
        .attproj   = a.attproj   + idx * btc,
        .residual2 = a.residual2 + idx * btc,
        .ln2       = a.ln2       + idx * btc,
        .ln2_mean  = a.ln2_mean  + idx * bt,
        .ln2_rstd  = a.ln2_rstd  + idx * bt,
        .fch       = a.fch       + idx * LLM_MLP_EXPANSION * btc,
        .fch_gelu  = a.fch_gelu  + idx * LLM_MLP_EXPANSION * btc,
        .fcproj    = a.fcproj    + idx * btc,
        .residual3 = a.residual3 + idx * btc
    };
    return s;
}

void gpt2_alloc_empty(GPT2 *model, GPT2Config config) {
    memset(model, 0, sizeof(GPT2));
    if (!gpt2_config_is_valid(&config)) {
        fprintf(stderr, "[ERROR] Invalid GPT2Config (L=%d, NH=%d, C=%d, V=%d, Vp=%d, T=%d)\n",
                config.num_layers, config.num_heads, config.channels,
                config.vocab_size, config.padded_vocab_size, config.max_seq_len);
        exit(EXIT_FAILURE);
    }
    model->config = config;
    model->num_parameters = tensor_fill_param_sizes(model->param_sizes, config);
    model->params_memory = tensor_alloc_params(&model->params, model->param_sizes);
    model->mean_loss = -1.0f;
}

void gpt2_init_random(GPT2 *model, GPT2Config config, uint64_t *rng_state) {
    gpt2_alloc_empty(model, config);

    size_t V = (size_t)config.vocab_size;
    size_t C = (size_t)config.channels;
    size_t L = (size_t)config.num_layers;

    float std_base = LLM_INIT_STD_BASE;
    float std_proj = LLM_INIT_STD_BASE / sqrtf(2.0f * (float)L);

    /* Real vocab rows [0, V) randomized; padded rows [V, Vp) stay 0 */
    fill_normal(model->params.wte,      V * C,                             std_base,         rng_state);
    fill_normal(model->params.wpe,      model->param_sizes[PARAM_IDX_WPE], LLM_INIT_STD_POS, rng_state);
    fill_normal(model->params.qkvw,     model->param_sizes[PARAM_IDX_QKVW],     std_base,    rng_state);
    fill_normal(model->params.fcw,      model->param_sizes[PARAM_IDX_FCW],      std_base,    rng_state);
    fill_normal(model->params.attprojw, model->param_sizes[PARAM_IDX_ATTPROJW], std_proj,    rng_state);
    fill_normal(model->params.fcprojw,  model->param_sizes[PARAM_IDX_FCPROJW],  std_proj,    rng_state);

    /* LayerNorm scales = 1.0 (biases already 0.0 from calloc) */
    fill_const(model->params.ln1w, L * C, LLM_INIT_LN_WEIGHT);
    fill_const(model->params.ln2w, L * C, LLM_INIT_LN_WEIGHT);
    fill_const(model->params.lnfw, C,     LLM_INIT_LN_WEIGHT);
}

void gpt2_ensure_optimizer_state(GPT2 *model) {
    if (model->m_memory == NULL) {
        model->m_memory = (float *)CALLOC_CHECK(model->num_parameters, sizeof(float));
        model->v_memory = (float *)CALLOC_CHECK(model->num_parameters, sizeof(float));
    }
}

static void gpt2_ensure_activations(GPT2 *model, int B, int T) {
    if (model->acts_memory != NULL && model->batch_size == B && model->seq_len == T) {
        return;
    }
    free(model->acts_memory);
    free(model->grads_acts_memory);
    free(model->inputs);
    free(model->targets);

    model->grads_acts_memory = NULL;
    model->num_grad_acts = 0;
    model->batch_size = B;
    model->seq_len = T;
    model->num_activations = tensor_fill_act_sizes(model->act_sizes, model->config, B, T);
    model->acts_memory = tensor_alloc_acts(&model->acts, model->act_sizes);

    size_t bt = (size_t)B * (size_t)T;
    model->inputs  = (int *)CALLOC_CHECK(bt, sizeof(int));
    model->targets = (int *)CALLOC_CHECK(bt, sizeof(int));
}

int gpt2_forward(GPT2 *model, const int *inputs, const int *targets, int B, int T) {
    if (!model || model->params_memory == NULL || !inputs) {
        fprintf(stderr, "[ERROR] gpt2_forward called with invalid model or inputs.\n");
        return -1;
    }

    int V = model->config.vocab_size, Vp = model->config.padded_vocab_size;
    int L = model->config.num_layers, NH = model->config.num_heads;
    int C = model->config.channels,   maxT = model->config.max_seq_len;

    if (B <= 0 || T <= 0 || T > maxT) {
        fprintf(stderr, "[ERROR] Invalid forward shape B=%d, T=%d (maxT=%d)\n", B, T, maxT);
        return -1;
    }

    size_t bt = (size_t)B * (size_t)T;
    for (size_t i = 0; i < bt; i++) {
        if (inputs[i] < 0 || inputs[i] >= V || (targets && (targets[i] < 0 || targets[i] >= V))) {
            fprintf(stderr, "[ERROR] Token ID out of range [0, %d)\n", V);
            return -1;
        }
    }

    gpt2_ensure_activations(model, B, T);
    memcpy(model->inputs, inputs, bt * sizeof(int));
    if (targets) memcpy(model->targets, targets, bt * sizeof(int));

    size_t btc    = bt * (size_t)C;
    size_t bnh_tt = (size_t)B * (size_t)NH * (size_t)T * (size_t)T;

    /* 1. Token + position embeddings */
    encoder_forward(model->acts.encoded, inputs, model->params.wte, model->params.wpe, B, T, C);

    /* 2. Transformer blocks */
    for (int l = 0; l < L; l++) {
        const float *res = (l == 0) ? model->acts.encoded
                                    : model->acts.residual3 + (size_t)(l - 1) * btc;
        LayerWeights w = slice_layer_weights(model->params, l, (size_t)C);
        LayerActs    a = slice_layer_acts(model->acts, l, bt, (size_t)C, bnh_tt);

        layernorm_forward(a.ln1, a.ln1_mean, a.ln1_rstd, res, w.ln1w, w.ln1b, B, T, C);
        matmul_forward(a.qkv, a.ln1, w.qkvw, w.qkvb, B, T, C, LLM_QKV_FACTOR * C);
        attention_forward(a.atty, a.preatt, a.att, a.qkv, B, T, C, NH);
        matmul_forward(a.attproj, a.atty, w.attprojw, w.attprojb, B, T, C, C);
        residual_forward(a.residual2, res, a.attproj, btc);

        layernorm_forward(a.ln2, a.ln2_mean, a.ln2_rstd, a.residual2, w.ln2w, w.ln2b, B, T, C);
        matmul_forward(a.fch, a.ln2, w.fcw, w.fcb, B, T, C, LLM_MLP_EXPANSION * C);
        gelu_forward(a.fch_gelu, a.fch, LLM_MLP_EXPANSION * btc);
        matmul_forward(a.fcproj, a.fch_gelu, w.fcprojw, w.fcprojb, B, T, LLM_MLP_EXPANSION * C, C);
        residual_forward(a.residual3, a.residual2, a.fcproj, btc);
    }

    /* 3. Final LayerNorm + tied LM head */
    const float *last_res = model->acts.residual3 + (size_t)(L - 1) * btc;
    layernorm_forward(model->acts.lnf, model->acts.lnf_mean, model->acts.lnf_rstd,
                      last_res, model->params.lnfw, model->params.lnfb, B, T, C);
    matmul_forward(model->acts.logits, model->acts.lnf, model->params.wte, NULL, B, T, C, Vp);

    /* 4. Optional softmax + cross-entropy loss */
    if (targets != NULL) {
        softmax_forward(model->acts.probs, model->acts.logits, B, T, V, Vp);
        crossentropy_forward(model->acts.losses, model->acts.probs, targets, B, T, Vp);
        float sum = 0.0f;
        for (size_t i = 0; i < bt; i++) sum += model->acts.losses[i];
        model->mean_loss = sum / (float)bt;
    } else {
        model->mean_loss = -1.0f;
    }
    return 0;
}

const float *gpt2_forward_step(const GPT2 *model, KVCache *cache, int token, int pos) {
    if (!model || !model->params_memory || !cache || !cache->memory) return NULL;

    int V    = model->config.vocab_size;
    int Vp   = model->config.padded_vocab_size;
    int L    = model->config.num_layers;
    int NH   = model->config.num_heads;
    int C    = model->config.channels;
    int maxT = model->config.max_seq_len;

    if (token < 0 || token >= V || pos < 0 || pos >= maxT) return NULL;
    if (cache->config.num_layers != L || cache->config.channels != C ||
        cache->config.max_seq_len != maxT) {
        return NULL;
    }

    int hs = C / NH;
    float scale = 1.0f / sqrtf((float)hs);
    float dummy_mean = 0.0f, dummy_rstd = 0.0f;

    /* 1. Single-token embedding: x = wte[token] + wpe[pos] */
    const float *wte_tok = model->params.wte + (size_t)token * (size_t)C;
    const float *wpe_pos = model->params.wpe + (size_t)pos * (size_t)C;
    for (int c = 0; c < C; c++) {
        cache->x[c] = wte_tok[c] + wpe_pos[c];
    }

    /* 2. Transformer blocks with incremental KV cache */
    for (int l = 0; l < L; l++) {
        LayerWeights w = slice_layer_weights(model->params, l, (size_t)C);
        float *k_layer = cache->k_cache + (size_t)l * (size_t)maxT * (size_t)C;
        float *v_layer = cache->v_cache + (size_t)l * (size_t)maxT * (size_t)C;

        layernorm_forward(cache->ln, &dummy_mean, &dummy_rstd, cache->x, w.ln1w, w.ln1b, 1, 1, C);
        matmul_forward(cache->qkv, cache->ln, w.qkvw, w.qkvb, 1, 1, C, LLM_QKV_FACTOR * C);

        /* Write new K, V into cache at position `pos` */
        const float *q_vec = cache->qkv;
        const float *k_new = cache->qkv + C;
        const float *v_new = cache->qkv + 2 * C;
        memcpy(k_layer + (size_t)pos * (size_t)C, k_new, (size_t)C * sizeof(float));
        memcpy(v_layer + (size_t)pos * (size_t)C, v_new, (size_t)C * sizeof(float));

        /* Multi-head causal attention against cached keys & values [0..pos] */
        for (int h = 0; h < NH; h++) {
            const float *qh = q_vec + h * hs;
            float maxval = -FLT_MAX;
            for (int t2 = 0; t2 <= pos; t2++) {
                const float *kh = k_layer + (size_t)t2 * (size_t)C + h * hs;
                float dot = 0.0f;
                for (int i = 0; i < hs; i++) dot += qh[i] * kh[i];
                dot *= scale;
                cache->att_scores[t2] = dot;
                if (dot > maxval) maxval = dot;
            }
            float expsum = 0.0f;
            for (int t2 = 0; t2 <= pos; t2++) {
                float e = expf(cache->att_scores[t2] - maxval);
                cache->att_scores[t2] = e;
                expsum += e;
            }
            float inv = (expsum > 0.0f) ? (1.0f / expsum) : 0.0f;
            float *out_h = cache->atty + h * hs;
            memset(out_h, 0, (size_t)hs * sizeof(float));
            for (int t2 = 0; t2 <= pos; t2++) {
                float a = cache->att_scores[t2] * inv;
                const float *vh = v_layer + (size_t)t2 * (size_t)C + h * hs;
                for (int i = 0; i < hs; i++) out_h[i] += a * vh[i];
            }
        }

        matmul_forward(cache->proj, cache->atty, w.attprojw, w.attprojb, 1, 1, C, C);
        residual_forward(cache->x, cache->x, cache->proj, (size_t)C);

        layernorm_forward(cache->ln, &dummy_mean, &dummy_rstd, cache->x, w.ln2w, w.ln2b, 1, 1, C);
        matmul_forward(cache->fch, cache->ln, w.fcw, w.fcb, 1, 1, C, LLM_MLP_EXPANSION * C);
        gelu_forward(cache->fch_gelu, cache->fch, (size_t)(LLM_MLP_EXPANSION * C));
        matmul_forward(cache->proj, cache->fch_gelu, w.fcprojw, w.fcprojb, 1, 1, LLM_MLP_EXPANSION * C, C);
        residual_forward(cache->x, cache->x, cache->proj, (size_t)C);
    }

    /* 3. Final LayerNorm + tied LM head */
    layernorm_forward(cache->ln, &dummy_mean, &dummy_rstd, cache->x,
                      model->params.lnfw, model->params.lnfb, 1, 1, C);
    matmul_forward(cache->logits, cache->ln, model->params.wte, NULL, 1, 1, C, Vp);

    cache->seq_len = pos + 1;
    return cache->logits;
}

void gpt2_zero_grad(GPT2 *model) {
    if (model->grads_memory)      memset(model->grads_memory,      0, model->num_parameters * sizeof(float));
    if (model->grads_acts_memory) memset(model->grads_acts_memory, 0, model->num_grad_acts * sizeof(float));
}

int gpt2_backward(GPT2 *model) {
    if (!model || model->mean_loss < 0.0f) {
        fprintf(stderr, "[ERROR] gpt2_backward requires gpt2_forward with targets.\n");
        return -1;
    }

    int B = model->batch_size, T = model->seq_len;
    int V = model->config.vocab_size, Vp = model->config.padded_vocab_size;
    int L = model->config.num_layers, NH = model->config.num_heads, C = model->config.channels;

    if (!model->grads_memory) {
        model->grads_memory = tensor_alloc_params(&model->grads, model->param_sizes);
    }
    if (!model->grads_acts_memory) {
        model->grads_acts_memory = tensor_alloc_grad_acts(
            &model->grads_acts, model->config, B, T, &model->num_grad_acts);
    }
    memset(model->grads_acts_memory, 0, model->num_grad_acts * sizeof(float));

    GradActivationTensors g = model->grads_acts;
    size_t bt     = (size_t)B * (size_t)T;
    size_t btc    = bt * (size_t)C;
    size_t bnh_tt = (size_t)B * (size_t)NH * (size_t)T * (size_t)T;
    /* All 10 per-layer scratch buffers live contiguously before g.dresidual3 */
    size_t layer_scratch_floats = (size_t)(g.dresidual3 - g.dresidual_in);

    fill_const(g.dlosses, bt, 1.0f / (float)bt);
    crossentropy_softmax_backward(g.dlogits, g.dlosses, model->acts.probs, model->targets, B, T, V, Vp);
    matmul_backward(g.dlnf, model->grads.wte, NULL, g.dlogits, model->acts.lnf, model->params.wte, B, T, C, Vp);

    const float *last_res = model->acts.residual3 + (size_t)(L - 1) * btc;
    layernorm_backward(g.dresidual3, model->grads.lnfw, model->grads.lnfb,
                       g.dlnf, last_res, model->params.lnfw,
                       model->acts.lnf_mean, model->acts.lnf_rstd, B, T, C);

    for (int l = L - 1; l >= 0; l--) {
        const float *res_in = (l == 0) ? model->acts.encoded
                                       : model->acts.residual3 + (size_t)(l - 1) * btc;
        memset(g.dresidual_in, 0, layer_scratch_floats * sizeof(float));

        LayerWeights w  = slice_layer_weights(model->params, l, (size_t)C);
        LayerWeights dw = slice_layer_weights(model->grads,  l, (size_t)C);
        LayerActs    a  = slice_layer_acts(model->acts, l, bt, (size_t)C, bnh_tt);

        /* MLP backward */
        residual_backward(g.dresidual2, g.dfcproj, g.dresidual3, btc);
        matmul_backward(g.dfch_gelu, dw.fcprojw, dw.fcprojb, g.dfcproj, a.fch_gelu, w.fcprojw, B, T, LLM_MLP_EXPANSION * C, C);
        gelu_backward(g.dfch, a.fch, g.dfch_gelu, LLM_MLP_EXPANSION * btc);
        matmul_backward(g.dln2, dw.fcw, dw.fcb, g.dfch, a.ln2, w.fcw, B, T, C, LLM_MLP_EXPANSION * C);
        layernorm_backward(g.dresidual2, dw.ln2w, dw.ln2b, g.dln2, a.residual2, w.ln2w, a.ln2_mean, a.ln2_rstd, B, T, C);

        /* Attention backward */
        residual_backward(g.dresidual_in, g.dattproj, g.dresidual2, btc);
        matmul_backward(g.datty, dw.attprojw, dw.attprojb, g.dattproj, a.atty, w.attprojw, B, T, C, C);
        attention_backward(g.dqkv, g.dpreatt, g.datt, g.datty, a.qkv, a.att, B, T, C, NH);
        matmul_backward(g.dln1, dw.qkvw, dw.qkvb, g.dqkv, a.ln1, w.qkvw, B, T, C, LLM_QKV_FACTOR * C);
        layernorm_backward(g.dresidual_in, dw.ln1w, dw.ln1b, g.dln1, res_in, w.ln1w, a.ln1_mean, a.ln1_rstd, B, T, C);

        if (l > 0) memcpy(g.dresidual3, g.dresidual_in, btc * sizeof(float));
    }

    encoder_backward(model->grads.wte, model->grads.wpe, g.dresidual_in, model->inputs, B, T, C);
    return 0;
}

void gpt2_print_summary(const GPT2 *model) {
    const GPT2Config *c = &model->config;
    double mb = (double)(model->num_parameters * sizeof(float)) / LLM_BYTES_PER_MB;
    printf("Model Architecture (GPT-2):\n"
           "  max_seq_len       : %d\n"
           "  vocab_size        : %d (padded: %d)\n"
           "  num_layers        : %d\n"
           "  num_heads         : %d (head_dim: %d)\n"
           "  channels          : %d\n"
           "  parameters        : %zu (%.2f MB FP32)\n"
           "  matmul backend    : %s\n",
           c->max_seq_len, c->vocab_size, c->padded_vocab_size,
           c->num_layers, c->num_heads, c->channels / c->num_heads,
           c->channels, model->num_parameters, mb, matmul_backend_name());
}

void gpt2_free(GPT2 *model) {
    if (!model) return;
    free(model->params_memory);
    free(model->grads_memory);
    free(model->m_memory);
    free(model->v_memory);
    free(model->acts_memory);
    free(model->grads_acts_memory);
    free(model->inputs);
    free(model->targets);
    memset(model, 0, sizeof(GPT2));
}
