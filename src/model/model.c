#include "model.h"
#include "layers.h"
#include "utils.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    float *ln1w, *ln1b, *qkvw, *qkvb, *attprojw, *attprojb;
    float *ln2w, *ln2b, *fcw, *fcb, *fcprojw, *fcprojb;
} LayerWeights;

typedef struct {
    float *ln1, *ln1_mean, *ln1_rstd, *qkv, *atty, *preatt, *att, *attproj, *residual2;
    float *ln2, *ln2_mean, *ln2_rstd, *fch, *fch_gelu, *fcproj, *residual3;
} LayerActs;

static LayerWeights slice_weights(ParameterTensors t, int l, size_t C) {
    size_t i = (size_t)l;
    return (LayerWeights){
        t.ln1w + i * C, t.ln1b + i * C,
        t.qkvw + i * LLM_QKV_FACTOR * C * C, t.qkvb + i * LLM_QKV_FACTOR * C,
        t.attprojw + i * C * C, t.attprojb + i * C,
        t.ln2w + i * C, t.ln2b + i * C,
        t.fcw + i * LLM_MLP_EXPANSION * C * C, t.fcb + i * LLM_MLP_EXPANSION * C,
        t.fcprojw + i * C * LLM_MLP_EXPANSION * C, t.fcprojb + i * C
    };
}

static LayerActs slice_acts(ActivationTensors a, int l, size_t bt, size_t C, size_t bnh_tt) {
    size_t i = (size_t)l, btc = bt * C;
    return (LayerActs){
        a.ln1 + i * btc, a.ln1_mean + i * bt, a.ln1_rstd + i * bt,
        a.qkv + i * LLM_QKV_FACTOR * btc, a.atty + i * btc, a.preatt + i * bnh_tt,
        a.att + i * bnh_tt, a.attproj + i * btc, a.residual2 + i * btc,
        a.ln2 + i * btc, a.ln2_mean + i * bt, a.ln2_rstd + i * bt,
        a.fch + i * LLM_MLP_EXPANSION * btc, a.fch_gelu + i * LLM_MLP_EXPANSION * btc,
        a.fcproj + i * btc, a.residual3 + i * btc
    };
}

static void fill_normal(float *dst, size_t n, float std, uint64_t *rng) {
    for (size_t i = 0; i < n; i++) dst[i] = llm_rand_normal(rng) * std;
}

static void fill_const(float *dst, size_t n, float val) {
    for (size_t i = 0; i < n; i++) dst[i] = val;
}

void gpt2_alloc_empty(GPT2 *model, GPT2Config cfg) {
    memset(model, 0, sizeof(GPT2));
    if (!gpt2_config_is_valid(&cfg)) {
        fprintf(stderr, "[ERROR] Invalid GPT2Config (L=%d, NH=%d, C=%d, V=%d, Vp=%d, T=%d)\n",
                cfg.num_layers, cfg.num_heads, cfg.channels,
                cfg.vocab_size, cfg.padded_vocab_size, cfg.max_seq_len);
        exit(EXIT_FAILURE);
    }
    model->config = cfg;
    model->num_parameters = tensor_fill_param_sizes(model->param_sizes, cfg);
    model->params_memory = tensor_alloc_params(&model->params, model->param_sizes);
    model->mean_loss = LLM_LOSS_NONE;
}

void gpt2_init_random(GPT2 *model, GPT2Config cfg, uint64_t *rng) {
    gpt2_alloc_empty(model, cfg);
    size_t V = (size_t)cfg.vocab_size, C = (size_t)cfg.channels, L = (size_t)cfg.num_layers;
    float std_proj = LLM_INIT_STD_BASE / sqrtf(2.0f * (float)L);

    fill_normal(model->params.wte,      V * C,                             LLM_INIT_STD_BASE, rng);
    fill_normal(model->params.wpe,      model->param_sizes[PARAM_IDX_WPE], LLM_INIT_STD_POS,  rng);
    fill_normal(model->params.qkvw,     model->param_sizes[PARAM_IDX_QKVW],     LLM_INIT_STD_BASE, rng);
    fill_normal(model->params.fcw,      model->param_sizes[PARAM_IDX_FCW],      LLM_INIT_STD_BASE, rng);
    fill_normal(model->params.attprojw, model->param_sizes[PARAM_IDX_ATTPROJW], std_proj, rng);
    fill_normal(model->params.fcprojw,  model->param_sizes[PARAM_IDX_FCPROJW],  std_proj, rng);
    fill_const(model->params.ln1w, L * C, LLM_INIT_LN_WEIGHT);
    fill_const(model->params.ln2w, L * C, LLM_INIT_LN_WEIGHT);
    fill_const(model->params.lnfw, C,     LLM_INIT_LN_WEIGHT);
}

void gpt2_ensure_optimizer_state(GPT2 *model) {
    if (!model || model->m_memory) return;
    model->m_memory = (float *)CALLOC_CHECK(model->num_parameters, sizeof(float));
    model->v_memory = (float *)CALLOC_CHECK(model->num_parameters, sizeof(float));
}

static void ensure_activations(GPT2 *model, int B, int T) {
    if (model->acts_memory && model->batch_size == B && model->seq_len == T) return;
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
    if (!model || !model->params_memory || !inputs) return -1;
    int V = model->config.vocab_size, Vp = model->config.padded_vocab_size;
    int L = model->config.num_layers, NH = model->config.num_heads;
    int C = model->config.channels, maxT = model->config.max_seq_len;
    if (B <= 0 || B > LLM_MAX_ALLOWED_BATCH || T <= 0 || T > maxT ||
        B > INT_MAX / T || B > INT_MAX / NH) {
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

    ensure_activations(model, B, T);
    memcpy(model->inputs, inputs, bt * sizeof(int));
    if (targets) memcpy(model->targets, targets, bt * sizeof(int));

    size_t btc = bt * (size_t)C, bnh_tt = (size_t)B * (size_t)NH * (size_t)T * (size_t)T;
    encoder_forward(model->acts.encoded, inputs, model->params.wte, model->params.wpe, B, T, C);

    for (int l = 0; l < L; l++) {
        const float *res = (l == 0) ? model->acts.encoded
                                    : model->acts.residual3 + (size_t)(l - 1) * btc;
        LayerWeights w = slice_weights(model->params, l, (size_t)C);
        LayerActs    a = slice_acts(model->acts, l, bt, (size_t)C, bnh_tt);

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

    const float *last_res = model->acts.residual3 + (size_t)(L - 1) * btc;
    layernorm_forward(model->acts.lnf, model->acts.lnf_mean, model->acts.lnf_rstd,
                      last_res, model->params.lnfw, model->params.lnfb, B, T, C);
    matmul_forward(model->acts.logits, model->acts.lnf, model->params.wte, NULL, B, T, C, Vp);

    if (targets) {
        softmax_forward(model->acts.probs, model->acts.logits, B, T, V, Vp);
        crossentropy_forward(model->acts.losses, model->acts.probs, targets, B, T, Vp);
        float sum = 0.0f;
        for (size_t i = 0; i < bt; i++) sum += model->acts.losses[i];
        model->mean_loss = sum / (float)bt;
    } else {
        model->mean_loss = LLM_LOSS_NONE;
    }
    return 0;
}

const float *gpt2_forward_step(const GPT2 *model, KVCache *cache, int token, int pos) {
    if (!model || !model->params_memory || !cache || !cache->memory) return NULL;
    int V = model->config.vocab_size, Vp = model->config.padded_vocab_size;
    int L = model->config.num_layers, NH = model->config.num_heads;
    int C = model->config.channels, maxT = model->config.max_seq_len;
    if (token < 0 || token >= V || pos < 0 || pos >= maxT ||
        cache->config.num_layers != L || cache->config.channels != C ||
        cache->config.max_seq_len != maxT) {
        return NULL;
    }

    int hs = C / NH;
    float scale = 1.0f / sqrtf((float)hs);
    const float *wte_tok = model->params.wte + (size_t)token * C;
    const float *wpe_pos = model->params.wpe + (size_t)pos * C;
    for (int c = 0; c < C; c++) cache->x[c] = wte_tok[c] + wpe_pos[c];

    for (int l = 0; l < L; l++) {
        LayerWeights w = slice_weights(model->params, l, (size_t)C);
        float *kl = cache->k_cache + (size_t)l * maxT * C;
        float *vl = cache->v_cache + (size_t)l * maxT * C;

        layernorm_forward(cache->ln, NULL, NULL, cache->x, w.ln1w, w.ln1b, 1, 1, C);
        matmul_forward(cache->qkv, cache->ln, w.qkvw, w.qkvb, 1, 1, C, LLM_QKV_FACTOR * C);
        memcpy(kl + (size_t)pos * C, cache->qkv + C,     (size_t)C * sizeof(float));
        memcpy(vl + (size_t)pos * C, cache->qkv + 2 * C, (size_t)C * sizeof(float));

        for (int h = 0; h < NH; h++) {
            const float *qh = cache->qkv + h * hs;
            float maxval = -FLT_MAX, expsum = 0.0f;
            for (int t2 = 0; t2 <= pos; t2++) {
                const float *kh = kl + (size_t)t2 * C + h * hs;
                float dot = 0.0f;
                for (int i = 0; i < hs; i++) dot += qh[i] * kh[i];
                cache->att_scores[t2] = dot * scale;
                if (cache->att_scores[t2] > maxval) maxval = cache->att_scores[t2];
            }
            for (int t2 = 0; t2 <= pos; t2++) {
                cache->att_scores[t2] = expf(cache->att_scores[t2] - maxval);
                expsum += cache->att_scores[t2];
            }
            float inv = (expsum > 0.0f) ? (1.0f / expsum) : 0.0f;
            float *out_h = cache->atty + h * hs;
            memset(out_h, 0, (size_t)hs * sizeof(float));
            for (int t2 = 0; t2 <= pos; t2++) {
                const float *vh = vl + (size_t)t2 * C + h * hs;
                float a = cache->att_scores[t2] * inv;
                for (int i = 0; i < hs; i++) out_h[i] += a * vh[i];
            }
        }
        matmul_forward(cache->proj, cache->atty, w.attprojw, w.attprojb, 1, 1, C, C);
        residual_forward(cache->x, cache->x, cache->proj, (size_t)C);

        layernorm_forward(cache->ln, NULL, NULL, cache->x, w.ln2w, w.ln2b, 1, 1, C);
        matmul_forward(cache->fch, cache->ln, w.fcw, w.fcb, 1, 1, C, LLM_MLP_EXPANSION * C);
        gelu_forward(cache->fch_gelu, cache->fch, (size_t)(LLM_MLP_EXPANSION * C));
        matmul_forward(cache->proj, cache->fch_gelu, w.fcprojw, w.fcprojb, 1, 1, LLM_MLP_EXPANSION * C, C);
        residual_forward(cache->x, cache->x, cache->proj, (size_t)C);
    }

    layernorm_forward(cache->ln, NULL, NULL, cache->x, model->params.lnfw, model->params.lnfb, 1, 1, C);
    matmul_forward(cache->logits, cache->ln, model->params.wte, NULL, 1, 1, C, Vp);
    cache->seq_len = pos + 1;
    return cache->logits;
}

void gpt2_zero_grad(GPT2 *model) {
    if (!model) return;
    if (model->grads_memory)      memset(model->grads_memory,      0, model->num_parameters * sizeof(float));
    if (model->grads_acts_memory) memset(model->grads_acts_memory, 0, model->num_grad_acts * sizeof(float));
}

int gpt2_backward(GPT2 *model) {
    if (!model || model->mean_loss < 0.0f) return -1;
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
    size_t bt = (size_t)B * (size_t)T, btc = bt * (size_t)C;
    size_t bnh_tt = (size_t)B * (size_t)NH * (size_t)T * (size_t)T;
    size_t scratch_bytes = (size_t)(g.dresidual3 - g.dresidual_in) * sizeof(float);

    fill_const(g.dlosses, bt, 1.0f / (float)bt);
    crossentropy_softmax_backward(g.dlogits, g.dlosses, model->acts.probs, model->targets, B, T, V, Vp);
    matmul_backward(g.dlnf, model->grads.wte, NULL, g.dlogits, model->acts.lnf, model->params.wte, B, T, C, Vp);
    layernorm_backward(g.dresidual3, model->grads.lnfw, model->grads.lnfb,
                       g.dlnf, model->acts.residual3 + (size_t)(L - 1) * btc,
                       model->params.lnfw, model->acts.lnf_mean, model->acts.lnf_rstd, B, T, C);

    for (int l = L - 1; l >= 0; l--) {
        const float *res_in = (l == 0) ? model->acts.encoded
                                       : model->acts.residual3 + (size_t)(l - 1) * btc;
        memset(g.dresidual_in, 0, scratch_bytes);
        LayerWeights w = slice_weights(model->params, l, (size_t)C);
        LayerWeights dw = slice_weights(model->grads, l, (size_t)C);
        LayerActs    a = slice_acts(model->acts, l, bt, (size_t)C, bnh_tt);

        residual_backward(g.dresidual2, g.dfcproj, g.dresidual3, btc);
        matmul_backward(g.dfch_gelu, dw.fcprojw, dw.fcprojb, g.dfcproj, a.fch_gelu, w.fcprojw, B, T, LLM_MLP_EXPANSION * C, C);
        gelu_backward(g.dfch, a.fch, g.dfch_gelu, LLM_MLP_EXPANSION * btc);
        matmul_backward(g.dln2, dw.fcw, dw.fcb, g.dfch, a.ln2, w.fcw, B, T, C, LLM_MLP_EXPANSION * C);
        layernorm_backward(g.dresidual2, dw.ln2w, dw.ln2b, g.dln2, a.residual2, w.ln2w, a.ln2_mean, a.ln2_rstd, B, T, C);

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
    if (!model) return;
    const GPT2Config *c = &model->config;
    printf("Model Architecture (GPT-2): L=%d, NH=%d (d=%d), C=%d, V=%d (pad=%d), maxT=%d\n"
           "  parameters: %zu (%.2f MB FP32) | backend: %s\n",
           c->num_layers, c->num_heads, c->channels / c->num_heads, c->channels,
           c->vocab_size, c->padded_vocab_size, c->max_seq_len,
           model->num_parameters, (double)(model->num_parameters * sizeof(float)) / LLM_BYTES_PER_MB,
           matmul_backend_name());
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
