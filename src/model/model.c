#include "model.h"
#include "layers.h"
#include "utils.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(USE_ACCELERATE)
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#define LLM_USE_CBLAS 1
#elif defined(USE_OPENBLAS)
#include <cblas.h>
#define LLM_USE_CBLAS 1
#endif

/*
 * GPT-2 Transformer Model Lifecycle (karpathy/llm.c compatible)
 *
 * Connects the 7 standalone layers in src/nn/ into full batched training
 * (gpt2_forward / gpt2_backward) and O(T)-per-token KV-cached inference
 * (gpt2_forward_step).
 */

/* View of one transformer block's parameter (or gradient) slices. */
typedef struct {
    float *ln1w;
    float *ln1b;
    float *qkvw;
    float *qkvb;
    float *attprojw;
    float *attprojb;
    float *ln2w;
    float *ln2b;
    float *fcw;
    float *fcb;
    float *fcprojw;
    float *fcprojb;
} LayerWeights;

/* View of one transformer block's forward activation slices. */
typedef struct {
    float *ln1;
    float *ln1_mean;
    float *ln1_rstd;
    float *qkv;
    float *atty;
    float *preatt;
    float *att;
    float *attproj;
    float *residual2;
    float *ln2;
    float *ln2_mean;
    float *ln2_rstd;
    float *fch;
    float *fch_gelu;
    float *fcproj;
    float *residual3;
} LayerActs;

static LayerWeights slice_weights(ParameterTensors t, int layer, size_t C) {
    size_t idx = (size_t)layer;
    return (LayerWeights){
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
}

static LayerActs slice_acts(ActivationTensors a, int layer, size_t bt, size_t C, size_t bnh_tt) {
    size_t idx = (size_t)layer;
    size_t btc = bt * C;
    return (LayerActs){
        .ln1       = a.ln1       + idx * btc,
        .ln1_mean  = a.ln1_mean  + idx * bt,
        .ln1_rstd  = a.ln1_rstd  + idx * bt,
        .qkv       = a.qkv       + idx * LLM_QKV_FACTOR * btc,
        .atty      = a.atty      + idx * btc,
        .preatt    = a.preatt, /* Reused per-layer scratch (backward never reads preatt) */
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
}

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

/*
 * Single-token causal attention against head-major KV cache (L, NH, maxT, hs).
 * Each head's cached K[0..pos] and V[0..pos] are contiguous (pos+1, hs) matrices,
 * enabling cache-line sequential scans and direct cblas_sgemv acceleration.
 */
static void kv_attention_step(KVCache *cache, int layer, int pos) {
    int   maxT  = cache->config.max_seq_len;
    int   NH    = cache->config.num_heads;
    int   C     = cache->config.channels;
    int   hs    = C / NH;
    int   len   = pos + 1;
    float scale = 1.0f / sqrtf((float)hs);

    size_t head_stride = (size_t)maxT * (size_t)hs;
    size_t layer_base  = (size_t)layer * (size_t)NH * head_stride;
    float *k_layer     = cache->k_cache + layer_base;
    float *v_layer     = cache->v_cache + layer_base;

    for (int h = 0; h < NH; h++) {
        const float *query = cache->qkv + (size_t)(h * hs);
        const float *k_new = cache->qkv + (size_t)C + (size_t)(h * hs);
        const float *v_new = cache->qkv + (size_t)(2 * C) + (size_t)(h * hs);

        float *k_head = k_layer + (size_t)h * head_stride;
        float *v_head = v_layer + (size_t)h * head_stride;
        memcpy(k_head + (size_t)pos * (size_t)hs, k_new, (size_t)hs * sizeof(float));
        memcpy(v_head + (size_t)pos * (size_t)hs, v_new, (size_t)hs * sizeof(float));

        float *scores = cache->att_scores;
#ifdef LLM_USE_CBLAS
        cblas_sgemv(CblasRowMajor, CblasNoTrans,
                    len, hs, scale, k_head, hs, query, 1, 0.0f, scores, 1);
#else
        for (int t2 = 0; t2 < len; t2++) {
            const float *key = k_head + (size_t)t2 * (size_t)hs;
            float dot = 0.0f;
            for (int i = 0; i < hs; i++) {
                dot += query[i] * key[i];
            }
            scores[t2] = dot * scale;
        }
#endif

        float maxval = scores[0];
        for (int t2 = 1; t2 < len; t2++) {
            if (scores[t2] > maxval) maxval = scores[t2];
        }

        float expsum = 0.0f;
#if defined(USE_ACCELERATE)
        if (len >= LLM_ATTN_BLAS_MIN_SEQ) {
            for (int t2 = 0; t2 < len; t2++) {
                scores[t2] -= maxval;
            }
            vvexpf(scores, scores, &len);
            for (int t2 = 0; t2 < len; t2++) {
                expsum += scores[t2];
            }
        } else
#endif
        {
            for (int t2 = 0; t2 < len; t2++) {
                scores[t2] = expf(scores[t2] - maxval);
                expsum += scores[t2];
            }
        }

        float inv_sum = (expsum > 0.0f) ? (1.0f / expsum) : 0.0f;
        for (int t2 = 0; t2 < len; t2++) {
            scores[t2] *= inv_sum;
        }

        float *out_head = cache->atty + (size_t)(h * hs);
#ifdef LLM_USE_CBLAS
        cblas_sgemv(CblasRowMajor, CblasTrans,
                    len, hs, 1.0f, v_head, hs, scores, 1, 0.0f, out_head, 1);
#else
        memset(out_head, 0, (size_t)hs * sizeof(float));
        for (int t2 = 0; t2 < len; t2++) {
            const float *val = v_head + (size_t)t2 * (size_t)hs;
            float w = scores[t2];
            for (int i = 0; i < hs; i++) {
                out_head[i] += w * val[i];
            }
        }
#endif
    }
}

void gpt2_alloc_empty(GPT2 *model, GPT2Config cfg) {
    memset(model, 0, sizeof(GPT2));
    if (!gpt2_config_is_valid(&cfg)) {
        fprintf(stderr, "[ERROR] Invalid GPT2Config (L=%d, NH=%d, C=%d, V=%d, Vp=%d, T=%d)\n",
                cfg.num_layers, cfg.num_heads, cfg.channels,
                cfg.vocab_size, cfg.padded_vocab_size, cfg.max_seq_len);
        exit(EXIT_FAILURE);
    }
    model->config         = cfg;
    model->num_parameters = tensor_fill_param_sizes(model->param_sizes, cfg);
    model->params_memory  = tensor_alloc_params(&model->params, model->param_sizes);
    model->mean_loss      = LLM_LOSS_NONE;
}

void gpt2_init_random(GPT2 *model, GPT2Config cfg, uint64_t *rng) {
    gpt2_alloc_empty(model, cfg);

    size_t V = (size_t)cfg.vocab_size;
    size_t C = (size_t)cfg.channels;
    size_t L = (size_t)cfg.num_layers;
    float std_proj = LLM_INIT_STD_BASE / sqrtf(2.0f * (float)L);

    /* Real vocab rows [0, V) randomized; padded rows [V, Vp) stay 0 */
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
    model->num_grad_acts     = 0;
    model->batch_size        = B;
    model->seq_len           = T;
    model->num_activations   = tensor_fill_act_sizes(model->act_sizes, model->config, B, T);
    model->acts_memory       = tensor_alloc_acts(&model->acts, model->act_sizes);

    size_t bt = (size_t)B * (size_t)T;
    model->inputs  = (int *)CALLOC_CHECK(bt, sizeof(int));
    model->targets = (int *)CALLOC_CHECK(bt, sizeof(int));
}

int gpt2_forward(GPT2 *model, const int *inputs, const int *targets, int B, int T) {
    if (!model || !model->params_memory || !inputs) return -1;

    int V    = model->config.vocab_size;
    int Vp   = model->config.padded_vocab_size;
    int L    = model->config.num_layers;
    int NH   = model->config.num_heads;
    int C    = model->config.channels;
    int maxT = model->config.max_seq_len;

    if (B <= 0 || B > LLM_MAX_ALLOWED_BATCH || T <= 0 || T > maxT ||
        B > INT_MAX / T || B > INT_MAX / NH) {
        fprintf(stderr, "[ERROR] Invalid forward shape B=%d, T=%d (maxT=%d)\n", B, T, maxT);
        return -1;
    }

    size_t bt = (size_t)B * (size_t)T;
    for (size_t i = 0; i < bt; i++) {
        int bad_inp = (inputs[i] < 0 || inputs[i] >= V);
        int bad_tgt = (targets && (targets[i] < 0 || targets[i] >= V));
        if (bad_inp || bad_tgt) {
            fprintf(stderr, "[ERROR] Token ID out of range [0, %d)\n", V);
            return -1;
        }
    }

    ensure_activations(model, B, T);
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
        matmul_forward(a.fcproj, a.fch_gelu, w.fcprojw, w.fcprojb,
                       B, T, LLM_MLP_EXPANSION * C, C);
        residual_forward(a.residual3, a.residual2, a.fcproj, btc);
    }

    /* 3. Final LayerNorm + tied LM head */
    const float *last_res = model->acts.residual3 + (size_t)(L - 1) * btc;
    layernorm_forward(model->acts.lnf, model->acts.lnf_mean, model->acts.lnf_rstd,
                      last_res, model->params.lnfw, model->params.lnfb, B, T, C);
    matmul_forward(model->acts.logits, model->acts.lnf, model->params.wte, NULL, B, T, C, Vp);

    /* 4. Fused cross-entropy loss directly from logits (no probs buffer needed) */
    if (targets) {
        crossentropy_logits_forward(model->acts.losses, model->acts.logits, targets, B, T, V, Vp);
        float loss_sum = 0.0f;
        for (size_t i = 0; i < bt; i++) {
            loss_sum += model->acts.losses[i];
        }
        model->mean_loss = loss_sum / (float)bt;
    } else {
        model->mean_loss = LLM_LOSS_NONE;
    }
    return 0;
}

const float *gpt2_forward_step(const GPT2 *model, KVCache *cache, int token, int pos) {
    if (!model || !model->params_memory || !cache || !cache->memory) return NULL;

    int V    = model->config.vocab_size;
    int Vp   = model->config.padded_vocab_size;
    int L    = model->config.num_layers;
    int C    = model->config.channels;
    int maxT = model->config.max_seq_len;

    if (token < 0 || token >= V || pos < 0 || pos >= maxT) return NULL;
    if (cache->config.num_layers != L || cache->config.channels != C ||
        cache->config.max_seq_len != maxT) {
        return NULL;
    }

    /* 1. Single-token embedding: x = wte[token] + wpe[pos] */
    const float *wte_tok = model->params.wte + (size_t)token * C;
    const float *wpe_pos = model->params.wpe + (size_t)pos * C;
    for (int c = 0; c < C; c++) {
        cache->x[c] = wte_tok[c] + wpe_pos[c];
    }

    /* 2. Transformer blocks with incremental KV cache */
    for (int l = 0; l < L; l++) {
        LayerWeights w = slice_weights(model->params, l, (size_t)C);

        layernorm_forward(cache->ln, NULL, NULL, cache->x, w.ln1w, w.ln1b, 1, 1, C);
        matmul_forward(cache->qkv, cache->ln, w.qkvw, w.qkvb, 1, 1, C, LLM_QKV_FACTOR * C);
        kv_attention_step(cache, l, pos);
        matmul_forward(cache->proj, cache->atty, w.attprojw, w.attprojb, 1, 1, C, C);
        residual_forward(cache->x, cache->x, cache->proj, (size_t)C);

        layernorm_forward(cache->ln, NULL, NULL, cache->x, w.ln2w, w.ln2b, 1, 1, C);
        matmul_forward(cache->fch, cache->ln, w.fcw, w.fcb, 1, 1, C, LLM_MLP_EXPANSION * C);
        gelu_forward(cache->fch_gelu, cache->fch, (size_t)(LLM_MLP_EXPANSION * C));
        matmul_forward(cache->proj, cache->fch_gelu, w.fcprojw, w.fcprojb,
                       1, 1, LLM_MLP_EXPANSION * C, C);
        residual_forward(cache->x, cache->x, cache->proj, (size_t)C);
    }

    /* 3. Final LayerNorm + tied LM head */
    layernorm_forward(cache->ln, NULL, NULL, cache->x,
                      model->params.lnfw, model->params.lnfb, 1, 1, C);
    matmul_forward(cache->logits, cache->ln, model->params.wte, NULL, 1, 1, C, Vp);

    cache->seq_len = pos + 1;
    return cache->logits;
}

void gpt2_zero_grad(GPT2 *model) {
    if (!model) return;
    if (model->grads_memory) {
        memset(model->grads_memory, 0, model->num_parameters * sizeof(float));
    }
}

int gpt2_backward(GPT2 *model) {
    if (!model || model->mean_loss < 0.0f) return -1;

    int B  = model->batch_size;
    int T  = model->seq_len;
    int V  = model->config.vocab_size;
    int Vp = model->config.padded_vocab_size;
    int L  = model->config.num_layers;
    int NH = model->config.num_heads;
    int C  = model->config.channels;

    if (!model->grads_memory) {
        model->grads_memory = tensor_alloc_params(&model->grads, model->param_sizes);
    }
    if (!model->grads_acts_memory) {
        model->grads_acts_memory = tensor_alloc_grad_acts(
            &model->grads_acts, model->config, B, T, &model->num_grad_acts);
    }

    GradActivationTensors g = model->grads_acts;
    size_t bt            = (size_t)B * (size_t)T;
    size_t btc           = bt * (size_t)C;
    size_t bnh_tt        = (size_t)B * (size_t)NH * (size_t)T * (size_t)T;
    size_t scratch_bytes = (size_t)(g.dresidual3 - g.dresidual_in) * sizeof(float);

    /* Clear only buffers accumulated into before the layer loop (dlogits is overwritten). */
    memset(g.dlnf,       0, btc * sizeof(float));
    memset(g.dresidual3, 0, btc * sizeof(float));

    /* 1. Fused loss + LM head + final LayerNorm backward */
    fill_const(g.dlosses, bt, 1.0f / (float)bt);
    crossentropy_logits_backward(g.dlogits, g.dlosses, model->acts.logits, model->targets,
                                 B, T, V, Vp);
    matmul_backward(g.dlnf, model->grads.wte, NULL, g.dlogits, model->acts.lnf,
                    model->params.wte, B, T, C, Vp);
    layernorm_backward(g.dresidual3, model->grads.lnfw, model->grads.lnfb,
                       g.dlnf, model->acts.residual3 + (size_t)(L - 1) * btc,
                       model->params.lnfw, model->acts.lnf_mean, model->acts.lnf_rstd, B, T, C);

    /* 2. Transformer blocks in reverse order */
    for (int l = L - 1; l >= 0; l--) {
        const float *res_in = (l == 0) ? model->acts.encoded
                                       : model->acts.residual3 + (size_t)(l - 1) * btc;
        memset(g.dresidual_in, 0, scratch_bytes);

        LayerWeights w  = slice_weights(model->params, l, (size_t)C);
        LayerWeights dw = slice_weights(model->grads,  l, (size_t)C);
        LayerActs    a  = slice_acts(model->acts, l, bt, (size_t)C, bnh_tt);

        /* MLP backward */
        residual_backward(g.dresidual2, g.dfcproj, g.dresidual3, btc);
        matmul_backward(g.dfch_gelu, dw.fcprojw, dw.fcprojb, g.dfcproj, a.fch_gelu, w.fcprojw,
                        B, T, LLM_MLP_EXPANSION * C, C);
        gelu_backward(g.dfch, a.fch, g.dfch_gelu, LLM_MLP_EXPANSION * btc);
        matmul_backward(g.dln2, dw.fcw, dw.fcb, g.dfch, a.ln2, w.fcw,
                        B, T, C, LLM_MLP_EXPANSION * C);
        layernorm_backward(g.dresidual2, dw.ln2w, dw.ln2b, g.dln2, a.residual2, w.ln2w,
                           a.ln2_mean, a.ln2_rstd, B, T, C);

        /* Attention backward */
        residual_backward(g.dresidual_in, g.dattproj, g.dresidual2, btc);
        matmul_backward(g.datty, dw.attprojw, dw.attprojb, g.dattproj, a.atty, w.attprojw,
                        B, T, C, C);
        attention_backward(g.dqkv, g.dpreatt, g.datt, g.datty, a.qkv, a.att, B, T, C, NH);
        matmul_backward(g.dln1, dw.qkvw, dw.qkvb, g.dqkv, a.ln1, w.qkvw,
                        B, T, C, LLM_QKV_FACTOR * C);
        layernorm_backward(g.dresidual_in, dw.ln1w, dw.ln1b, g.dln1, res_in, w.ln1w,
                           a.ln1_mean, a.ln1_rstd, B, T, C);

        if (l > 0) memcpy(g.dresidual3, g.dresidual_in, btc * sizeof(float));
    }

    /* 3. Embedding backward */
    encoder_backward(model->grads.wte, model->grads.wpe, g.dresidual_in, model->inputs, B, T, C);
    return 0;
}

void gpt2_print_summary(const GPT2 *model) {
    if (!model) return;
    const GPT2Config *c = &model->config;
    double mb = (double)(model->num_parameters * sizeof(float)) / LLM_BYTES_PER_MB;
    printf("Model Architecture (GPT-2): L=%d, NH=%d (d=%d), C=%d, V=%d (pad=%d), maxT=%d\n"
           "  parameters: %zu (%.2f MB FP32) | backend: %s\n",
           c->num_layers, c->num_heads, c->channels / c->num_heads, c->channels,
           c->vocab_size, c->padded_vocab_size, c->max_seq_len,
           model->num_parameters, mb, matmul_backend_name());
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
