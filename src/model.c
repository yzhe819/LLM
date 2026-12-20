#include "model.h"
#include "layers.h"
#include "utils.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * GPT-2 Transformer Model Lifecycle
 *
 * Connects the 7 standalone layers in src/layer_*.c into the standard
 * Pre-LN GPT-2 decoder-only transformer architecture (matching karpathy/llm.c):
 *
 *   tokens -> Embedding (wte + wpe)
 *          -> L x TransformerBlock:
 *               x = x + Attention(LayerNorm1(x))
 *               x = x + MLP(LayerNorm2(x))
 *          -> Final LayerNorm
 *          -> LM Head (tied to wte) -> logits -> Softmax -> Cross-Entropy Loss
 */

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

    size_t V    = (size_t)config.vocab_size;
    size_t C    = (size_t)config.channels;
    size_t maxT = (size_t)config.max_seq_len;
    size_t L    = (size_t)config.num_layers;

    /* Standard GPT-2 initialization scales */
    float std_base = 0.02f;
    float std_pos  = 0.01f;
    float std_proj = 0.02f / sqrtf(2.0f * (float)L); /* Residual projection scaling */

    /* Token embeddings: initialize real vocab rows [0, V), keep [V, Vp) zero */
    for (size_t i = 0; i < V * C; i++) {
        model->params.wte[i] = llm_rand_normal(rng_state) * std_base;
    }

    /* Position embeddings */
    for (size_t i = 0; i < maxT * C; i++) {
        model->params.wpe[i] = llm_rand_normal(rng_state) * std_pos;
    }

    /* LayerNorm weights start at 1.0 (biases already 0.0 from calloc) */
    for (size_t i = 0; i < L * C; i++) {
        model->params.ln1w[i] = 1.0f;
        model->params.ln2w[i] = 1.0f;
    }
    for (size_t i = 0; i < C; i++) {
        model->params.lnfw[i] = 1.0f;
    }

    /* Attention QKV & MLP up-projection weights */
    for (size_t i = 0; i < model->param_sizes[4]; i++) {
        model->params.qkvw[i] = llm_rand_normal(rng_state) * std_base;
    }
    for (size_t i = 0; i < model->param_sizes[10]; i++) {
        model->params.fcw[i] = llm_rand_normal(rng_state) * std_base;
    }

    /* Residual output projections scaled by 1 / sqrt(2 * L) */
    for (size_t i = 0; i < model->param_sizes[6]; i++) {
        model->params.attprojw[i] = llm_rand_normal(rng_state) * std_proj;
    }
    for (size_t i = 0; i < model->param_sizes[12]; i++) {
        model->params.fcprojw[i] = llm_rand_normal(rng_state) * std_proj;
    }
}

void gpt2_ensure_optimizer_state(GPT2 *model) {
    if (model->m_memory == NULL) {
        model->m_memory = (float *)CALLOC_CHECK(model->num_parameters, sizeof(float));
        model->v_memory = (float *)CALLOC_CHECK(model->num_parameters, sizeof(float));
    }
}

static void gpt2_ensure_activations(GPT2 *model, int B, int T) {
    if (model->acts_memory != NULL && model->batch_size == B && model->seq_len == T) {
        return; /* Existing buffers already match (B, T) */
    }

    /* Release previous buffers if dimensions changed */
    free(model->acts_memory);
    free(model->grads_acts_memory);
    free(model->inputs);
    free(model->targets);

    model->acts_memory = NULL;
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

void gpt2_forward(GPT2 *model, const int *inputs, const int *targets, int B, int T) {
    if (model->params_memory == NULL) {
        fprintf(stderr, "[ERROR] gpt2_forward called before model was initialized or loaded.\n");
        exit(EXIT_FAILURE);
    }

    int V    = model->config.vocab_size;
    int Vp   = model->config.padded_vocab_size;
    int L    = model->config.num_layers;
    int NH   = model->config.num_heads;
    int C    = model->config.channels;
    int maxT = model->config.max_seq_len;

    if (B <= 0 || T <= 0 || T > maxT) {
        fprintf(stderr, "[ERROR] Invalid forward dimensions B=%d, T=%d (max_seq_len=%d)\n",
                B, T, maxT);
        exit(EXIT_FAILURE);
    }

    /* Validate token IDs up front to prevent out-of-bounds embedding reads */
    size_t bt = (size_t)B * (size_t)T;
    for (size_t i = 0; i < bt; i++) {
        if (inputs[i] < 0 || inputs[i] >= V) {
            fprintf(stderr, "[ERROR] Input token %d out of range [0, %d)\n", inputs[i], V);
            exit(EXIT_FAILURE);
        }
        if (targets != NULL && (targets[i] < 0 || targets[i] >= V)) {
            fprintf(stderr, "[ERROR] Target token %d out of range [0, %d)\n", targets[i], V);
            exit(EXIT_FAILURE);
        }
    }

    gpt2_ensure_activations(model, B, T);

    /* Cache inputs and targets so gpt2_backward() can reuse them */
    memcpy(model->inputs, inputs, bt * sizeof(int));
    if (targets != NULL) {
        memcpy(model->targets, targets, bt * sizeof(int));
    }

    ParameterTensors  params = model->params;
    ActivationTensors acts   = model->acts;

    /* 1. Token + position embeddings */
    encoder_forward(acts.encoded, inputs, params.wte, params.wpe, B, T, C);

    /* 2. Stack of L Transformer blocks */
    size_t btc   = bt * (size_t)C;
    size_t bt3c  = bt * (size_t)(3 * C);
    size_t bt4c  = bt * (size_t)(4 * C);
    size_t bnh_tt = (size_t)B * (size_t)NH * (size_t)T * (size_t)T;

    for (int l = 0; l < L; l++) {
        const float *residual = (l == 0) ? acts.encoded
                                         : acts.residual3 + (size_t)(l - 1) * btc;

        /* Layer parameters */
        const float *ln1w     = params.ln1w     + (size_t)l * C;
        const float *ln1b     = params.ln1b     + (size_t)l * C;
        const float *qkvw     = params.qkvw     + (size_t)l * (3 * C) * C;
        const float *qkvb     = params.qkvb     + (size_t)l * (3 * C);
        const float *attprojw = params.attprojw + (size_t)l * C * C;
        const float *attprojb = params.attprojb + (size_t)l * C;
        const float *ln2w     = params.ln2w     + (size_t)l * C;
        const float *ln2b     = params.ln2b     + (size_t)l * C;
        const float *fcw      = params.fcw      + (size_t)l * (4 * C) * C;
        const float *fcb      = params.fcb      + (size_t)l * (4 * C);
        const float *fcprojw  = params.fcprojw  + (size_t)l * C * (4 * C);
        const float *fcprojb  = params.fcprojb  + (size_t)l * C;

        /* Layer activation slices */
        float *ln1       = acts.ln1       + (size_t)l * btc;
        float *ln1_mean  = acts.ln1_mean  + (size_t)l * bt;
        float *ln1_rstd  = acts.ln1_rstd  + (size_t)l * bt;
        float *qkv       = acts.qkv       + (size_t)l * bt3c;
        float *atty      = acts.atty      + (size_t)l * btc;
        float *preatt    = acts.preatt    + (size_t)l * bnh_tt;
        float *att       = acts.att       + (size_t)l * bnh_tt;
        float *attproj   = acts.attproj   + (size_t)l * btc;
        float *residual2 = acts.residual2 + (size_t)l * btc;
        float *ln2       = acts.ln2       + (size_t)l * btc;
        float *ln2_mean  = acts.ln2_mean  + (size_t)l * bt;
        float *ln2_rstd  = acts.ln2_rstd  + (size_t)l * bt;
        float *fch       = acts.fch       + (size_t)l * bt4c;
        float *fch_gelu  = acts.fch_gelu  + (size_t)l * bt4c;
        float *fcproj    = acts.fcproj    + (size_t)l * btc;
        float *residual3 = acts.residual3 + (size_t)l * btc;

        /* Attention sub-block */
        layernorm_forward(ln1, ln1_mean, ln1_rstd, residual, ln1w, ln1b, B, T, C);
        matmul_forward(qkv, ln1, qkvw, qkvb, B, T, C, 3 * C);
        attention_forward(atty, preatt, att, qkv, B, T, C, NH);
        matmul_forward(attproj, atty, attprojw, attprojb, B, T, C, C);
        residual_forward(residual2, residual, attproj, (int)btc);

        /* Feed-forward (MLP) sub-block */
        layernorm_forward(ln2, ln2_mean, ln2_rstd, residual2, ln2w, ln2b, B, T, C);
        matmul_forward(fch, ln2, fcw, fcb, B, T, C, 4 * C);
        gelu_forward(fch_gelu, fch, (int)bt4c);
        matmul_forward(fcproj, fch_gelu, fcprojw, fcprojb, B, T, 4 * C, C);
        residual_forward(residual3, residual2, fcproj, (int)btc);
    }

    /* 3. Final LayerNorm and tied language-modeling head */
    const float *last_residual = acts.residual3 + (size_t)(L - 1) * btc;
    layernorm_forward(acts.lnf, acts.lnf_mean, acts.lnf_rstd,
                      last_residual, params.lnfw, params.lnfb, B, T, C);
    matmul_forward(acts.logits, acts.lnf, params.wte, NULL, B, T, C, Vp);

    /* 4. Optional softmax + cross-entropy loss (skipped during fast inference) */
    if (targets != NULL) {
        softmax_forward(acts.probs, acts.logits, B, T, V, Vp);
        crossentropy_forward(acts.losses, acts.probs, targets, B, T, Vp);

        float loss_sum = 0.0f;
        for (size_t i = 0; i < bt; i++) {
            loss_sum += acts.losses[i];
        }
        model->mean_loss = loss_sum / (float)bt;
    } else {
        model->mean_loss = -1.0f;
    }
}

void gpt2_zero_grad(GPT2 *model) {
    if (model->grads_memory != NULL) {
        memset(model->grads_memory, 0, model->num_parameters * sizeof(float));
    }
    if (model->grads_acts_memory != NULL) {
        memset(model->grads_acts_memory, 0, model->num_grad_acts * sizeof(float));
    }
}

void gpt2_backward(GPT2 *model) {
    if (model->mean_loss < 0.0f) {
        fprintf(stderr, "[ERROR] gpt2_backward requires a preceding gpt2_forward with targets.\n");
        exit(EXIT_FAILURE);
    }

    int B  = model->batch_size;
    int T  = model->seq_len;
    int V  = model->config.vocab_size;
    int Vp = model->config.padded_vocab_size;
    int L  = model->config.num_layers;
    int NH = model->config.num_heads;
    int C  = model->config.channels;

    /* Lazily allocate gradient buffers on first backward pass */
    if (model->grads_memory == NULL) {
        model->grads_memory = tensor_alloc_params(&model->grads, model->param_sizes);
    }
    if (model->grads_acts_memory == NULL) {
        model->grads_acts_memory = tensor_alloc_grad_acts(
            &model->grads_acts, model->config, B, T, &model->num_grad_acts);
    }

    /* Always clear scratch activation gradients before backprop */
    memset(model->grads_acts_memory, 0, model->num_grad_acts * sizeof(float));

    ParameterTensors      params = model->params;
    ParameterTensors      grads  = model->grads;
    ActivationTensors     acts   = model->acts;
    GradActivationTensors gacts  = model->grads_acts;

    size_t bt   = (size_t)B * (size_t)T;
    size_t btc  = bt * (size_t)C;
    size_t bt3c = bt * (size_t)(3 * C);
    size_t bt4c = bt * (size_t)(4 * C);
    size_t bnh_tt = (size_t)B * (size_t)NH * (size_t)T * (size_t)T;

    /* 1. Seed gradient of mean cross-entropy loss: dL/dloss[b, t] = 1 / (B * T) */
    float dloss_mean = 1.0f / (float)bt;
    for (size_t i = 0; i < bt; i++) {
        gacts.dlosses[i] = dloss_mean;
    }

    /* 2. Backprop through Softmax + Cross-Entropy */
    crossentropy_softmax_backward(gacts.dlogits, gacts.dlosses,
                                  acts.probs, model->targets, B, T, V, Vp);

    /* 3. Backprop through LM head (accumulates into grads.wte) */
    matmul_backward(gacts.dlnf, grads.wte, NULL,
                    gacts.dlogits, acts.lnf, params.wte, B, T, C, Vp);

    /* 4. Backprop through Final LayerNorm -> populates gacts.dresidual3 */
    const float *last_residual = acts.residual3 + (size_t)(L - 1) * btc;
    layernorm_backward(gacts.dresidual3, grads.lnfw, grads.lnfb,
                       gacts.dlnf, last_residual, params.lnfw,
                       acts.lnf_mean, acts.lnf_rstd, B, T, C);

    /* 5. Backprop through Transformer blocks in reverse order: L-1 down to 0 */
    for (int l = L - 1; l >= 0; l--) {
        const float *residual_in = (l == 0) ? acts.encoded
                                            : acts.residual3 + (size_t)(l - 1) * btc;

        /* Clear single-layer scratch buffers (except incoming gacts.dresidual3) */
        memset(gacts.dresidual_in, 0, btc  * sizeof(float));
        memset(gacts.dresidual2,   0, btc  * sizeof(float));
        memset(gacts.dln1,         0, btc  * sizeof(float));
        memset(gacts.dqkv,         0, bt3c * sizeof(float));
        memset(gacts.datty,        0, btc  * sizeof(float));
        memset(gacts.dattproj,     0, btc  * sizeof(float));
        memset(gacts.dln2,         0, btc  * sizeof(float));
        memset(gacts.dfch,         0, bt4c * sizeof(float));
        memset(gacts.dfch_gelu,    0, bt4c * sizeof(float));
        memset(gacts.dfcproj,      0, btc  * sizeof(float));

        /* Layer parameter & gradient pointers */
        const float *ln1w     = params.ln1w     + (size_t)l * C;
        const float *qkvw     = params.qkvw     + (size_t)l * (3 * C) * C;
        const float *attprojw = params.attprojw + (size_t)l * C * C;
        const float *ln2w     = params.ln2w     + (size_t)l * C;
        const float *fcw      = params.fcw      + (size_t)l * (4 * C) * C;
        const float *fcprojw  = params.fcprojw  + (size_t)l * C * (4 * C);

        float *dln1w     = grads.ln1w     + (size_t)l * C;
        float *dln1b     = grads.ln1b     + (size_t)l * C;
        float *dqkvw     = grads.qkvw     + (size_t)l * (3 * C) * C;
        float *dqkvb     = grads.qkvb     + (size_t)l * (3 * C);
        float *dattprojw = grads.attprojw + (size_t)l * C * C;
        float *dattprojb = grads.attprojb + (size_t)l * C;
        float *dln2w     = grads.ln2w     + (size_t)l * C;
        float *dln2b     = grads.ln2b     + (size_t)l * C;
        float *dfcw      = grads.fcw      + (size_t)l * (4 * C) * C;
        float *dfcb      = grads.fcb      + (size_t)l * (4 * C);
        float *dfcprojw  = grads.fcprojw  + (size_t)l * C * (4 * C);
        float *dfcprojb  = grads.fcprojb  + (size_t)l * C;

        /* Saved forward activations for layer l */
        const float *ln1       = acts.ln1       + (size_t)l * btc;
        const float *ln1_mean  = acts.ln1_mean  + (size_t)l * bt;
        const float *ln1_rstd  = acts.ln1_rstd  + (size_t)l * bt;
        const float *qkv       = acts.qkv       + (size_t)l * bt3c;
        const float *atty      = acts.atty      + (size_t)l * btc;
        const float *att       = acts.att       + (size_t)l * bnh_tt;
        const float *residual2 = acts.residual2 + (size_t)l * btc;
        const float *ln2       = acts.ln2       + (size_t)l * btc;
        const float *ln2_mean  = acts.ln2_mean  + (size_t)l * bt;
        const float *ln2_rstd  = acts.ln2_rstd  + (size_t)l * bt;
        const float *fch       = acts.fch       + (size_t)l * bt4c;
        const float *fch_gelu  = acts.fch_gelu  + (size_t)l * bt4c;

        /* MLP sub-block backward */
        residual_backward(gacts.dresidual2, gacts.dfcproj, gacts.dresidual3, (int)btc);
        matmul_backward(gacts.dfch_gelu, dfcprojw, dfcprojb,
                        gacts.dfcproj, fch_gelu, fcprojw, B, T, 4 * C, C);
        gelu_backward(gacts.dfch, fch, gacts.dfch_gelu, (int)bt4c);
        matmul_backward(gacts.dln2, dfcw, dfcb,
                        gacts.dfch, ln2, fcw, B, T, C, 4 * C);
        layernorm_backward(gacts.dresidual2, dln2w, dln2b,
                           gacts.dln2, residual2, ln2w, ln2_mean, ln2_rstd, B, T, C);

        /* Attention sub-block backward */
        residual_backward(gacts.dresidual_in, gacts.dattproj, gacts.dresidual2, (int)btc);
        matmul_backward(gacts.datty, dattprojw, dattprojb,
                        gacts.dattproj, atty, attprojw, B, T, C, C);
        attention_backward(gacts.dqkv, gacts.dpreatt, gacts.datt,
                           gacts.datty, qkv, att, B, T, C, NH);
        matmul_backward(gacts.dln1, dqkvw, dqkvb,
                        gacts.dqkv, ln1, qkvw, B, T, C, 3 * C);
        layernorm_backward(gacts.dresidual_in, dln1w, dln1b,
                           gacts.dln1, residual_in, ln1w, ln1_mean, ln1_rstd, B, T, C);

        /* Hand gradient off as the incoming dresidual3 of layer l - 1 */
        if (l > 0) {
            memcpy(gacts.dresidual3, gacts.dresidual_in, btc * sizeof(float));
        }
    }

    /* 6. Backprop into token & position embeddings */
    encoder_backward(grads.wte, grads.wpe, gacts.dresidual_in, model->inputs, B, T, C);
}

void gpt2_print_summary(const GPT2 *model) {
    const GPT2Config *c = &model->config;
    double mb = (double)(model->num_parameters * sizeof(float)) / (1024.0 * 1024.0);
    printf("Model Architecture (GPT-2):\n");
    printf("  max_seq_len       : %d\n", c->max_seq_len);
    printf("  vocab_size        : %d (padded: %d)\n", c->vocab_size, c->padded_vocab_size);
    printf("  num_layers        : %d\n", c->num_layers);
    printf("  num_heads         : %d (head_dim: %d)\n", c->num_heads, c->channels / c->num_heads);
    printf("  channels          : %d\n", c->channels);
    printf("  parameters        : %zu (%.2f MB FP32)\n", model->num_parameters, mb);
    printf("  matmul backend    : %s\n", matmul_backend_name());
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
