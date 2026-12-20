#include "model.h"
#include "layers.h"
#include "utils.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/*
 * GPT-2 Transformer Model Lifecycle (karpathy/llm.c wire-compatible)
 *
 * Connects the 7 modular neural network layers in src/nn/ into full batched
 * training (gpt2_forward / gpt2_backward) and O(seq_len)-per-token KV-cached
 * autoregressive inference (gpt2_forward_step).
 */

/* View of a single transformer block's parameter or parameter-gradient slices. */
typedef struct {
    float *attn_norm_weight;
    float *attn_norm_bias;
    float *qkv_weight;
    float *qkv_bias;
    float *attn_proj_weight;
    float *attn_proj_bias;
    float *mlp_norm_weight;
    float *mlp_norm_bias;
    float *mlp_up_weight;
    float *mlp_up_bias;
    float *mlp_down_weight;
    float *mlp_down_bias;
} BlockParamView;

/* View of a single transformer block's forward activation slices. */
typedef struct {
    float *attn_norm;
    float *attn_norm_mean;
    float *attn_norm_inv_std;
    float *qkv;
    float *attn_output;
    float *attn_scores;
    float *attn_weights;
    float *attn_proj;
    float *post_attn_residual;
    float *mlp_norm;
    float *mlp_norm_mean;
    float *mlp_norm_inv_std;
    float *mlp_hidden;
    float *mlp_activated;
    float *mlp_proj;
    float *post_mlp_residual;
} BlockActivationView;

static BlockParamView slice_block_params(ParameterTensors tensors,
                                         int layer_idx, size_t channels) {
    size_t layer       = (size_t)layer_idx;
    size_t matrix_size = channels * channels;
    return (BlockParamView){
        .attn_norm_weight = tensors.attn_norm_weight + layer * channels,
        .attn_norm_bias   = tensors.attn_norm_bias   + layer * channels,
        .qkv_weight       = tensors.qkv_weight       + layer * LLM_QKV_FACTOR * matrix_size,
        .qkv_bias         = tensors.qkv_bias         + layer * LLM_QKV_FACTOR * channels,
        .attn_proj_weight = tensors.attn_proj_weight + layer * matrix_size,
        .attn_proj_bias   = tensors.attn_proj_bias   + layer * channels,
        .mlp_norm_weight  = tensors.mlp_norm_weight  + layer * channels,
        .mlp_norm_bias    = tensors.mlp_norm_bias    + layer * channels,
        .mlp_up_weight    = tensors.mlp_up_weight    + layer * LLM_MLP_EXPANSION * matrix_size,
        .mlp_up_bias      = tensors.mlp_up_bias      + layer * LLM_MLP_EXPANSION * channels,
        .mlp_down_weight  = tensors.mlp_down_weight  + layer * LLM_MLP_EXPANSION * matrix_size,
        .mlp_down_bias    = tensors.mlp_down_bias    + layer * channels
    };
}

static BlockActivationView slice_block_activations(ActivationTensors acts, int layer_idx,
                                                   size_t num_tokens, size_t channels,
                                                   size_t attn_matrix_floats) {
    size_t layer        = (size_t)layer_idx;
    size_t block_stride = num_tokens * channels;
    size_t qkv_stride   = LLM_QKV_FACTOR * block_stride;
    size_t mlp_stride   = LLM_MLP_EXPANSION * block_stride;
    return (BlockActivationView){
        .attn_norm          = acts.attn_norm          + layer * block_stride,
        .attn_norm_mean     = acts.attn_norm_mean     + layer * num_tokens,
        .attn_norm_inv_std  = acts.attn_norm_inv_std  + layer * num_tokens,
        .qkv                = acts.qkv                + layer * qkv_stride,
        .attn_output        = acts.attn_output        + layer * block_stride,
        .attn_scores        = acts.attn_scores, /* Shared per-layer scratch (unread in backward) */
        .attn_weights       = acts.attn_weights       + layer * attn_matrix_floats,
        .attn_proj          = acts.attn_proj          + layer * block_stride,
        .post_attn_residual = acts.post_attn_residual + layer * block_stride,
        .mlp_norm           = acts.mlp_norm           + layer * block_stride,
        .mlp_norm_mean      = acts.mlp_norm_mean      + layer * num_tokens,
        .mlp_norm_inv_std   = acts.mlp_norm_inv_std   + layer * num_tokens,
        .mlp_hidden         = acts.mlp_hidden         + layer * mlp_stride,
        .mlp_activated      = acts.mlp_activated      + layer * mlp_stride,
        .mlp_proj           = acts.mlp_proj           + layer * block_stride,
        .post_mlp_residual  = acts.post_mlp_residual  + layer * block_stride
    };
}

static void fill_normal_distribution(float *dest, size_t count,
                                     float std_dev, uint64_t *rng_state) {
    for (size_t idx = 0; idx < count; idx++) {
        dest[idx] = llm_rand_normal(rng_state) * std_dev;
    }
}

static void fill_constant(float *dest, size_t count, float value) {
    for (size_t idx = 0; idx < count; idx++) {
        dest[idx] = value;
    }
}

LlmStatus gpt2_alloc_empty(GPT2 *model, GPT2Config config) {
    if (!model) return LLM_STATUS_ERROR;
    if (!gpt2_config_is_valid(&config)) {
        fprintf(stderr,
                "[ERROR] Invalid GPT2Config (L=%d, NH=%d, C=%d, V=%d, Vp=%d, maxT=%d)\n",
                config.num_layers, config.num_heads, config.channels,
                config.vocab_size, config.padded_vocab_size, config.max_seq_len);
        return LLM_STATUS_ERROR;
    }

    size_t param_sizes[LLM_NUM_PARAMETER_TENSORS];
    size_t num_parameters = tensor_fill_param_sizes(param_sizes, config);
    if (num_parameters == 0) return LLM_STATUS_ERROR;

    gpt2_free(model);
    model->config         = config;
    model->num_parameters = num_parameters;
    memcpy(model->param_sizes, param_sizes, sizeof(param_sizes));
    model->params_memory  = tensor_alloc_params(&model->params, model->param_sizes);
    if (!model->params_memory) {
        memset(model, 0, sizeof(GPT2));
        return LLM_STATUS_ERROR;
    }
    model->mean_loss = LLM_LOSS_NONE;
    return LLM_STATUS_OK;
}

LlmStatus gpt2_init_random(GPT2 *model, GPT2Config config, uint64_t *rng_state) {
    if (!model || !rng_state) return LLM_STATUS_ERROR;
    if (gpt2_alloc_empty(model, config) != LLM_STATUS_OK) return LLM_STATUS_ERROR;

    size_t real_vocab_floats = (size_t)config.vocab_size * (size_t)config.channels;
    float  residual_proj_std =
        LLM_INIT_WEIGHT_STD / sqrtf(LLM_RESIDUAL_PATHS_PER_BLOCK * (float)config.num_layers);

    /* Randomize active vocabulary rows [0, vocab_size); padded rows stay zero. */
    fill_normal_distribution(model->params.token_embedding, real_vocab_floats,
                             LLM_INIT_WEIGHT_STD, rng_state);
    fill_normal_distribution(model->params.position_embedding,
                             model->param_sizes[LLM_PARAM_POSITION_EMBEDDING],
                             LLM_INIT_POSITION_STD, rng_state);
    fill_normal_distribution(model->params.qkv_weight,
                             model->param_sizes[LLM_PARAM_QKV_WEIGHT],
                             LLM_INIT_WEIGHT_STD, rng_state);
    fill_normal_distribution(model->params.mlp_up_weight,
                             model->param_sizes[LLM_PARAM_MLP_UP_WEIGHT],
                             LLM_INIT_WEIGHT_STD, rng_state);
    fill_normal_distribution(model->params.attn_proj_weight,
                             model->param_sizes[LLM_PARAM_ATTN_PROJ_WEIGHT],
                             residual_proj_std, rng_state);
    fill_normal_distribution(model->params.mlp_down_weight,
                             model->param_sizes[LLM_PARAM_MLP_DOWN_WEIGHT],
                             residual_proj_std, rng_state);

    fill_constant(model->params.attn_norm_weight,
                  model->param_sizes[LLM_PARAM_ATTN_NORM_WEIGHT], LLM_INIT_LAYERNORM_WEIGHT);
    fill_constant(model->params.mlp_norm_weight,
                  model->param_sizes[LLM_PARAM_MLP_NORM_WEIGHT], LLM_INIT_LAYERNORM_WEIGHT);
    fill_constant(model->params.final_norm_weight,
                  model->param_sizes[LLM_PARAM_FINAL_NORM_WEIGHT], LLM_INIT_LAYERNORM_WEIGHT);
    return LLM_STATUS_OK;
}

void gpt2_ensure_optimizer_state(GPT2 *model) {
    if (!model || model->num_parameters == 0) return;
    if (!model->first_moments) {
        model->first_moments = (float *)CALLOC_CHECK(model->num_parameters, sizeof(float));
    }
    if (!model->second_moments) {
        model->second_moments = (float *)CALLOC_CHECK(model->num_parameters, sizeof(float));
    }
}

static LlmStatus validate_forward_batch(const GPT2Config *config,
                                        const int *inputs, const int *targets,
                                        int batch_size, int seq_len) {
    if (batch_size <= 0 || batch_size > LLM_MAX_ALLOWED_BATCH ||
        seq_len <= 0 || seq_len > config->max_seq_len ||
        batch_size > INT_MAX / seq_len || batch_size > INT_MAX / config->num_heads) {
        fprintf(stderr, "[ERROR] Invalid forward shape B=%d, T=%d (maxT=%d)\n",
                batch_size, seq_len, config->max_seq_len);
        return LLM_STATUS_ERROR;
    }

    size_t num_tokens = (size_t)batch_size * (size_t)seq_len;
    int    vocab_size = config->vocab_size;
    for (size_t token_idx = 0; token_idx < num_tokens; token_idx++) {
        bool invalid_input  = (inputs[token_idx] < 0 || inputs[token_idx] >= vocab_size);
        bool invalid_target =
            (targets && (targets[token_idx] < 0 || targets[token_idx] >= vocab_size));
        if (invalid_input || invalid_target) {
            fprintf(stderr, "[ERROR] Token ID out of range [0, %d)\n", vocab_size);
            return LLM_STATUS_ERROR;
        }
    }
    return LLM_STATUS_OK;
}

static LlmStatus ensure_activations(GPT2 *model, int batch_size, int seq_len) {
    if (model->acts_memory && model->batch_size == batch_size && model->seq_len == seq_len) {
        return LLM_STATUS_OK;
    }

    size_t act_sizes[LLM_NUM_ACTIVATION_TENSORS];
    size_t num_activations =
        tensor_fill_act_sizes(act_sizes, model->config, batch_size, seq_len);
    if (num_activations == 0) return LLM_STATUS_ERROR;

    free(model->acts_memory);
    free(model->act_grads_memory);
    free(model->inputs);
    free(model->targets);

    model->act_grads_memory = NULL;
    model->num_act_grads    = 0;
    memset(&model->act_grads, 0, sizeof(GradActivationTensors));

    memcpy(model->act_sizes, act_sizes, sizeof(act_sizes));
    model->num_activations = num_activations;
    model->acts_memory     = tensor_alloc_acts(&model->acts, model->act_sizes);
    if (!model->acts_memory) {
        model->batch_size = 0;
        model->seq_len    = 0;
        model->inputs     = NULL;
        model->targets    = NULL;
        return LLM_STATUS_ERROR;
    }

    size_t num_tokens = (size_t)batch_size * (size_t)seq_len;
    model->batch_size = batch_size;
    model->seq_len    = seq_len;
    model->inputs     = (int *)CALLOC_CHECK(num_tokens, sizeof(int));
    model->targets    = (int *)CALLOC_CHECK(num_tokens, sizeof(int));
    return LLM_STATUS_OK;
}

static void forward_transformer_block(const BlockParamView *params,
                                      const BlockActivationView *acts,
                                      const float *residual_input,
                                      int batch_size, int seq_len,
                                      int channels, int num_heads) {
    size_t token_channel_floats = (size_t)batch_size * (size_t)seq_len * (size_t)channels;
    int    qkv_channels         = LLM_QKV_FACTOR * channels;
    int    mlp_channels         = LLM_MLP_EXPANSION * channels;

    layernorm_forward(acts->attn_norm, acts->attn_norm_mean, acts->attn_norm_inv_std,
                      residual_input, params->attn_norm_weight, params->attn_norm_bias,
                      batch_size, seq_len, channels);
    matmul_forward(acts->qkv, acts->attn_norm, params->qkv_weight, params->qkv_bias,
                   batch_size, seq_len, channels, qkv_channels);
    attention_forward(acts->attn_output, acts->attn_scores, acts->attn_weights, acts->qkv,
                      batch_size, seq_len, channels, num_heads);
    matmul_forward(acts->attn_proj, acts->attn_output,
                   params->attn_proj_weight, params->attn_proj_bias,
                   batch_size, seq_len, channels, channels);
    residual_forward(acts->post_attn_residual, residual_input, acts->attn_proj,
                     token_channel_floats);

    layernorm_forward(acts->mlp_norm, acts->mlp_norm_mean, acts->mlp_norm_inv_std,
                      acts->post_attn_residual, params->mlp_norm_weight, params->mlp_norm_bias,
                      batch_size, seq_len, channels);
    matmul_forward(acts->mlp_hidden, acts->mlp_norm, params->mlp_up_weight, params->mlp_up_bias,
                   batch_size, seq_len, channels, mlp_channels);
    gelu_forward(acts->mlp_activated, acts->mlp_hidden,
                 LLM_MLP_EXPANSION * token_channel_floats);
    matmul_forward(acts->mlp_proj, acts->mlp_activated,
                   params->mlp_down_weight, params->mlp_down_bias,
                   batch_size, seq_len, mlp_channels, channels);
    residual_forward(acts->post_mlp_residual, acts->post_attn_residual, acts->mlp_proj,
                     token_channel_floats);
}

static void forward_output_head(GPT2 *model, const float *final_residual,
                                const int *targets, int batch_size, int seq_len) {
    GPT2Config config     = model->config;
    size_t     num_tokens = (size_t)batch_size * (size_t)seq_len;

    layernorm_forward(model->acts.final_norm,
                      model->acts.final_norm_mean, model->acts.final_norm_inv_std,
                      final_residual,
                      model->params.final_norm_weight, model->params.final_norm_bias,
                      batch_size, seq_len, config.channels);
    matmul_forward(model->acts.logits, model->acts.final_norm,
                   model->params.token_embedding, NULL,
                   batch_size, seq_len, config.channels, config.padded_vocab_size);

    if (!targets) {
        model->mean_loss = LLM_LOSS_NONE;
        return;
    }

    cross_entropy_logits_forward(model->acts.losses, model->acts.logits, targets,
                                 batch_size, seq_len,
                                 config.vocab_size, config.padded_vocab_size);
    float loss_sum = 0.0f;
    for (size_t token_idx = 0; token_idx < num_tokens; token_idx++) {
        loss_sum += model->acts.losses[token_idx];
    }
    model->mean_loss = loss_sum / (float)num_tokens;
}

LlmStatus gpt2_forward(GPT2 *model, const int *inputs, const int *targets,
                       int batch_size, int seq_len) {
    if (!model || !model->params_memory || !inputs) return LLM_STATUS_ERROR;

    GPT2Config config = model->config;
    if (validate_forward_batch(&config, inputs, targets, batch_size, seq_len) != LLM_STATUS_OK) {
        return LLM_STATUS_ERROR;
    }
    if (ensure_activations(model, batch_size, seq_len) != LLM_STATUS_OK) {
        return LLM_STATUS_ERROR;
    }

    size_t num_tokens           = (size_t)batch_size * (size_t)seq_len;
    size_t token_channel_floats = num_tokens * (size_t)config.channels;
    size_t attn_matrix_floats   =
        (size_t)batch_size * (size_t)config.num_heads * (size_t)seq_len * (size_t)seq_len;

    memcpy(model->inputs, inputs, num_tokens * sizeof(int));
    if (targets) memcpy(model->targets, targets, num_tokens * sizeof(int));

    embedding_forward(model->acts.encoded, inputs,
                      model->params.token_embedding, model->params.position_embedding,
                      batch_size, seq_len, config.channels);

    for (int layer_idx = 0; layer_idx < config.num_layers; layer_idx++) {
        const float *residual_input =
            (layer_idx == 0)
                ? model->acts.encoded
                : model->acts.post_mlp_residual + (size_t)(layer_idx - 1) * token_channel_floats;
        BlockParamView block_params =
            slice_block_params(model->params, layer_idx, (size_t)config.channels);
        BlockActivationView block_acts =
            slice_block_activations(model->acts, layer_idx, num_tokens,
                                    (size_t)config.channels, attn_matrix_floats);
        forward_transformer_block(&block_params, &block_acts, residual_input,
                                  batch_size, seq_len, config.channels, config.num_heads);
    }

    const float *final_residual =
        model->acts.post_mlp_residual + (size_t)(config.num_layers - 1) * token_channel_floats;
    forward_output_head(model, final_residual, targets, batch_size, seq_len);
    return LLM_STATUS_OK;
}

static void forward_step_transformer_block(const BlockParamView *params, KVCache *cache,
                                           float *layer_key_cache, float *layer_value_cache,
                                           int max_seq_len, int cache_pos,
                                           int channels, int num_heads) {
    int qkv_channels = LLM_QKV_FACTOR * channels;
    int mlp_channels = LLM_MLP_EXPANSION * channels;

    layernorm_forward(cache->norm_buffer, NULL, NULL, cache->residual_stream,
                      params->attn_norm_weight, params->attn_norm_bias,
                      LLM_INFER_BATCH_ONE, LLM_INFER_SEQ_ONE, channels);
    matmul_forward(cache->qkv_buffer, cache->norm_buffer,
                   params->qkv_weight, params->qkv_bias,
                   LLM_INFER_BATCH_ONE, LLM_INFER_SEQ_ONE, channels, qkv_channels);
    attention_kv_step(cache->attn_output, layer_key_cache, layer_value_cache,
                      cache->attn_scores, cache->qkv_buffer,
                      max_seq_len, cache_pos, channels, num_heads);
    matmul_forward(cache->proj_output, cache->attn_output,
                   params->attn_proj_weight, params->attn_proj_bias,
                   LLM_INFER_BATCH_ONE, LLM_INFER_SEQ_ONE, channels, channels);
    residual_forward(cache->residual_stream, cache->residual_stream, cache->proj_output,
                     (size_t)channels);

    layernorm_forward(cache->norm_buffer, NULL, NULL, cache->residual_stream,
                      params->mlp_norm_weight, params->mlp_norm_bias,
                      LLM_INFER_BATCH_ONE, LLM_INFER_SEQ_ONE, channels);
    matmul_forward(cache->mlp_hidden, cache->norm_buffer,
                   params->mlp_up_weight, params->mlp_up_bias,
                   LLM_INFER_BATCH_ONE, LLM_INFER_SEQ_ONE, channels, mlp_channels);
    gelu_forward(cache->mlp_activated, cache->mlp_hidden, (size_t)mlp_channels);
    matmul_forward(cache->proj_output, cache->mlp_activated,
                   params->mlp_down_weight, params->mlp_down_bias,
                   LLM_INFER_BATCH_ONE, LLM_INFER_SEQ_ONE, mlp_channels, channels);
    residual_forward(cache->residual_stream, cache->residual_stream, cache->proj_output,
                     (size_t)channels);
}

const float *gpt2_forward_step(const GPT2 *model, KVCache *cache,
                               int token_id, int cache_pos) {
    if (!model || !model->params_memory || !cache || !cache->memory) return NULL;

    GPT2Config config = model->config;
    if (token_id < 0 || token_id >= config.vocab_size) return NULL;
    if (cache_pos < 0 || cache_pos >= config.max_seq_len) return NULL;
    if (cache->config.num_layers != config.num_layers ||
        cache->config.num_heads != config.num_heads ||
        cache->config.channels != config.channels ||
        cache->config.max_seq_len != config.max_seq_len ||
        cache->config.padded_vocab_size != config.padded_vocab_size) {
        return NULL;
    }

    const float *token_row =
        model->params.token_embedding + (size_t)token_id * (size_t)config.channels;
    const float *position_row =
        model->params.position_embedding + (size_t)cache_pos * (size_t)config.channels;
    for (int channel_idx = 0; channel_idx < config.channels; channel_idx++) {
        cache->residual_stream[channel_idx] = token_row[channel_idx] + position_row[channel_idx];
    }

    size_t layer_cache_stride = (size_t)config.max_seq_len * (size_t)config.channels;
    for (int layer_idx = 0; layer_idx < config.num_layers; layer_idx++) {
        BlockParamView block_params =
            slice_block_params(model->params, layer_idx, (size_t)config.channels);
        float *layer_key_cache   = cache->key_cache + (size_t)layer_idx * layer_cache_stride;
        float *layer_value_cache = cache->value_cache + (size_t)layer_idx * layer_cache_stride;
        forward_step_transformer_block(&block_params, cache, layer_key_cache, layer_value_cache,
                                       config.max_seq_len, cache_pos,
                                       config.channels, config.num_heads);
    }

    layernorm_forward(cache->norm_buffer, NULL, NULL, cache->residual_stream,
                      model->params.final_norm_weight, model->params.final_norm_bias,
                      LLM_INFER_BATCH_ONE, LLM_INFER_SEQ_ONE, config.channels);
    matmul_forward(cache->logits, cache->norm_buffer, model->params.token_embedding, NULL,
                   LLM_INFER_BATCH_ONE, LLM_INFER_SEQ_ONE,
                   config.channels, config.padded_vocab_size);

    cache->seq_len = cache_pos + 1;
    return cache->logits;
}

void gpt2_zero_grad(GPT2 *model) {
    if (!model || !model->grads_memory) return;
    memset(model->grads_memory, 0, model->num_parameters * sizeof(float));
}

static void backward_transformer_block(const BlockParamView *params,
                                       const BlockParamView *grads,
                                       const BlockActivationView *acts,
                                       const GradActivationTensors *act_grads,
                                       const float *residual_input,
                                       int batch_size, int seq_len,
                                       int channels, int num_heads) {
    size_t token_channel_floats = (size_t)batch_size * (size_t)seq_len * (size_t)channels;
    int    qkv_channels         = LLM_QKV_FACTOR * channels;
    int    mlp_channels         = LLM_MLP_EXPANSION * channels;

    /* MLP sub-block backward */
    residual_backward(act_grads->grad_post_attn_residual, act_grads->grad_mlp_proj,
                      act_grads->grad_post_mlp_residual, token_channel_floats);
    matmul_backward(act_grads->grad_mlp_activated,
                    grads->mlp_down_weight, grads->mlp_down_bias,
                    act_grads->grad_mlp_proj, acts->mlp_activated, params->mlp_down_weight,
                    batch_size, seq_len, mlp_channels, channels);
    gelu_backward(act_grads->grad_mlp_hidden, acts->mlp_hidden, act_grads->grad_mlp_activated,
                  LLM_MLP_EXPANSION * token_channel_floats);
    matmul_backward(act_grads->grad_mlp_norm,
                    grads->mlp_up_weight, grads->mlp_up_bias,
                    act_grads->grad_mlp_hidden, acts->mlp_norm, params->mlp_up_weight,
                    batch_size, seq_len, channels, mlp_channels);
    layernorm_backward(act_grads->grad_post_attn_residual,
                       grads->mlp_norm_weight, grads->mlp_norm_bias,
                       act_grads->grad_mlp_norm, acts->post_attn_residual,
                       params->mlp_norm_weight, acts->mlp_norm_mean, acts->mlp_norm_inv_std,
                       batch_size, seq_len, channels);

    /* Causal self-attention sub-block backward */
    residual_backward(act_grads->grad_residual_input, act_grads->grad_attn_proj,
                      act_grads->grad_post_attn_residual, token_channel_floats);
    matmul_backward(act_grads->grad_attn_output,
                    grads->attn_proj_weight, grads->attn_proj_bias,
                    act_grads->grad_attn_proj, acts->attn_output, params->attn_proj_weight,
                    batch_size, seq_len, channels, channels);
    attention_backward(act_grads->grad_qkv,
                       act_grads->grad_attn_scores, act_grads->grad_attn_weights,
                       act_grads->grad_attn_output, acts->qkv, acts->attn_weights,
                       batch_size, seq_len, channels, num_heads);
    matmul_backward(act_grads->grad_attn_norm,
                    grads->qkv_weight, grads->qkv_bias,
                    act_grads->grad_qkv, acts->attn_norm, params->qkv_weight,
                    batch_size, seq_len, channels, qkv_channels);
    layernorm_backward(act_grads->grad_residual_input,
                       grads->attn_norm_weight, grads->attn_norm_bias,
                       act_grads->grad_attn_norm, residual_input,
                       params->attn_norm_weight, acts->attn_norm_mean, acts->attn_norm_inv_std,
                       batch_size, seq_len, channels);
}

static void backward_output_head(GPT2 *model, const GradActivationTensors *act_grads,
                                 const float *final_residual, size_t token_channel_floats) {
    GPT2Config config     = model->config;
    int        batch_size = model->batch_size;
    int        seq_len    = model->seq_len;
    size_t     num_tokens = (size_t)batch_size * (size_t)seq_len;

    memset(act_grads->grad_final_norm, 0, token_channel_floats * sizeof(float));
    memset(act_grads->grad_post_mlp_residual, 0, token_channel_floats * sizeof(float));

    fill_constant(act_grads->grad_losses, num_tokens, 1.0f / (float)num_tokens);
    cross_entropy_logits_backward(act_grads->grad_logits, act_grads->grad_losses,
                                  model->acts.logits, model->targets,
                                  batch_size, seq_len,
                                  config.vocab_size, config.padded_vocab_size);
    matmul_backward(act_grads->grad_final_norm, model->grads.token_embedding, NULL,
                    act_grads->grad_logits, model->acts.final_norm,
                    model->params.token_embedding,
                    batch_size, seq_len, config.channels, config.padded_vocab_size);
    layernorm_backward(act_grads->grad_post_mlp_residual,
                       model->grads.final_norm_weight, model->grads.final_norm_bias,
                       act_grads->grad_final_norm, final_residual,
                       model->params.final_norm_weight,
                       model->acts.final_norm_mean, model->acts.final_norm_inv_std,
                       batch_size, seq_len, config.channels);
}

static LlmStatus ensure_backward_buffers(GPT2 *model) {
    if (!model->grads_memory) {
        model->grads_memory = tensor_alloc_params(&model->grads, model->param_sizes);
        if (!model->grads_memory) return LLM_STATUS_ERROR;
    }
    if (!model->act_grads_memory) {
        model->act_grads_memory = tensor_alloc_grad_acts(
            &model->act_grads, model->config, model->batch_size, model->seq_len,
            &model->num_act_grads);
        if (!model->act_grads_memory) return LLM_STATUS_ERROR;
    }
    return LLM_STATUS_OK;
}

LlmStatus gpt2_backward(GPT2 *model) {
    if (!model || !model->params_memory || !model->acts_memory) return LLM_STATUS_ERROR;
    if (!llm_loss_is_valid(model->mean_loss)) return LLM_STATUS_ERROR;
    if (ensure_backward_buffers(model) != LLM_STATUS_OK) return LLM_STATUS_ERROR;

    GPT2Config            config    = model->config;
    int                   batch_size = model->batch_size;
    int                   seq_len   = model->seq_len;
    GradActivationTensors act_grads = model->act_grads;

    size_t num_tokens           = (size_t)batch_size * (size_t)seq_len;
    size_t token_channel_floats = num_tokens * (size_t)config.channels;
    size_t attn_matrix_floats   =
        (size_t)batch_size * (size_t)config.num_heads * (size_t)seq_len * (size_t)seq_len;
    size_t block_scratch_bytes  =
        tensor_block_grad_scratch_floats(config, batch_size, seq_len) * sizeof(float);

    const float *final_residual =
        model->acts.post_mlp_residual + (size_t)(config.num_layers - 1) * token_channel_floats;
    backward_output_head(model, &act_grads, final_residual, token_channel_floats);

    for (int layer_idx = config.num_layers - 1; layer_idx >= 0; layer_idx--) {
        const float *residual_input =
            (layer_idx == 0)
                ? model->acts.encoded
                : model->acts.post_mlp_residual + (size_t)(layer_idx - 1) * token_channel_floats;
        memset(act_grads.grad_residual_input, 0, block_scratch_bytes);

        BlockParamView block_params =
            slice_block_params(model->params, layer_idx, (size_t)config.channels);
        BlockParamView block_grads =
            slice_block_params(model->grads, layer_idx, (size_t)config.channels);
        BlockActivationView block_acts =
            slice_block_activations(model->acts, layer_idx, num_tokens,
                                    (size_t)config.channels, attn_matrix_floats);
        backward_transformer_block(&block_params, &block_grads, &block_acts, &act_grads,
                                   residual_input, batch_size, seq_len,
                                   config.channels, config.num_heads);

        if (layer_idx > 0) {
            memcpy(act_grads.grad_post_mlp_residual, act_grads.grad_residual_input,
                   token_channel_floats * sizeof(float));
        }
    }

    embedding_backward(model->grads.token_embedding, model->grads.position_embedding,
                       act_grads.grad_residual_input, model->inputs,
                       batch_size, seq_len, config.channels);
    return LLM_STATUS_OK;
}

void gpt2_print_summary(const GPT2 *model) {
    if (!model) return;
    const GPT2Config *config = &model->config;
    int head_dim = (config->num_heads > 0) ? (config->channels / config->num_heads) : 0;
    double param_megabytes =
        (double)(model->num_parameters * sizeof(float)) / LLM_BYTES_PER_MB;
    printf("Model Architecture (GPT-2): L=%d, NH=%d (d=%d), C=%d, V=%d (pad=%d), maxT=%d\n"
           "  parameters: %zu (%.2f MB FP32) | backend: %s\n",
           config->num_layers, config->num_heads, head_dim, config->channels,
           config->vocab_size, config->padded_vocab_size, config->max_seq_len,
           model->num_parameters, param_megabytes, matmul_backend_name());
}

void gpt2_free(GPT2 *model) {
    if (!model) return;
    free(model->params_memory);
    free(model->grads_memory);
    free(model->first_moments);
    free(model->second_moments);
    free(model->acts_memory);
    free(model->act_grads_memory);
    free(model->inputs);
    free(model->targets);
    memset(model, 0, sizeof(GPT2));
}
