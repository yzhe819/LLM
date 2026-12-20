#include "tensor.h"
#include "utils.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(LLM_NUM_BLOCK_GRAD_TENSORS <= LLM_NUM_GRAD_ACT_TENSORS,
               "Block gradient scratch count cannot exceed total gradient slices");

static size_t checked_multiply(size_t left, size_t right) {
    if (left != 0 && right > SIZE_MAX / left) {
        fprintf(stderr, "[ERROR] Tensor size multiplication overflow.\n");
        exit(EXIT_FAILURE);
    }
    return left * right;
}

static size_t checked_dimension(int dimension) {
    if (dimension < 0) {
        fprintf(stderr, "[ERROR] Negative tensor dimension (%d).\n", dimension);
        exit(EXIT_FAILURE);
    }
    return (size_t)dimension;
}

static size_t sum_slice_sizes(const size_t *slice_sizes, int num_slices) {
    size_t total_floats = 0;
    for (int index = 0; index < num_slices; index++) {
        if (slice_sizes[index] > SIZE_MAX - total_floats) {
            fprintf(stderr, "[ERROR] Tensor arena size overflow.\n");
            exit(EXIT_FAILURE);
        }
        total_floats += slice_sizes[index];
    }
    return total_floats;
}

float *tensor_alloc_arena(const TensorSlot *slots, const size_t *slice_sizes,
                          int num_slices, size_t *out_total_floats) {
    size_t total_floats = sum_slice_sizes(slice_sizes, num_slices);
    (void)checked_multiply(total_floats, sizeof(float));
    if (out_total_floats) *out_total_floats = total_floats;

    float *arena_memory = (float *)CALLOC_CHECK(total_floats, sizeof(float));
    float *cursor       = arena_memory;
    for (int index = 0; index < num_slices; index++) {
        *(slots[index]) = cursor;
        cursor += slice_sizes[index];
    }
    return arena_memory;
}

size_t tensor_fill_param_sizes(size_t param_sizes[LLM_NUM_PARAMETER_TENSORS],
                               GPT2Config config) {
    size_t padded_vocab_size = checked_dimension(config.padded_vocab_size);
    size_t channels          = checked_dimension(config.channels);
    size_t max_seq_len       = checked_dimension(config.max_seq_len);
    size_t num_layers        = checked_dimension(config.num_layers);

    size_t layer_channels    = checked_multiply(num_layers, channels);
    size_t layer_matrix      = checked_multiply(layer_channels, channels);
    size_t qkv_channels      = checked_multiply(layer_channels, LLM_QKV_FACTOR);
    size_t qkv_matrix        = checked_multiply(layer_matrix, LLM_QKV_FACTOR);
    size_t mlp_channels      = checked_multiply(layer_channels, LLM_MLP_EXPANSION);
    size_t mlp_matrix        = checked_multiply(layer_matrix, LLM_MLP_EXPANSION);

    const size_t sizes[LLM_NUM_PARAMETER_TENSORS] = {
        [LLM_PARAM_TOKEN_EMBEDDING]    = checked_multiply(padded_vocab_size, channels),
        [LLM_PARAM_POSITION_EMBEDDING] = checked_multiply(max_seq_len, channels),
        [LLM_PARAM_ATTN_NORM_WEIGHT]   = layer_channels,
        [LLM_PARAM_ATTN_NORM_BIAS]     = layer_channels,
        [LLM_PARAM_QKV_WEIGHT]         = qkv_matrix,
        [LLM_PARAM_QKV_BIAS]           = qkv_channels,
        [LLM_PARAM_ATTN_PROJ_WEIGHT]   = layer_matrix,
        [LLM_PARAM_ATTN_PROJ_BIAS]     = layer_channels,
        [LLM_PARAM_MLP_NORM_WEIGHT]    = layer_channels,
        [LLM_PARAM_MLP_NORM_BIAS]      = layer_channels,
        [LLM_PARAM_MLP_UP_WEIGHT]      = mlp_matrix,
        [LLM_PARAM_MLP_UP_BIAS]        = mlp_channels,
        [LLM_PARAM_MLP_DOWN_WEIGHT]    = mlp_matrix,
        [LLM_PARAM_MLP_DOWN_BIAS]      = layer_channels,
        [LLM_PARAM_FINAL_NORM_WEIGHT]  = channels,
        [LLM_PARAM_FINAL_NORM_BIAS]    = channels
    };
    memcpy(param_sizes, sizes, sizeof(sizes));
    return sum_slice_sizes(param_sizes, LLM_NUM_PARAMETER_TENSORS);
}

float *tensor_alloc_params(ParameterTensors *params,
                           const size_t param_sizes[LLM_NUM_PARAMETER_TENSORS]) {
    const TensorSlot slots[LLM_NUM_PARAMETER_TENSORS] = {
        [LLM_PARAM_TOKEN_EMBEDDING]    = &params->token_embedding,
        [LLM_PARAM_POSITION_EMBEDDING] = &params->position_embedding,
        [LLM_PARAM_ATTN_NORM_WEIGHT]   = &params->attn_norm_weight,
        [LLM_PARAM_ATTN_NORM_BIAS]     = &params->attn_norm_bias,
        [LLM_PARAM_QKV_WEIGHT]         = &params->qkv_weight,
        [LLM_PARAM_QKV_BIAS]           = &params->qkv_bias,
        [LLM_PARAM_ATTN_PROJ_WEIGHT]   = &params->attn_proj_weight,
        [LLM_PARAM_ATTN_PROJ_BIAS]     = &params->attn_proj_bias,
        [LLM_PARAM_MLP_NORM_WEIGHT]    = &params->mlp_norm_weight,
        [LLM_PARAM_MLP_NORM_BIAS]      = &params->mlp_norm_bias,
        [LLM_PARAM_MLP_UP_WEIGHT]      = &params->mlp_up_weight,
        [LLM_PARAM_MLP_UP_BIAS]        = &params->mlp_up_bias,
        [LLM_PARAM_MLP_DOWN_WEIGHT]    = &params->mlp_down_weight,
        [LLM_PARAM_MLP_DOWN_BIAS]      = &params->mlp_down_bias,
        [LLM_PARAM_FINAL_NORM_WEIGHT]  = &params->final_norm_weight,
        [LLM_PARAM_FINAL_NORM_BIAS]    = &params->final_norm_bias
    };
    return tensor_alloc_arena(slots, param_sizes, LLM_NUM_PARAMETER_TENSORS, NULL);
}

size_t tensor_fill_act_sizes(size_t act_sizes[LLM_NUM_ACTIVATION_TENSORS],
                             GPT2Config config, int batch_size, int seq_len) {
    size_t batch_dim         = checked_dimension(batch_size);
    size_t seq_dim           = checked_dimension(seq_len);
    size_t channels          = checked_dimension(config.channels);
    size_t num_layers        = checked_dimension(config.num_layers);
    size_t num_heads         = checked_dimension(config.num_heads);
    size_t padded_vocab_size = checked_dimension(config.padded_vocab_size);

    size_t tokens_per_batch  = checked_multiply(batch_dim, seq_dim);
    size_t hidden_per_layer  = checked_multiply(tokens_per_batch, channels);
    size_t all_layer_tokens  = checked_multiply(num_layers, tokens_per_batch);
    size_t all_layer_hidden  = checked_multiply(num_layers, hidden_per_layer);
    size_t scores_per_layer  = checked_multiply(checked_multiply(tokens_per_batch, num_heads),
                                                seq_dim);
    size_t all_layer_scores  = checked_multiply(num_layers, scores_per_layer);
    size_t all_layer_mlp     = checked_multiply(all_layer_hidden, LLM_MLP_EXPANSION);

    const size_t sizes[LLM_NUM_ACTIVATION_TENSORS] = {
        hidden_per_layer,                                   /* encoded            */
        all_layer_hidden, all_layer_tokens, all_layer_tokens, /* attn_norm + stats */
        checked_multiply(all_layer_hidden, LLM_QKV_FACTOR), /* qkv                */
        all_layer_hidden,                                   /* attn_output        */
        scores_per_layer, all_layer_scores,                 /* attn_scores/weights*/
        all_layer_hidden, all_layer_hidden,                 /* attn_proj/residual */
        all_layer_hidden, all_layer_tokens, all_layer_tokens, /* mlp_norm + stats */
        all_layer_mlp, all_layer_mlp,                       /* mlp_hidden/act     */
        all_layer_hidden, all_layer_hidden,                 /* mlp_proj/residual  */
        hidden_per_layer, tokens_per_batch, tokens_per_batch, /* final_norm + stats */
        checked_multiply(tokens_per_batch, padded_vocab_size), /* logits          */
        tokens_per_batch                                    /* losses             */
    };
    memcpy(act_sizes, sizes, sizeof(sizes));
    return sum_slice_sizes(act_sizes, LLM_NUM_ACTIVATION_TENSORS);
}

float *tensor_alloc_acts(ActivationTensors *acts,
                         const size_t act_sizes[LLM_NUM_ACTIVATION_TENSORS]) {
    const TensorSlot slots[LLM_NUM_ACTIVATION_TENSORS] = {
        &acts->encoded, &acts->attn_norm, &acts->attn_norm_mean, &acts->attn_norm_inv_std,
        &acts->qkv, &acts->attn_output, &acts->attn_scores, &acts->attn_weights,
        &acts->attn_proj, &acts->post_attn_residual, &acts->mlp_norm, &acts->mlp_norm_mean,
        &acts->mlp_norm_inv_std, &acts->mlp_hidden, &acts->mlp_activated, &acts->mlp_proj,
        &acts->post_mlp_residual, &acts->final_norm, &acts->final_norm_mean,
        &acts->final_norm_inv_std, &acts->logits, &acts->losses
    };
    return tensor_alloc_arena(slots, act_sizes, LLM_NUM_ACTIVATION_TENSORS, NULL);
}

static void fill_grad_act_sizes(size_t grad_sizes[LLM_NUM_GRAD_ACT_TENSORS],
                                GPT2Config config, int batch_size, int seq_len) {
    size_t batch_dim         = checked_dimension(batch_size);
    size_t seq_dim           = checked_dimension(seq_len);
    size_t channels          = checked_dimension(config.channels);
    size_t num_heads         = checked_dimension(config.num_heads);
    size_t padded_vocab_size = checked_dimension(config.padded_vocab_size);

    size_t tokens_per_batch  = checked_multiply(batch_dim, seq_dim);
    size_t hidden_per_layer  = checked_multiply(tokens_per_batch, channels);
    size_t qkv_per_layer     = checked_multiply(hidden_per_layer, LLM_QKV_FACTOR);
    size_t mlp_per_layer     = checked_multiply(hidden_per_layer, LLM_MLP_EXPANSION);
    size_t scores_per_layer  = checked_multiply(checked_multiply(tokens_per_batch, num_heads),
                                                seq_dim);
    size_t logits_elements   = checked_multiply(tokens_per_batch, padded_vocab_size);

    const size_t sizes[LLM_NUM_GRAD_ACT_TENSORS] = {
        /* LLM_NUM_BLOCK_GRAD_TENSORS contiguous per-block scratch slices */
        hidden_per_layer, hidden_per_layer, hidden_per_layer, qkv_per_layer,
        hidden_per_layer, hidden_per_layer, hidden_per_layer, mlp_per_layer,
        mlp_per_layer, hidden_per_layer,
        /* Cross-block and output-head scratch slices */
        hidden_per_layer, scores_per_layer, scores_per_layer,
        hidden_per_layer, logits_elements, tokens_per_batch
    };
    memcpy(grad_sizes, sizes, sizeof(sizes));
}

size_t tensor_block_grad_scratch_floats(GPT2Config config, int batch_size, int seq_len) {
    size_t grad_sizes[LLM_NUM_GRAD_ACT_TENSORS];
    fill_grad_act_sizes(grad_sizes, config, batch_size, seq_len);
    return sum_slice_sizes(grad_sizes, LLM_NUM_BLOCK_GRAD_TENSORS);
}

float *tensor_alloc_grad_acts(GradActivationTensors *act_grads, GPT2Config config,
                              int batch_size, int seq_len, size_t *out_total_floats) {
    size_t grad_sizes[LLM_NUM_GRAD_ACT_TENSORS];
    fill_grad_act_sizes(grad_sizes, config, batch_size, seq_len);

    const TensorSlot slots[LLM_NUM_GRAD_ACT_TENSORS] = {
        &act_grads->grad_residual_input, &act_grads->grad_post_attn_residual,
        &act_grads->grad_attn_norm, &act_grads->grad_qkv,
        &act_grads->grad_attn_output, &act_grads->grad_attn_proj,
        &act_grads->grad_mlp_norm, &act_grads->grad_mlp_hidden,
        &act_grads->grad_mlp_activated, &act_grads->grad_mlp_proj,
        &act_grads->grad_post_mlp_residual, &act_grads->grad_attn_scores,
        &act_grads->grad_attn_weights, &act_grads->grad_final_norm,
        &act_grads->grad_logits, &act_grads->grad_losses
    };
    return tensor_alloc_arena(slots, grad_sizes, LLM_NUM_GRAD_ACT_TENSORS, out_total_floats);
}
