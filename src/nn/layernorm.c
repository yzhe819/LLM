#include "layers.h"
#include "constants.h"
#include "parallel.h"
#include "utils.h"

#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

/*
 * Layer 2: Pre-Normalization LayerNorm
 *
 * Forward : norm = (input - mean) * inv_std,  inv_std = 1 / sqrt(variance + epsilon),
 *           output = norm * weight + bias
 * Backward: grad_norm = grad_output * weight,
 *           grad_input += inv_std * (grad_norm - mean(grad_norm) - norm * mean(grad_norm * norm))
 * Shapes  : input, output (batch_size, seq_len, channels);
 *           mean, inv_std (batch_size, seq_len) [nullable in inference]; weight, bias (channels)
 */

typedef struct {
    float       *output;
    float       *mean;
    float       *inv_std;
    const float *input;
    const float *weight;
    const float *bias;
    int          channels;
} LayerNormForwardCtx;

static void layernorm_forward_worker(size_t start_token, size_t end_token,
                                     int worker_id, void *raw_context) {
    (void)worker_id;
    const LayerNormForwardCtx *ctx = (const LayerNormForwardCtx *)raw_context;
    int   channels     = ctx->channels;
    float inv_channels = 1.0f / (float)channels;

    for (size_t token_idx = start_token; token_idx < end_token; token_idx++) {
        const float *input_row  = ctx->input + token_idx * (size_t)channels;
        float       *output_row = ctx->output + token_idx * (size_t)channels;

        float mean_val = 0.0f;
        for (int channel_idx = 0; channel_idx < channels; channel_idx++) {
            mean_val += input_row[channel_idx];
        }
        mean_val *= inv_channels;

        float variance = 0.0f;
        for (int channel_idx = 0; channel_idx < channels; channel_idx++) {
            float centered = input_row[channel_idx] - mean_val;
            variance += centered * centered;
        }
        variance *= inv_channels;

        float inv_std_val = 1.0f / sqrtf(variance + LLM_LAYERNORM_EPSILON);
        for (int channel_idx = 0; channel_idx < channels; channel_idx++) {
            float normalized = (input_row[channel_idx] - mean_val) * inv_std_val;
            output_row[channel_idx] =
                normalized * ctx->weight[channel_idx] + ctx->bias[channel_idx];
        }

        if (ctx->mean) ctx->mean[token_idx] = mean_val;
        if (ctx->inv_std) ctx->inv_std[token_idx] = inv_std_val;
    }
}

void layernorm_forward(float *output, float *mean, float *inv_std,
                       const float *input, const float *weight, const float *bias,
                       int batch_size, int seq_len, int channels) {
    if (batch_size <= 0 || seq_len <= 0 || channels <= 0) return;

    size_t num_tokens = (size_t)batch_size * (size_t)seq_len;
    LayerNormForwardCtx ctx = {
        .output   = output,
        .mean     = mean,
        .inv_std  = inv_std,
        .input    = input,
        .weight   = weight,
        .bias     = bias,
        .channels = channels
    };
    llm_parallel_for(num_tokens, LLM_PARALLEL_MIN_TOKENS, layernorm_forward_worker, &ctx);
}

typedef struct {
    float       *grad_input;
    float       *grad_weight;
    float       *grad_bias;
    float       *worker_partials; /* Per-worker [grad_w(C), grad_b(C)] when parallel, else NULL */
    const float *grad_output;
    const float *input;
    const float *weight;
    const float *mean;
    const float *inv_std;
    int          channels;
} LayerNormBackwardCtx;

static void layernorm_backward_worker(size_t start_token, size_t end_token,
                                      int worker_id, void *raw_context) {
    const LayerNormBackwardCtx *ctx = (const LayerNormBackwardCtx *)raw_context;
    int    channels      = ctx->channels;
    float  inv_channels  = 1.0f / (float)channels;
    size_t worker_stride = (size_t)LLM_LAYERNORM_GRAD_VECS_PER_WORKER * (size_t)channels;

    float *weight_grad_dst = ctx->worker_partials
                                 ? (ctx->worker_partials + (size_t)worker_id * worker_stride)
                                 : ctx->grad_weight;
    float *bias_grad_dst   = ctx->worker_partials
                                 ? (weight_grad_dst + (size_t)channels)
                                 : ctx->grad_bias;

    for (size_t token_idx = start_token; token_idx < end_token; token_idx++) {
        const float *grad_out_row = ctx->grad_output + token_idx * (size_t)channels;
        const float *input_row    = ctx->input + token_idx * (size_t)channels;
        float       *grad_in_row  = ctx->grad_input + token_idx * (size_t)channels;
        float        mean_val     = ctx->mean[token_idx];
        float        inv_std_val  = ctx->inv_std[token_idx];

        /* Pass 1: channel-wise reductions for mean(grad_norm) and mean(grad_norm * norm) */
        float grad_norm_mean     = 0.0f;
        float grad_norm_dot_mean = 0.0f;
        for (int channel_idx = 0; channel_idx < channels; channel_idx++) {
            float normalized = (input_row[channel_idx] - mean_val) * inv_std_val;
            float grad_norm  = ctx->weight[channel_idx] * grad_out_row[channel_idx];
            grad_norm_mean     += grad_norm;
            grad_norm_dot_mean += grad_norm * normalized;
        }
        grad_norm_mean     *= inv_channels;
        grad_norm_dot_mean *= inv_channels;

        /* Pass 2: accumulate into per-worker parameter partials and disjoint grad_in_row */
        for (int channel_idx = 0; channel_idx < channels; channel_idx++) {
            float grad_out_val = grad_out_row[channel_idx];
            float normalized   = (input_row[channel_idx] - mean_val) * inv_std_val;
            float grad_norm    = ctx->weight[channel_idx] * grad_out_val;
            bias_grad_dst[channel_idx]   += grad_out_val;
            weight_grad_dst[channel_idx] += normalized * grad_out_val;
            grad_in_row[channel_idx] +=
                (grad_norm - grad_norm_mean - normalized * grad_norm_dot_mean) * inv_std_val;
        }
    }
}

void layernorm_backward(float *grad_input, float *grad_weight, float *grad_bias,
                        const float *grad_output, const float *input, const float *weight,
                        const float *mean, const float *inv_std,
                        int batch_size, int seq_len, int channels) {
    if (batch_size <= 0 || seq_len <= 0 || channels <= 0) return;

    size_t num_tokens          = (size_t)batch_size * (size_t)seq_len;
    int    num_threads         = llm_parallel_num_threads();
    size_t min_parallel_tokens = (size_t)LLM_PARALLEL_MIN_CHUNKS * LLM_PARALLEL_MIN_TOKENS;
    bool   use_parallel        = (num_threads > 1 && num_tokens >= min_parallel_tokens);

    float  stack_scratch[LLM_PARALLEL_MAX_THREADS *
                         LLM_LAYERNORM_GRAD_VECS_PER_WORKER *
                         LLM_LAYERNORM_STACK_MAX_CHANNELS];
    float *heap_scratch    = NULL;
    float *worker_partials = NULL;

    if (use_parallel) {
        size_t worker_stride  = (size_t)LLM_LAYERNORM_GRAD_VECS_PER_WORKER * (size_t)channels;
        size_t scratch_floats = (size_t)num_threads * worker_stride;
        if (channels <= LLM_LAYERNORM_STACK_MAX_CHANNELS &&
            num_threads <= LLM_PARALLEL_MAX_THREADS) {
            memset(stack_scratch, 0, scratch_floats * sizeof(float));
            worker_partials = stack_scratch;
        } else {
            heap_scratch    = (float *)CALLOC_CHECK(scratch_floats, sizeof(float));
            worker_partials = heap_scratch;
        }
    }

    LayerNormBackwardCtx ctx = {
        .grad_input      = grad_input,
        .grad_weight     = grad_weight,
        .grad_bias       = grad_bias,
        .worker_partials = worker_partials,
        .grad_output     = grad_output,
        .input           = input,
        .weight          = weight,
        .mean            = mean,
        .inv_std         = inv_std,
        .channels        = channels
    };

    if (use_parallel) {
        llm_parallel_for(num_tokens, LLM_PARALLEL_MIN_TOKENS, layernorm_backward_worker, &ctx);
        size_t worker_stride = (size_t)LLM_LAYERNORM_GRAD_VECS_PER_WORKER * (size_t)channels;
        for (int thread_idx = 0; thread_idx < num_threads; thread_idx++) {
            const float *worker_weight_grad =
                worker_partials + (size_t)thread_idx * worker_stride;
            const float *worker_bias_grad = worker_weight_grad + (size_t)channels;
            for (int channel_idx = 0; channel_idx < channels; channel_idx++) {
                grad_weight[channel_idx] += worker_weight_grad[channel_idx];
                grad_bias[channel_idx]   += worker_bias_grad[channel_idx];
            }
        }
        free(heap_scratch);
    } else {
        layernorm_backward_worker(0, num_tokens, 0, &ctx);
    }
}
