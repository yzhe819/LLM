#include "layers.h"
#include "constants.h"
#include "parallel.h"

#if defined(USE_ACCELERATE)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#elif defined(USE_OPENBLAS)
#include <cblas.h>
#endif

/*
 * Layer 3: Linear Projection (Matrix Multiplication)
 *
 * Forward : output = input @ weight^T + bias     (num_rows = batch_size * seq_len)
 * Backward: grad_input  += grad_output @ weight
 *           grad_weight += grad_output^T @ input
 *           grad_bias   += sum_rows grad_output[row, :]
 * Shapes  : input (num_rows, channels), weight (out_channels, channels),
 *           bias (out_channels, nullable), output (num_rows, out_channels)
 * Backends: Accelerate BLAS (macOS), OpenBLAS (Linux), or parallel tiled pure C11.
 */

const char *matmul_backend_name(void) {
#if defined(USE_ACCELERATE)
    return "Apple Accelerate BLAS (cblas_sgemm)";
#elif defined(USE_OPENBLAS)
    return "OpenBLAS (cblas_sgemm)";
#else
    return "Pure C11 Reference";
#endif
}

#if defined(USE_ACCELERATE) || defined(USE_OPENBLAS)

typedef struct {
    float       *output;
    const float *bias;
    int          out_channels;
} BiasAddCtx;

static void bias_add_worker(size_t start_row, size_t end_row,
                            int worker_id, void *raw_context) {
    (void)worker_id;
    const BiasAddCtx *ctx = (const BiasAddCtx *)raw_context;
    int out_channels = ctx->out_channels;

    for (size_t row_idx = start_row; row_idx < end_row; row_idx++) {
        float *output_row = ctx->output + row_idx * (size_t)out_channels;
        for (int col_idx = 0; col_idx < out_channels; col_idx++) {
            output_row[col_idx] += ctx->bias[col_idx];
        }
    }
}

typedef struct {
    float       *grad_bias;
    const float *grad_output;
    size_t       num_rows;
    int          out_channels;
} BiasGradCtx;

static void bias_grad_worker(size_t start_tile, size_t end_tile,
                             int worker_id, void *raw_context) {
    (void)worker_id;
    const BiasGradCtx *ctx = (const BiasGradCtx *)raw_context;
    size_t num_rows     = ctx->num_rows;
    int    out_channels = ctx->out_channels;

    for (size_t tile_idx = start_tile; tile_idx < end_tile; tile_idx++) {
        int col_start = (int)(tile_idx * LLM_VECTOR_TILE_SIZE);
        int col_end   = col_start + LLM_VECTOR_TILE_SIZE;
        if (col_end > out_channels) col_end = out_channels;

        for (size_t row_idx = 0; row_idx < num_rows; row_idx++) {
            const float *grad_out_row = ctx->grad_output + row_idx * (size_t)out_channels;
            for (int col_idx = col_start; col_idx < col_end; col_idx++) {
                ctx->grad_bias[col_idx] += grad_out_row[col_idx];
            }
        }
    }
}

static void matmul_forward_backend(float *output, const float *input,
                                   const float *weight, const float *bias,
                                   size_t num_rows, int channels, int out_channels) {
    if (num_rows == (size_t)LLM_INFER_SEQ_ONE) {
        cblas_sgemv(CblasRowMajor, CblasNoTrans,
                    out_channels, channels, 1.0f,
                    weight, channels, input, 1, 0.0f, output, 1);
    } else {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    (int)num_rows, out_channels, channels, 1.0f,
                    input, channels, weight, channels, 0.0f, output, out_channels);
    }
    if (bias) {
        BiasAddCtx ctx = {
            .output       = output,
            .bias         = bias,
            .out_channels = out_channels
        };
        size_t min_rows = llm_parallel_min_rows((size_t)out_channels);
        llm_parallel_for(num_rows, min_rows, bias_add_worker, &ctx);
    }
}

static void matmul_backward_backend(float *grad_input, float *grad_weight, float *grad_bias,
                                    const float *grad_output, const float *input,
                                    const float *weight,
                                    size_t num_rows, int channels, int out_channels) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)num_rows, channels, out_channels, 1.0f,
                grad_output, out_channels, weight, channels, 1.0f, grad_input, channels);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                out_channels, channels, (int)num_rows, 1.0f,
                grad_output, out_channels, input, channels, 1.0f, grad_weight, channels);

    if (grad_bias) {
        size_t num_tiles =
            ((size_t)out_channels + LLM_VECTOR_TILE_SIZE - 1) / LLM_VECTOR_TILE_SIZE;
        BiasGradCtx ctx = {
            .grad_bias    = grad_bias,
            .grad_output  = grad_output,
            .num_rows     = num_rows,
            .out_channels = out_channels
        };
        size_t total_elements        = num_rows * (size_t)out_channels;
        size_t min_parallel_elements =
            (size_t)LLM_PARALLEL_MIN_CHUNKS * LLM_PARALLEL_MIN_ELEMENTS;
        if (total_elements >= min_parallel_elements && num_tiles > 1) {
            llm_parallel_for(num_tiles, 1, bias_grad_worker, &ctx);
        } else {
            bias_grad_worker(0, num_tiles, 0, &ctx);
        }
    }
}

#else /* Pure C11 Reference */

typedef struct {
    float       *output;
    const float *input;
    const float *weight;
    const float *bias;
    size_t       num_rows;
    int          channels;
    int          out_channels;
} MatmulForwardCtx;

static void matmul_forward_tile_worker(size_t start_tile, size_t end_tile,
                                       int worker_id, void *raw_context) {
    (void)worker_id;
    const MatmulForwardCtx *ctx = (const MatmulForwardCtx *)raw_context;
    size_t num_rows     = ctx->num_rows;
    int    channels     = ctx->channels;
    int    out_channels = ctx->out_channels;

    for (size_t tile_idx = start_tile; tile_idx < end_tile; tile_idx++) {
        size_t row_start = tile_idx * LLM_MATMUL_TILE_ROWS;
        size_t remaining = num_rows - row_start;
        size_t tile_rows =
            (remaining < LLM_MATMUL_TILE_ROWS) ? remaining : LLM_MATMUL_TILE_ROWS;

        for (int col_idx = 0; col_idx < out_channels; col_idx++) {
            const float *weight_row = ctx->weight + (size_t)col_idx * (size_t)channels;
            float        accumulators[LLM_MATMUL_TILE_ROWS];
            float        bias_val = ctx->bias ? ctx->bias[col_idx] : 0.0f;

            for (size_t tile_row = 0; tile_row < tile_rows; tile_row++) {
                accumulators[tile_row] = bias_val;
            }
            for (int channel_idx = 0; channel_idx < channels; channel_idx++) {
                float weight_val = weight_row[channel_idx];
                for (size_t tile_row = 0; tile_row < tile_rows; tile_row++) {
                    size_t input_offset =
                        (row_start + tile_row) * (size_t)channels + (size_t)channel_idx;
                    accumulators[tile_row] += ctx->input[input_offset] * weight_val;
                }
            }
            for (size_t tile_row = 0; tile_row < tile_rows; tile_row++) {
                size_t output_offset =
                    (row_start + tile_row) * (size_t)out_channels + (size_t)col_idx;
                ctx->output[output_offset] = accumulators[tile_row];
            }
        }
    }
}

typedef struct {
    float       *grad_input;
    float       *grad_weight;
    float       *grad_bias;
    const float *grad_output;
    const float *input;
    const float *weight;
    size_t       num_rows;
    int          channels;
    int          out_channels;
} MatmulBackwardCtx;

static void matmul_backward_input_worker(size_t start_row, size_t end_row,
                                         int worker_id, void *raw_context) {
    (void)worker_id;
    const MatmulBackwardCtx *ctx = (const MatmulBackwardCtx *)raw_context;
    int channels     = ctx->channels;
    int out_channels = ctx->out_channels;

    for (size_t row_idx = start_row; row_idx < end_row; row_idx++) {
        const float *grad_out_row = ctx->grad_output + row_idx * (size_t)out_channels;
        float       *grad_in_row  = ctx->grad_input + row_idx * (size_t)channels;
        for (int col_idx = 0; col_idx < out_channels; col_idx++) {
            const float *weight_row = ctx->weight + (size_t)col_idx * (size_t)channels;
            float        grad_val   = grad_out_row[col_idx];
            for (int channel_idx = 0; channel_idx < channels; channel_idx++) {
                grad_in_row[channel_idx] += weight_row[channel_idx] * grad_val;
            }
        }
    }
}

static void matmul_backward_weight_worker(size_t start_col, size_t end_col,
                                          int worker_id, void *raw_context) {
    (void)worker_id;
    const MatmulBackwardCtx *ctx = (const MatmulBackwardCtx *)raw_context;
    size_t num_rows     = ctx->num_rows;
    int    channels     = ctx->channels;
    int    out_channels = ctx->out_channels;

    for (size_t col_idx = start_col; col_idx < end_col; col_idx++) {
        float *grad_weight_row = ctx->grad_weight + col_idx * (size_t)channels;
        float  grad_bias_sum   = 0.0f;

        for (size_t row_idx = 0; row_idx < num_rows; row_idx++) {
            const float *input_row = ctx->input + row_idx * (size_t)channels;
            float        grad_val  = ctx->grad_output[row_idx * (size_t)out_channels + col_idx];
            grad_bias_sum += grad_val;
            for (int channel_idx = 0; channel_idx < channels; channel_idx++) {
                grad_weight_row[channel_idx] += input_row[channel_idx] * grad_val;
            }
        }
        if (ctx->grad_bias) ctx->grad_bias[col_idx] += grad_bias_sum;
    }
}

static void matmul_forward_backend(float *output, const float *input,
                                   const float *weight, const float *bias,
                                   size_t num_rows, int channels, int out_channels) {
    size_t num_tiles = (num_rows + LLM_MATMUL_TILE_ROWS - 1) / LLM_MATMUL_TILE_ROWS;
    MatmulForwardCtx ctx = {
        .output       = output,
        .input        = input,
        .weight       = weight,
        .bias         = bias,
        .num_rows     = num_rows,
        .channels     = channels,
        .out_channels = out_channels
    };
    llm_parallel_for(num_tiles, 1, matmul_forward_tile_worker, &ctx);
}

static void matmul_backward_backend(float *grad_input, float *grad_weight, float *grad_bias,
                                    const float *grad_output, const float *input,
                                    const float *weight,
                                    size_t num_rows, int channels, int out_channels) {
    MatmulBackwardCtx ctx = {
        .grad_input   = grad_input,
        .grad_weight  = grad_weight,
        .grad_bias    = grad_bias,
        .grad_output  = grad_output,
        .input        = input,
        .weight       = weight,
        .num_rows     = num_rows,
        .channels     = channels,
        .out_channels = out_channels
    };
    size_t work_per_row = (size_t)channels * (size_t)out_channels;
    size_t work_per_col = num_rows * (size_t)channels;
    size_t min_rows = (work_per_row >= LLM_PARALLEL_MIN_ELEMENTS)
                          ? 1
                          : LLM_MATMUL_BACKWARD_FALLBACK_GRAIN;
    size_t min_cols = (work_per_col >= LLM_PARALLEL_MIN_ELEMENTS)
                          ? 1
                          : LLM_MATMUL_BACKWARD_FALLBACK_GRAIN;
    llm_parallel_for(num_rows, min_rows, matmul_backward_input_worker, &ctx);
    llm_parallel_for((size_t)out_channels, min_cols, matmul_backward_weight_worker, &ctx);
}

#endif /* USE_ACCELERATE || USE_OPENBLAS */

void matmul_forward(float *output, const float *input,
                    const float *weight, const float *bias,
                    int batch_size, int seq_len, int channels, int out_channels) {
    if (batch_size <= 0 || seq_len <= 0 || channels <= 0 || out_channels <= 0) return;

    size_t num_rows = (size_t)batch_size * (size_t)seq_len;
    matmul_forward_backend(output, input, weight, bias, num_rows, channels, out_channels);
}

void matmul_backward(float *grad_input, float *grad_weight, float *grad_bias,
                     const float *grad_output, const float *input, const float *weight,
                     int batch_size, int seq_len, int channels, int out_channels) {
    if (batch_size <= 0 || seq_len <= 0 || channels <= 0 || out_channels <= 0) return;

    size_t num_rows = (size_t)batch_size * (size_t)seq_len;
    matmul_backward_backend(grad_input, grad_weight, grad_bias,
                            grad_output, input, weight, num_rows, channels, out_channels);
}
