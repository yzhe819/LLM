#include "layers.h"
#include "constants.h"
#include "parallel.h"

#include <math.h>

#if defined(USE_ACCELERATE)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#endif

/*
 * Layer 5: GELU Activation (tanh approximation)
 *
 * Forward : y = 0.5 * x * (1 + tanh(u)),   u = sqrt(2/pi) * (x + c * x^3)
 * Backward: dy/dx = 0.5 * (1 + tanh(u))
 *                 + 0.5 * x * (1 - tanh^2(u)) * sqrt(2/pi) * (1 + 3 * c * x^2)
 * Using sech^2(u) = 1 - tanh^2(u) prevents coshf() overflow for large |x|.
 */

static inline float gelu_tanh_argument(float input_val) {
    float cubic_term = LLM_GELU_CUBIC_COEFF * input_val * input_val * input_val;
    return LLM_GELU_SCALING_FACTOR * (input_val + cubic_term);
}

static inline float gelu_from_tanh(float input_val, float tanh_val) {
    return LLM_GELU_HALF * input_val * (1.0f + tanh_val);
}

static inline float gelu_derivative_from_tanh(float input_val, float tanh_val) {
    float sech_squared = 1.0f - tanh_val * tanh_val;
    float poly_deriv   = 1.0f + LLM_CUBIC_DERIV_COEFF * LLM_GELU_CUBIC_COEFF *
                                    input_val * input_val;
    return LLM_GELU_HALF * (1.0f + tanh_val) +
           LLM_GELU_HALF * input_val * sech_squared * LLM_GELU_SCALING_FACTOR * poly_deriv;
}

typedef struct {
    float       *output;
    const float *input;
} GeluForwardCtx;

static void gelu_forward_worker(size_t start_idx, size_t end_idx,
                                int worker_id, void *raw_context) {
    (void)worker_id;
    const GeluForwardCtx *ctx = (const GeluForwardCtx *)raw_context;

#if defined(USE_ACCELERATE)
    float tanh_args[LLM_VECTOR_TILE_SIZE];
    float tanh_vals[LLM_VECTOR_TILE_SIZE];

    for (size_t tile_start = start_idx; tile_start < end_idx; tile_start += LLM_VECTOR_TILE_SIZE) {
        size_t remaining = end_idx - tile_start;
        int    tile_len  =
            (remaining < LLM_VECTOR_TILE_SIZE) ? (int)remaining : LLM_VECTOR_TILE_SIZE;
        for (int tile_idx = 0; tile_idx < tile_len; tile_idx++) {
            tanh_args[tile_idx] = gelu_tanh_argument(ctx->input[tile_start + (size_t)tile_idx]);
        }
        vvtanhf(tanh_vals, tanh_args, &tile_len);
        for (int tile_idx = 0; tile_idx < tile_len; tile_idx++) {
            size_t elem_idx     = tile_start + (size_t)tile_idx;
            ctx->output[elem_idx] = gelu_from_tanh(ctx->input[elem_idx], tanh_vals[tile_idx]);
        }
    }
#else
    for (size_t elem_idx = start_idx; elem_idx < end_idx; elem_idx++) {
        float input_val       = ctx->input[elem_idx];
        float tanh_val        = tanhf(gelu_tanh_argument(input_val));
        ctx->output[elem_idx] = gelu_from_tanh(input_val, tanh_val);
    }
#endif
}

typedef struct {
    float       *grad_input;
    const float *input;
    const float *grad_output;
} GeluBackwardCtx;

static void gelu_backward_worker(size_t start_idx, size_t end_idx,
                                 int worker_id, void *raw_context) {
    (void)worker_id;
    const GeluBackwardCtx *ctx = (const GeluBackwardCtx *)raw_context;

#if defined(USE_ACCELERATE)
    float tanh_args[LLM_VECTOR_TILE_SIZE];
    float tanh_vals[LLM_VECTOR_TILE_SIZE];

    for (size_t tile_start = start_idx; tile_start < end_idx; tile_start += LLM_VECTOR_TILE_SIZE) {
        size_t remaining = end_idx - tile_start;
        int    tile_len  =
            (remaining < LLM_VECTOR_TILE_SIZE) ? (int)remaining : LLM_VECTOR_TILE_SIZE;
        for (int tile_idx = 0; tile_idx < tile_len; tile_idx++) {
            tanh_args[tile_idx] = gelu_tanh_argument(ctx->input[tile_start + (size_t)tile_idx]);
        }
        vvtanhf(tanh_vals, tanh_args, &tile_len);
        for (int tile_idx = 0; tile_idx < tile_len; tile_idx++) {
            size_t elem_idx   = tile_start + (size_t)tile_idx;
            float  local_grad = gelu_derivative_from_tanh(ctx->input[elem_idx],
                                                          tanh_vals[tile_idx]);
            ctx->grad_input[elem_idx] += local_grad * ctx->grad_output[elem_idx];
        }
    }
#else
    for (size_t elem_idx = start_idx; elem_idx < end_idx; elem_idx++) {
        float input_val  = ctx->input[elem_idx];
        float tanh_val   = tanhf(gelu_tanh_argument(input_val));
        float local_grad = gelu_derivative_from_tanh(input_val, tanh_val);
        ctx->grad_input[elem_idx] += local_grad * ctx->grad_output[elem_idx];
    }
#endif
}

void gelu_forward(float *output, const float *input, size_t num_elements) {
    if (num_elements == 0) return;

    GeluForwardCtx ctx = {.output = output, .input = input};
    llm_parallel_for(num_elements, LLM_PARALLEL_MIN_ELEMENTS, gelu_forward_worker, &ctx);
}

void gelu_backward(float *grad_input, const float *input, const float *grad_output,
                   size_t num_elements) {
    if (num_elements == 0) return;

    GeluBackwardCtx ctx = {
        .grad_input  = grad_input,
        .input       = input,
        .grad_output = grad_output
    };
    llm_parallel_for(num_elements, LLM_PARALLEL_MIN_ELEMENTS, gelu_backward_worker, &ctx);
}
