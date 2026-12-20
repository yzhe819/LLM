#include "layers.h"
#include "constants.h"
#include "parallel.h"

/*
 * Layer 6: Residual Skip Connection
 *
 * Forward : output[i] = input_a[i] + input_b[i]  (permits in-place output == input_a or input_b)
 * Backward: grad_input_a[i] += grad_output[i], grad_input_b[i] += grad_output[i]
 */

typedef struct {
    float       *output;
    const float *input_a;
    const float *input_b;
} ResidualForwardCtx;

static void residual_forward_worker(size_t start_idx, size_t end_idx,
                                    int worker_id, void *raw_context) {
    (void)worker_id;
    const ResidualForwardCtx *ctx = (const ResidualForwardCtx *)raw_context;

    for (size_t elem_idx = start_idx; elem_idx < end_idx; elem_idx++) {
        ctx->output[elem_idx] = ctx->input_a[elem_idx] + ctx->input_b[elem_idx];
    }
}

void residual_forward(float *output, const float *input_a, const float *input_b,
                      size_t num_elements) {
    if (num_elements == 0) return;

    ResidualForwardCtx ctx = {
        .output  = output,
        .input_a = input_a,
        .input_b = input_b
    };
    llm_parallel_for(num_elements, LLM_PARALLEL_MIN_ELEMENTS, residual_forward_worker, &ctx);
}

typedef struct {
    float       *grad_input_a;
    float       *grad_input_b;
    const float *grad_output;
} ResidualBackwardCtx;

static void residual_backward_worker(size_t start_idx, size_t end_idx,
                                     int worker_id, void *raw_context) {
    (void)worker_id;
    const ResidualBackwardCtx *ctx = (const ResidualBackwardCtx *)raw_context;

    for (size_t elem_idx = start_idx; elem_idx < end_idx; elem_idx++) {
        float grad_val = ctx->grad_output[elem_idx];
        ctx->grad_input_a[elem_idx] += grad_val;
        ctx->grad_input_b[elem_idx] += grad_val;
    }
}

void residual_backward(float *grad_input_a, float *grad_input_b, const float *grad_output,
                       size_t num_elements) {
    if (num_elements == 0) return;

    ResidualBackwardCtx ctx = {
        .grad_input_a = grad_input_a,
        .grad_input_b = grad_input_b,
        .grad_output  = grad_output
    };
    llm_parallel_for(num_elements, LLM_PARALLEL_MIN_ELEMENTS, residual_backward_worker, &ctx);
}
