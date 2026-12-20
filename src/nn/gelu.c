#include "layers.h"
#include "constants.h"
#include "parallel.h"

#include <math.h>

#if defined(USE_ACCELERATE)
#define ACCELERATE_NEW_LAPACK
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

typedef struct {
    float       *out;
    const float *inp;
    const float *dout;
} GeluCtx;

static void gelu_fwd_worker(size_t start, size_t end, int worker_id, void *raw_ctx) {
    (void)worker_id;
    const GeluCtx *ctx = (const GeluCtx *)raw_ctx;

#if defined(USE_ACCELERATE)
    float arg[LLM_VEC_BLOCK_SIZE];
    float th[LLM_VEC_BLOCK_SIZE];

    for (size_t base = start; base < end; base += LLM_VEC_BLOCK_SIZE) {
        size_t rem   = end - base;
        int    count = (rem < LLM_VEC_BLOCK_SIZE) ? (int)rem : LLM_VEC_BLOCK_SIZE;
        for (int i = 0; i < count; i++) {
            float x = ctx->inp[base + (size_t)i];
            arg[i]  = LLM_GELU_SCALING_FACTOR * (x + LLM_GELU_CUBIC_COEFF * x * x * x);
        }
        vvtanhf(th, arg, &count);
        for (int i = 0; i < count; i++) {
            float x = ctx->inp[base + (size_t)i];
            ctx->out[base + (size_t)i] = 0.5f * x * (1.0f + th[i]);
        }
    }
#else
    for (size_t i = start; i < end; i++) {
        float x        = ctx->inp[i];
        float cube     = LLM_GELU_CUBIC_COEFF * x * x * x;
        float tanh_arg = LLM_GELU_SCALING_FACTOR * (x + cube);
        ctx->out[i]    = 0.5f * x * (1.0f + tanhf(tanh_arg));
    }
#endif
}

static void gelu_bwd_worker(size_t start, size_t end, int worker_id, void *raw_ctx) {
    (void)worker_id;
    const GeluCtx *ctx = (const GeluCtx *)raw_ctx;

#if defined(USE_ACCELERATE)
    float arg[LLM_VEC_BLOCK_SIZE];
    float th[LLM_VEC_BLOCK_SIZE];

    for (size_t base = start; base < end; base += LLM_VEC_BLOCK_SIZE) {
        size_t rem   = end - base;
        int    count = (rem < LLM_VEC_BLOCK_SIZE) ? (int)rem : LLM_VEC_BLOCK_SIZE;
        for (int i = 0; i < count; i++) {
            float x = ctx->inp[base + (size_t)i];
            arg[i]  = LLM_GELU_SCALING_FACTOR * (x + LLM_GELU_CUBIC_COEFF * x * x * x);
        }
        vvtanhf(th, arg, &count);
        for (int i = 0; i < count; i++) {
            size_t idx        = base + (size_t)i;
            float  x          = ctx->inp[idx];
            float  t          = th[i];
            float  sech_sq    = 1.0f - t * t;
            float  local_grad = 0.5f * (1.0f + t)
                              + 0.5f * x * sech_sq * LLM_GELU_SCALING_FACTOR
                                * (1.0f + 3.0f * LLM_GELU_CUBIC_COEFF * x * x);
            ctx->out[idx] += local_grad * ctx->dout[idx];
        }
    }
#else
    for (size_t i = start; i < end; i++) {
        float x          = ctx->inp[i];
        float cube       = LLM_GELU_CUBIC_COEFF * x * x * x;
        float tanh_out   = tanhf(LLM_GELU_SCALING_FACTOR * (x + cube));
        float sech_sq    = 1.0f - tanh_out * tanh_out;
        float local_grad = 0.5f * (1.0f + tanh_out)
                         + 0.5f * x * sech_sq * LLM_GELU_SCALING_FACTOR
                           * (1.0f + 3.0f * LLM_GELU_CUBIC_COEFF * x * x);
        ctx->out[i] += local_grad * ctx->dout[i];
    }
#endif
}

void gelu_forward(float *out, const float *inp, size_t N) {
    GeluCtx ctx = {.out = out, .inp = inp, .dout = NULL};
    llm_parallel_for(N, LLM_PARALLEL_MIN_ELEMS, gelu_fwd_worker, &ctx);
}

void gelu_backward(float *dinp, const float *inp, const float *dout, size_t N) {
    GeluCtx ctx = {.out = dinp, .inp = inp, .dout = dout};
    llm_parallel_for(N, LLM_PARALLEL_MIN_ELEMS, gelu_bwd_worker, &ctx);
}
