#include "layers.h"
#include <math.h>

/*
 * Layer 5: GELU Activation (Gaussian Error Linear Unit, tanh approximation)
 *
 * Exact GPT-2 / karpathy/llm.c formula:
 *   GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 */

static const float GELU_SCALING_FACTOR = 0.7978845608028654f; /* sqrt(2 / pi) */

void gelu_forward(float *out, const float *inp, int N) {
    for (int i = 0; i < N; i++) {
        float x = inp[i];
        float cube = 0.044715f * x * x * x;
        out[i] = 0.5f * x * (1.0f + tanhf(GELU_SCALING_FACTOR * (x + cube)));
    }
}

void gelu_backward(float *dinp, const float *inp, const float *dout, int N) {
    for (int i = 0; i < N; i++) {
        float x = inp[i];
        float cube = 0.044715f * x * x * x;
        float tanh_arg = GELU_SCALING_FACTOR * (x + cube);
        float tanh_out = tanhf(tanh_arg);
        /* sech^2(u) = 1 - tanh^2(u): avoids coshf() overflow for large |x| */
        float sech_sq  = 1.0f - tanh_out * tanh_out;
        float local_grad = 0.5f * (1.0f + tanh_out)
                         + x * 0.5f * sech_sq * GELU_SCALING_FACTOR
                           * (1.0f + 3.0f * 0.044715f * x * x);
        dinp[i] += local_grad * dout[i];
    }
}
