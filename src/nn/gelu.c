#include "layers.h"
#include "constants.h"
#include <math.h>

/*
 * Layer 5: GELU Activation (tanh approximation)
 *
 * Forward : y = 0.5 * x * (1 + tanh(u)),   u = sqrt(2/pi) * (x + c * x^3)
 * Backward: dy/dx = 0.5 * (1 + tanh(u))
 *                 + 0.5 * x * (1 - tanh^2(u)) * sqrt(2/pi) * (1 + 3 * c * x^2)
 * Using sech^2(u) = 1 - tanh^2(u) prevents coshf() overflow for large |x|.
 */

void gelu_forward(float *out, const float *inp, size_t N) {
    for (size_t i = 0; i < N; i++) {
        float x = inp[i];
        float cube = LLM_GELU_CUBIC_COEFF * x * x * x;
        float tanh_arg = LLM_GELU_SCALING_FACTOR * (x + cube);
        out[i] = 0.5f * x * (1.0f + tanhf(tanh_arg));
    }
}

void gelu_backward(float *dinp, const float *inp, const float *dout, size_t N) {
    for (size_t i = 0; i < N; i++) {
        float x = inp[i];
        float cube = LLM_GELU_CUBIC_COEFF * x * x * x;
        float tanh_out = tanhf(LLM_GELU_SCALING_FACTOR * (x + cube));
        float sech_sq = 1.0f - tanh_out * tanh_out;
        float local_grad = 0.5f * (1.0f + tanh_out)
                         + 0.5f * x * sech_sq * LLM_GELU_SCALING_FACTOR
                           * (1.0f + 3.0f * LLM_GELU_CUBIC_COEFF * x * x);
        dinp[i] += local_grad * dout[i];
    }
}
