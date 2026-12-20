#include "layers.h"
#include "constants.h"
#include <math.h>

/*
 * Layer 5: GELU Activation (Gaussian Error Linear Unit, tanh approximation)
 *   GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + c * x^3)))
 */

void gelu_forward(float *out, const float *inp, size_t N) {
    for (size_t i = 0; i < N; i++) {
        float x = inp[i];
        float cube = LLM_GELU_CUBIC_COEFF * x * x * x;
        out[i] = 0.5f * x * (1.0f + tanhf(LLM_GELU_SCALING_FACTOR * (x + cube)));
    }
}

void gelu_backward(float *dinp, const float *inp, const float *dout, size_t N) {
    for (size_t i = 0; i < N; i++) {
        float x = inp[i];
        float cube = LLM_GELU_CUBIC_COEFF * x * x * x;
        float tanh_arg = LLM_GELU_SCALING_FACTOR * (x + cube);
        float tanh_out = tanhf(tanh_arg);
        /* sech^2(u) = 1 - tanh^2(u): avoids coshf() overflow for large |x| */
        float sech_sq  = 1.0f - tanh_out * tanh_out;
        float local_grad = 0.5f * (1.0f + tanh_out)
                         + x * 0.5f * sech_sq * LLM_GELU_SCALING_FACTOR
                           * (1.0f + 3.0f * LLM_GELU_CUBIC_COEFF * x * x);
        dinp[i] += local_grad * dout[i];
    }
}
