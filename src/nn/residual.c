#include "layers.h"

/*
 * Layer 6: Residual Skip Connection
 *
 * Forward : out[i] = inp1[i] + inp2[i]
 * Backward: dinp1[i] += dout[i], dinp2[i] += dout[i]
 */

void residual_forward(float *out, const float *inp1, const float *inp2, size_t N) {
    for (size_t i = 0; i < N; i++) {
        out[i] = inp1[i] + inp2[i];
    }
}

void residual_backward(float *dinp1, float *dinp2, const float *dout, size_t N) {
    for (size_t i = 0; i < N; i++) {
        dinp1[i] += dout[i];
        dinp2[i] += dout[i];
    }
}
