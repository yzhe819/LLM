#include "layers.h"
#include "constants.h"
#include <math.h>
#include <stddef.h>

/*
 * Layer 2: Layer Normalization (Pre-LN Transformer normalization)
 *
 * Normalizes each token vector x (length C) to zero mean and unit variance,
 * then applies learnable scale (`weight`) and shift (`bias`):
 *   norm = (x - mean) * rstd,   where rstd = 1 / sqrt(var + eps)
 *   out  = norm * weight + bias
 *
 * Shapes:
 *   inp, out        : (B, T, C)
 *   mean, rstd      : (B, T)    saved for backward pass
 *   weight, bias    : (C)
 */

void layernorm_forward(float *out, float *mean, float *rstd,
                       const float *inp, const float *weight, const float *bias,
                       int B, int T, int C) {
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            size_t bt = (size_t)b * T + t;
            const float *x = inp + bt * C;
            float *y       = out + bt * C;

            /* 1. Compute mean across channels */
            float m = 0.0f;
            for (int i = 0; i < C; i++) {
                m += x[i];
            }
            m /= (float)C;

            /* 2. Compute variance across channels */
            float v = 0.0f;
            for (int i = 0; i < C; i++) {
                float xshift = x[i] - m;
                v += xshift * xshift;
            }
            v /= (float)C;

            /* 3. Compute reciprocal standard deviation */
            float s = 1.0f / sqrtf(v + LLM_LAYERNORM_EPS);

            /* 4. Normalize, scale, and shift */
            for (int i = 0; i < C; i++) {
                float norm = (x[i] - m) * s;
                y[i] = norm * weight[i] + bias[i];
            }

            /* Cache statistics needed by layernorm_backward (optional during inference) */
            if (mean) mean[bt] = m;
            if (rstd) rstd[bt] = s;
        }
    }
}

void layernorm_backward(float *dinp, float *dweight, float *dbias,
                        const float *dout, const float *inp, const float *weight,
                        const float *mean, const float *rstd,
                        int B, int T, int C) {
    /*
     * Gradient derivation for y = ((x - m) * s) * w + b:
     *   dnorm = dout * w
     *   dx    = s * (dnorm - mean(dnorm) - norm * mean(dnorm * norm))
     * All gradients accumulate via `+=`.
     */
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            size_t bt = (size_t)b * T + t;
            const float *dout_bt = dout + bt * C;
            const float *inp_bt  = inp  + bt * C;
            float       *dinp_bt = dinp + bt * C;
            float m = mean[bt];
            float s = rstd[bt];

            /* First pass: compute two scalar reductions across channels */
            float dnorm_mean = 0.0f;
            float dnorm_norm_mean = 0.0f;
            for (int i = 0; i < C; i++) {
                float norm  = (inp_bt[i] - m) * s;
                float dnorm = weight[i] * dout_bt[i];
                dnorm_mean      += dnorm;
                dnorm_norm_mean += dnorm * norm;
            }
            dnorm_mean      /= (float)C;
            dnorm_norm_mean /= (float)C;

            /* Second pass: accumulate parameter and input gradients */
            for (int i = 0; i < C; i++) {
                float norm  = (inp_bt[i] - m) * s;
                float dnorm = weight[i] * dout_bt[i];

                dbias[i]   += dout_bt[i];
                dweight[i] += norm * dout_bt[i];
                dinp_bt[i] += (dnorm - dnorm_mean - norm * dnorm_norm_mean) * s;
            }
        }
    }
}
