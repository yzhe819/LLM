#include "layers.h"
#include "constants.h"
#include <math.h>

/*
 * Layer 2: Pre-LN Layer Normalization
 *
 * Forward : norm = (x - mean) * rstd,  rstd = 1 / sqrt(var + eps),  out = norm * w + b
 * Backward: dnorm = dout * w,  dx += rstd * (dnorm - mean(dnorm) - norm * mean(dnorm * norm))
 * Shapes  : inp, out (B, T, C); mean, rstd (B, T) [nullable in inference]; w, b (C)
 */

void layernorm_forward(float *out, float *mean, float *rstd,
                       const float *inp, const float *weight, const float *bias,
                       int B, int T, int C) {
    size_t num_tokens = (size_t)B * (size_t)T;
    for (size_t bt = 0; bt < num_tokens; bt++) {
        const float *x = inp + bt * C;
        float       *y = out + bt * C;

        float m = 0.0f;
        for (int i = 0; i < C; i++) {
            m += x[i];
        }
        m /= (float)C;

        float var = 0.0f;
        for (int i = 0; i < C; i++) {
            float diff = x[i] - m;
            var += diff * diff;
        }
        var /= (float)C;

        float s = 1.0f / sqrtf(var + LLM_LAYERNORM_EPS);
        for (int i = 0; i < C; i++) {
            float norm = (x[i] - m) * s;
            y[i] = norm * weight[i] + bias[i];
        }

        if (mean) mean[bt] = m;
        if (rstd) rstd[bt] = s;
    }
}

void layernorm_backward(float *dinp, float *dweight, float *dbias,
                        const float *dout, const float *inp, const float *weight,
                        const float *mean, const float *rstd, int B, int T, int C) {
    size_t num_tokens = (size_t)B * (size_t)T;
    for (size_t bt = 0; bt < num_tokens; bt++) {
        const float *dout_bt = dout + bt * C;
        const float *inp_bt  = inp + bt * C;
        float       *dinp_bt = dinp + bt * C;
        float m = mean[bt];
        float s = rstd[bt];

        /* Pass 1: compute the two channel-wise reductions */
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

        /* Pass 2: accumulate gradients into dbias, dweight, and dinp */
        for (int i = 0; i < C; i++) {
            float norm  = (inp_bt[i] - m) * s;
            float dnorm = weight[i] * dout_bt[i];
            dbias[i]   += dout_bt[i];
            dweight[i] += norm * dout_bt[i];
            dinp_bt[i] += (dnorm - dnorm_mean - norm * dnorm_norm_mean) * s;
        }
    }
}
