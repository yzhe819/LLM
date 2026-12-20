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
    for (size_t bt = 0; bt < (size_t)B * T; bt++) {
        const float *x = inp + bt * C;
        float *y = out + bt * C;
        float m = 0.0f, v = 0.0f;
        for (int i = 0; i < C; i++) m += x[i];
        m /= (float)C;
        for (int i = 0; i < C; i++) {
            float d = x[i] - m;
            v += d * d;
        }
        float s = 1.0f / sqrtf(v / (float)C + LLM_LAYERNORM_EPS);
        for (int i = 0; i < C; i++) y[i] = ((x[i] - m) * s) * weight[i] + bias[i];
        if (mean) mean[bt] = m;
        if (rstd) rstd[bt] = s;
    }
}

void layernorm_backward(float *dinp, float *dweight, float *dbias,
                        const float *dout, const float *inp, const float *weight,
                        const float *mean, const float *rstd, int B, int T, int C) {
    for (size_t bt = 0; bt < (size_t)B * T; bt++) {
        const float *dout_bt = dout + bt * C, *inp_bt = inp + bt * C;
        float *dinp_bt = dinp + bt * C;
        float m = mean[bt], s = rstd[bt];
        float dnorm_mean = 0.0f, dnorm_norm_mean = 0.0f;
        for (int i = 0; i < C; i++) {
            float norm = (inp_bt[i] - m) * s, dnorm = weight[i] * dout_bt[i];
            dnorm_mean += dnorm;
            dnorm_norm_mean += dnorm * norm;
        }
        dnorm_mean /= (float)C;
        dnorm_norm_mean /= (float)C;
        for (int i = 0; i < C; i++) {
            float norm = (inp_bt[i] - m) * s, dnorm = weight[i] * dout_bt[i];
            dbias[i]   += dout_bt[i];
            dweight[i] += norm * dout_bt[i];
            dinp_bt[i] += (dnorm - dnorm_mean - norm * dnorm_norm_mean) * s;
        }
    }
}
