#include "layers.h"
#include "constants.h"
#include <float.h>
#include <math.h>
#include <stddef.h>

/*
 * Layer 4: Multi-Head Causal Self-Attention
 *
 * Splits the combined QKV tensor into NH independent heads of size hs = C / NH.
 * Because GPT-2 is an autoregressive language model, token `t` may only attend
 * to past and current positions `t2 <= t` (causal masking).
 *
 * Shapes:
 *   inp (QKV)   : (B, T, 3*C)    [Q (C) | K (C) | V (C)] per token
 *   preatt, att : (B, NH, T, T)  attention logits & probabilities
 *   out         : (B, T, C)      concatenated head outputs
 */

void attention_forward(float *out, float *preatt, float *att, const float *inp,
                       int B, int T, int C, int NH) {
    int C3 = LLM_QKV_FACTOR * C;
    int hs = C / NH; /* Head size */
    float scale = 1.0f / sqrtf((float)hs);

    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < NH; h++) {
                const float *query_t = inp + ((size_t)b * T + t) * C3 + h * hs;
                size_t att_offset = (((size_t)b * NH + h) * T + t) * T;
                float *preatt_bth = preatt + att_offset;
                float *att_bth    = att    + att_offset;

                /* Pass 1: scaled dot-product Q · K^T for causal range t2 <= t */
                float maxval = -FLT_MAX;
                for (int t2 = 0; t2 <= t; t2++) {
                    const float *key_t2 = inp + ((size_t)b * T + t2) * C3 + h * hs + C;
                    float dot = 0.0f;
                    for (int i = 0; i < hs; i++) {
                        dot += query_t[i] * key_t2[i];
                    }
                    dot *= scale;
                    if (dot > maxval) {
                        maxval = dot;
                    }
                    preatt_bth[t2] = dot;
                }

                /* Pass 2: numerically stable softmax over t2 <= t */
                float expsum = 0.0f;
                for (int t2 = 0; t2 <= t; t2++) {
                    float expv = expf(preatt_bth[t2] - maxval);
                    expsum += expv;
                    att_bth[t2] = expv;
                }
                float inv_expsum = (expsum == 0.0f) ? 0.0f : (1.0f / expsum);
                for (int t2 = 0; t2 <= t; t2++) {
                    att_bth[t2] *= inv_expsum;
                }
                /* Future positions strictly masked to 0 */
                for (int t2 = t + 1; t2 < T; t2++) {
                    att_bth[t2] = 0.0f;
                }

                /* Pass 3: weighted sum of value vectors */
                float *out_bth = out + ((size_t)b * T + t) * C + h * hs;
                for (int i = 0; i < hs; i++) {
                    out_bth[i] = 0.0f;
                }
                for (int t2 = 0; t2 <= t; t2++) {
                    const float *value_t2 = inp + ((size_t)b * T + t2) * C3 + h * hs + 2 * C;
                    float a = att_bth[t2];
                    for (int i = 0; i < hs; i++) {
                        out_bth[i] += a * value_t2[i];
                    }
                }
            }
        }
    }
}

void attention_backward(float *dinp, float *dpreatt, float *datt,
                        const float *dout, const float *inp, const float *att,
                        int B, int T, int C, int NH) {
    /*
     * Backpropagates through all 3 stages of causal self-attention.
     * Uses the O(T) softmax backward identity:
     *   dpreatt[t2] = att[t2] * (datt[t2] - sum_j(att[j] * datt[j]))
     */
    int C3 = LLM_QKV_FACTOR * C;
    int hs = C / NH;
    float scale = 1.0f / sqrtf((float)hs);

    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < NH; h++) {
                size_t att_offset = (((size_t)b * NH + h) * T + t) * T;
                const float *att_bth     = att     + att_offset;
                float       *datt_bth    = datt    + att_offset;
                float       *dpreatt_bth = dpreatt + att_offset;
                const float *dout_bth    = dout    + ((size_t)b * T + t) * C + h * hs;

                /* Clear local scratch slices for this (b, h, t) row */
                for (int t2 = 0; t2 <= t; t2++) {
                    datt_bth[t2] = 0.0f;
                    dpreatt_bth[t2] = 0.0f;
                }

                /* Stage 3 backward: weighted sum of values */
                for (int t2 = 0; t2 <= t; t2++) {
                    const float *value_t2  = inp  + ((size_t)b * T + t2) * C3 + h * hs + 2 * C;
                    float       *dvalue_t2 = dinp + ((size_t)b * T + t2) * C3 + h * hs + 2 * C;
                    float a = att_bth[t2];
                    float da = 0.0f;
                    for (int i = 0; i < hs; i++) {
                        da += value_t2[i] * dout_bth[i];
                        dvalue_t2[i] += a * dout_bth[i];
                    }
                    datt_bth[t2] = da;
                }

                /* Stage 2 backward: causal softmax */
                float dot_att_datt = 0.0f;
                for (int t2 = 0; t2 <= t; t2++) {
                    dot_att_datt += att_bth[t2] * datt_bth[t2];
                }
                for (int t2 = 0; t2 <= t; t2++) {
                    dpreatt_bth[t2] = att_bth[t2] * (datt_bth[t2] - dot_att_datt);
                }

                /* Stage 1 backward: scaled Q · K^T */
                const float *query_t  = inp  + ((size_t)b * T + t) * C3 + h * hs;
                float       *dquery_t = dinp + ((size_t)b * T + t) * C3 + h * hs;
                for (int t2 = 0; t2 <= t; t2++) {
                    const float *key_t2  = inp  + ((size_t)b * T + t2) * C3 + h * hs + C;
                    float       *dkey_t2 = dinp + ((size_t)b * T + t2) * C3 + h * hs + C;
                    float dp = dpreatt_bth[t2] * scale;
                    for (int i = 0; i < hs; i++) {
                        dquery_t[i] += key_t2[i] * dp;
                        dkey_t2[i]  += query_t[i] * dp;
                    }
                }
            }
        }
    }
}
