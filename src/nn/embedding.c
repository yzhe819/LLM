#include "layers.h"

/*
 * Layer 1: Token + Position Embedding
 *
 * Forward : out[b, t, :] = wte[inp[b, t], :] + wpe[t, :]
 * Backward: accumulates (+=) dout into dwte[inp[b, t], :] and dwpe[t, :]
 * Shapes  : inp (B, T), wte (Vp, C), wpe (maxT, C), out (B, T, C)
 */

void encoder_forward(float *out, const int *inp, const float *wte, const float *wpe,
                     int B, int T, int C) {
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            float       *out_bt = out + ((size_t)b * T + t) * C;
            int token           = inp[(size_t)b * T + t];
            const float *wte_ix = wte + (size_t)token * C;
            const float *wpe_t  = wpe + (size_t)t * C;

            for (int c = 0; c < C; c++) {
                out_bt[c] = wte_ix[c] + wpe_t[c];
            }
        }
    }
}

void encoder_backward(float *dwte, float *dwpe, const float *dout, const int *inp,
                      int B, int T, int C) {
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            const float *dout_bt = dout + ((size_t)b * T + t) * C;
            int token            = inp[(size_t)b * T + t];
            float       *dwte_ix = dwte + (size_t)token * C;
            float       *dwpe_t  = dwpe + (size_t)t * C;

            for (int c = 0; c < C; c++) {
                dwte_ix[c] += dout_bt[c];
                dwpe_t[c]  += dout_bt[c];
            }
        }
    }
}
