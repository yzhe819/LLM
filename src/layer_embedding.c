#include "layers.h"
#include <stddef.h>

/*
 * Layer 1: Token + Position Embedding
 *
 * Converts discrete integer token IDs into dense continuous vectors by summing:
 *   out[b, t, :] = wte[inp[b, t], :] + wpe[t, :]
 *
 * Shapes:
 *   inp : (B, T)      integer token IDs in [0, vocab_size)
 *   wte : (Vp, C)     token embedding table
 *   wpe : (maxT, C)   learned absolute position embedding table
 *   out : (B, T, C)   embedded sequence vectors
 */

void encoder_forward(float *out, const int *inp, const float *wte, const float *wpe,
                     int B, int T, int C) {
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            float *out_bt = out + ((size_t)b * T + t) * C;
            int ix = inp[(size_t)b * T + t];
            const float *wte_ix = wte + (size_t)ix * C;
            const float *wpe_t  = wpe + (size_t)t * C;

            for (int c = 0; c < C; c++) {
                out_bt[c] = wte_ix[c] + wpe_t[c];
            }
        }
    }
}

void encoder_backward(float *dwte, float *dwpe, const float *dout, const int *inp,
                      int B, int T, int C) {
    /*
     * Multiple positions may share the same token ID (and every batch element
     * shares position `t`), so gradients MUST accumulate via `+=`.
     */
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            const float *dout_bt = dout + ((size_t)b * T + t) * C;
            int ix = inp[(size_t)b * T + t];
            float *dwte_ix = dwte + (size_t)ix * C;
            float *dwpe_t  = dwpe + (size_t)t * C;

            for (int c = 0; c < C; c++) {
                float d = dout_bt[c];
                dwte_ix[c] += d;
                dwpe_t[c]  += d;
            }
        }
    }
}
