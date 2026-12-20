#include "layers.h"
#include "constants.h"
#include <float.h>
#include <math.h>
#include <stddef.h>

/*
 * Layer 7: Softmax & Cross-Entropy Loss
 *
 * Respects padded vocabulary alignment (Vp >= V):
 *   - Softmax is computed strictly over real vocabulary tokens [0, V).
 *   - Padded slots [V, Vp) are forced to probability 0 and gradient 0.
 *
 * Shapes:
 *   logits, probs, dlogits : (B, T, Vp)
 *   targets                : (B, T)   ground-truth next token IDs in [0, V)
 *   losses, dlosses        : (B, T)
 */

void softmax_forward(float *probs, const float *logits, int B, int T, int V, int Vp) {
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            size_t bt = (size_t)b * T + t;
            const float *logits_bt = logits + bt * Vp;
            float       *probs_bt  = probs  + bt * Vp;

            /* Subtract max for numerical stability */
            float maxval = -FLT_MAX;
            for (int i = 0; i < V; i++) {
                if (logits_bt[i] > maxval) {
                    maxval = logits_bt[i];
                }
            }

            float sum = 0.0f;
            for (int i = 0; i < V; i++) {
                float p = expf(logits_bt[i] - maxval);
                probs_bt[i] = p;
                sum += p;
            }
            float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            for (int i = 0; i < V; i++) {
                probs_bt[i] *= inv_sum;
            }

            /* Padded vocab entries carry zero probability */
            for (int i = V; i < Vp; i++) {
                probs_bt[i] = 0.0f;
            }
        }
    }
}

void crossentropy_forward(float *losses, const float *probs, const int *targets,
                          int B, int T, int Vp) {
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            size_t bt = (size_t)b * T + t;
            const float *probs_bt = probs + bt * Vp;
            int ix = targets[bt];
            float p = probs_bt[ix];
            if (p < LLM_LOSS_PROB_EPS) p = LLM_LOSS_PROB_EPS; /* Guard against log(0) */
            losses[bt] = -logf(p);
        }
    }
}

void crossentropy_softmax_backward(float *dlogits, const float *dlosses,
                                   const float *probs, const int *targets,
                                   int B, int T, int V, int Vp) {
    /*
     * Fused gradient of CrossEntropy(Softmax(logits), target):
     *   dL/dlogit[i] = (probs[i] - 1_{i == target}) * dloss
     */
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            size_t bt = (size_t)b * T + t;
            float       *dlogits_bt = dlogits + bt * Vp;
            const float *probs_bt   = probs   + bt * Vp;
            float dloss = dlosses[bt];
            int ix = targets[bt];

            for (int i = 0; i < V; i++) {
                float indicator = (i == ix) ? 1.0f : 0.0f;
                dlogits_bt[i] += (probs_bt[i] - indicator) * dloss;
            }
            for (int i = V; i < Vp; i++) {
                dlogits_bt[i] = 0.0f;
            }
        }
    }
}
