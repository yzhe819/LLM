#include "layers.h"
#include "constants.h"
#include <float.h>
#include <math.h>

/*
 * Layer 7: Softmax & Cross-Entropy Loss (padded-vocab aware)
 *
 * Softmax runs strictly over real vocab [0, V); padded slots [V, Vp) get prob=0, grad=0.
 * Fused backward: dlogits[i] += (probs[i] - 1_{i == target}) * dloss
 * Shapes: logits, probs, dlogits (B, T, Vp); targets, losses, dlosses (B, T)
 */

void softmax_forward(float *probs, const float *logits, int B, int T, int V, int Vp) {
    size_t num_tokens = (size_t)B * (size_t)T;
    for (size_t bt = 0; bt < num_tokens; bt++) {
        const float *logits_bt = logits + bt * Vp;
        float       *probs_bt  = probs + bt * Vp;

        float maxval = -FLT_MAX;
        for (int i = 0; i < V; i++) {
            if (logits_bt[i] > maxval) maxval = logits_bt[i];
        }

        float sum = 0.0f;
        for (int i = 0; i < V; i++) {
            probs_bt[i] = expf(logits_bt[i] - maxval);
            sum += probs_bt[i];
        }

        float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (int i = 0; i < V; i++) {
            probs_bt[i] *= inv_sum;
        }
        for (int i = V; i < Vp; i++) {
            probs_bt[i] = 0.0f;
        }
    }
}

void crossentropy_forward(float *losses, const float *probs, const int *targets,
                          int B, int T, int Vp) {
    size_t num_tokens = (size_t)B * (size_t)T;
    for (size_t bt = 0; bt < num_tokens; bt++) {
        float prob = probs[bt * Vp + (size_t)targets[bt]];
        if (prob < LLM_LOSS_PROB_EPS) prob = LLM_LOSS_PROB_EPS;
        losses[bt] = -logf(prob);
    }
}

void crossentropy_softmax_backward(float *dlogits, const float *dlosses,
                                   const float *probs, const int *targets,
                                   int B, int T, int V, int Vp) {
    size_t num_tokens = (size_t)B * (size_t)T;
    for (size_t bt = 0; bt < num_tokens; bt++) {
        float       *dlogits_bt = dlogits + bt * Vp;
        const float *probs_bt   = probs + bt * Vp;
        float dloss = dlosses[bt];
        int target  = targets[bt];

        for (int i = 0; i < V; i++) {
            float indicator = (i == target) ? 1.0f : 0.0f;
            dlogits_bt[i] += (probs_bt[i] - indicator) * dloss;
        }
        for (int i = V; i < Vp; i++) {
            dlogits_bt[i] = 0.0f;
        }
    }
}
