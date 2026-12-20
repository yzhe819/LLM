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
    for (size_t bt = 0; bt < (size_t)B * T; bt++) {
        const float *l = logits + bt * Vp;
        float *p = probs + bt * Vp;
        float maxval = -FLT_MAX, sum = 0.0f;
        for (int i = 0; i < V; i++) if (l[i] > maxval) maxval = l[i];
        for (int i = 0; i < V; i++) {
            p[i] = expf(l[i] - maxval);
            sum += p[i];
        }
        float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (int i = 0; i < V; i++) p[i] *= inv;
        for (int i = V; i < Vp; i++) p[i] = 0.0f;
    }
}

void crossentropy_forward(float *losses, const float *probs, const int *targets,
                          int B, int T, int Vp) {
    for (size_t bt = 0; bt < (size_t)B * T; bt++) {
        float p = probs[bt * Vp + (size_t)targets[bt]];
        losses[bt] = -logf(p < LLM_LOSS_PROB_EPS ? LLM_LOSS_PROB_EPS : p);
    }
}

void crossentropy_softmax_backward(float *dlogits, const float *dlosses,
                                   const float *probs, const int *targets,
                                   int B, int T, int V, int Vp) {
    for (size_t bt = 0; bt < (size_t)B * T; bt++) {
        float *dl = dlogits + bt * Vp;
        const float *p = probs + bt * Vp;
        float dloss = dlosses[bt];
        int ix = targets[bt];
        for (int i = 0; i < V; i++) dl[i] += (p[i] - (i == ix ? 1.0f : 0.0f)) * dloss;
        for (int i = V; i < Vp; i++) dl[i] = 0.0f;
    }
}
