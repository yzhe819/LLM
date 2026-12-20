#include "unity.h"
#include "layers.h"

#include <math.h>

/* Unit tests covering src/nn/cross_entropy.c (softmax, crossentropy & fused backward) */

static void test_softmax_forward_stability_and_padding(void) {
    /* B=1, T=1, V=3, Vp=5 — padded slots [3, 4] have huge junk logits that must be ignored */
    const float logits[5] = {1000.0f, 1001.0f, 1002.0f, 99999.0f, -99999.0f};
    float probs[5];

    softmax_forward(probs, logits, 1, 1, 3, 5);

    float sum = probs[0] + probs[1] + probs[2];
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 1.0f, sum);
    TEST_ASSERT_GREATER_THAN(probs[0], probs[1]);
    TEST_ASSERT_GREATER_THAN(probs[1], probs[2]);
    /* Padded slots MUST be strictly zero */
    TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, probs[3]);
    TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, probs[4]);
}

static void test_crossentropy_forward_exact_and_underflow_guard(void) {
    /* B=1, T=2, Vp=4 */
    const float probs[8] = {
        0.2f, 0.5f, 0.3f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f  /* target=0 has p=0 -> must clamp cleanly, no Inf */
    };
    const int targets[2] = {1, 0};
    float losses[2];

    crossentropy_forward(losses, probs, targets, 1, 2, 4);

    TEST_ASSERT_FLOAT_WITHIN(1e-6f, -logf(0.5f), losses[0]);
    TEST_ASSERT_FLOAT_IS_FINITE(losses[1]);
    TEST_ASSERT_GREATER_THAN(50.0f, losses[1]);
}

static void test_crossentropy_softmax_backward_matches_finite_differences(void) {
    const int B = 1, T = 2, V = 4, Vp = 6;
    float logits[12] = {
        0.5f, -1.0f, 2.0f, 0.1f,  9.9f, -9.9f,
        -0.3f, 0.8f, -0.2f, 1.5f, 8.8f, -8.8f
    };
    const int targets[2] = {2, 0};
    const float dlosses[2] = {0.5f, 0.5f};

    float probs[12], losses[2], dlogits[12] = {0};
    softmax_forward(probs, logits, B, T, V, Vp);
    crossentropy_forward(losses, probs, targets, B, T, Vp);
    crossentropy_softmax_backward(dlogits, dlosses, probs, targets, B, T, V, Vp);

    /* Padded vocab gradient slots must be strictly zero */
    for (int t = 0; t < T; t++) {
        for (int i = V; i < Vp; i++) {
            TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, dlogits[t * Vp + i]);
        }
    }

    /* Finite-difference check over real vocab logits [0, V) */
    const float eps = 1e-3f;
    float tmp_p[12], tmp_l[2];
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < V; i++) {
            int idx = t * Vp + i;
            float orig = logits[idx];

            logits[idx] = orig + eps;
            softmax_forward(tmp_p, logits, B, T, V, Vp);
            crossentropy_forward(tmp_l, tmp_p, targets, B, T, Vp);
            float lp = dlosses[0] * tmp_l[0] + dlosses[1] * tmp_l[1];

            logits[idx] = orig - eps;
            softmax_forward(tmp_p, logits, B, T, V, Vp);
            crossentropy_forward(tmp_l, tmp_p, targets, B, T, Vp);
            float lm = dlosses[0] * tmp_l[0] + dlosses[1] * tmp_l[1];

            logits[idx] = orig;
            TEST_ASSERT_FLOAT_WITHIN(2e-3f, (lp - lm) / (2.0f * eps), dlogits[idx]);
        }
    }
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_softmax_forward_stability_and_padding);
    RUN_TEST(test_crossentropy_forward_exact_and_underflow_guard);
    RUN_TEST(test_crossentropy_softmax_backward_matches_finite_differences);
    return UNITY_END();
}
