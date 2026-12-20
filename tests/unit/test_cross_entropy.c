#include "unity.h"
#include "layers.h"

static void test_softmax_and_crossentropy_forward(void) {
    const float logits[5] = {1000.0f, 1001.0f, 1002.0f, 99999.0f, -99999.0f};
    float       probs[5];

    softmax_forward(probs, logits, 1, 1, 3, 5);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 1.0f, probs[0] + probs[1] + probs[2]);
    TEST_ASSERT_GREATER_THAN(probs[0], probs[1]);
    TEST_ASSERT_GREATER_THAN(probs[1], probs[2]);
    TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, probs[3]);
    TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, probs[4]);

    const float p[8]   = {0.2f, 0.5f, 0.3f, 0.0f,  0.0f, 1.0f, 0.0f, 0.0f};
    const int   tgt[2] = {1, 0};
    float       losses[2];

    crossentropy_forward(losses, p, tgt, 1, 2, 4);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, -logf(0.5f), losses[0]);
    TEST_ASSERT_FLOAT_IS_FINITE(losses[1]);
    TEST_ASSERT_GREATER_THAN(50.0f, losses[1]);
}

static void test_crossentropy_softmax_backward_matches_finite_differences(void) {
    const int B  = 1;
    const int T  = 2;
    const int V  = 4;
    const int Vp = 6;

    float logits[12] = {
        0.5f, -1.0f, 2.0f, 0.1f, 9.9f, -9.9f,
        -0.3f, 0.8f, -0.2f, 1.5f, 8.8f, -8.8f
    };
    const int   tgt[2]      = {2, 0};
    const float dlosses[2]  = {0.5f, 0.5f};
    float       probs[12];
    float       losses[2];
    float       dlogits[12] = {0};
    float       tmp_probs[12];
    float       tmp_losses[2];

    softmax_forward(probs, logits, B, T, V, Vp);
    crossentropy_forward(losses, probs, tgt, B, T, Vp);
    crossentropy_softmax_backward(dlogits, dlosses, probs, tgt, B, T, V, Vp);

    /* Padded columns [V..Vp) must receive zero gradient. */
    for (int t = 0; t < T; t++) {
        for (int i = V; i < Vp; i++) {
            TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, dlogits[t * Vp + i]);
        }
    }

    const float eps = 1e-3f;
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < V; i++) {
            int   idx  = t * Vp + i;
            float orig = logits[idx];

            logits[idx] = orig + eps;
            softmax_forward(tmp_probs, logits, B, T, V, Vp);
            crossentropy_forward(tmp_losses, tmp_probs, tgt, B, T, Vp);
            float loss_plus = dlosses[0] * tmp_losses[0] + dlosses[1] * tmp_losses[1];

            logits[idx] = orig - eps;
            softmax_forward(tmp_probs, logits, B, T, V, Vp);
            crossentropy_forward(tmp_losses, tmp_probs, tgt, B, T, Vp);
            float loss_minus = dlosses[0] * tmp_losses[0] + dlosses[1] * tmp_losses[1];

            logits[idx] = orig;
            float numeric_grad = (loss_plus - loss_minus) / (2.0f * eps);
            TEST_ASSERT_FLOAT_WITHIN(2e-3f, numeric_grad, dlogits[idx]);
        }
    }
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_softmax_and_crossentropy_forward);
    RUN_TEST(test_crossentropy_softmax_backward_matches_finite_differences);
    return UNITY_END();
}
