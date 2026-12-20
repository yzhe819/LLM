#include "unity.h"
#include "layers.h"
#include "utils.h"

#include <stdlib.h>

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

    /* Fused logits forward & backward must match standalone softmax + cross-entropy. */
    float fused_losses[2];
    float fused_dlogits[12];
    for (int i = 0; i < 12; i++) {
        fused_dlogits[i] = 999.0f; /* Verify fused backward overwrites cleanly */
    }
    crossentropy_logits_forward(fused_losses, logits, tgt, B, T, V, Vp);
    crossentropy_logits_backward(fused_dlogits, dlosses, logits, tgt, B, T, V, Vp);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(losses, fused_losses, 2, 1e-5f);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(dlogits, fused_dlogits, 12, 1e-5f);

    /* Padded columns [V..Vp) must receive zero gradient. */
    for (int t = 0; t < T; t++) {
        for (int i = V; i < Vp; i++) {
            TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, dlogits[t * Vp + i]);
            TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, fused_dlogits[t * Vp + i]);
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

static void test_fused_crossentropy_large_parallel_vocab(void) {
    const int B  = 4;
    const int T  = 16;
    const int V  = 520;
    const int Vp = 576;
    size_t bt = (size_t)B * (size_t)T;

    float *logits  = MALLOC_CHECK(bt * (size_t)Vp * sizeof(float));
    float *probs   = MALLOC_CHECK(bt * (size_t)Vp * sizeof(float));
    float *dlog1   = CALLOC_CHECK(bt * (size_t)Vp, sizeof(float));
    float *dlog2   = MALLOC_CHECK(bt * (size_t)Vp * sizeof(float));
    float *loss1   = MALLOC_CHECK(bt * sizeof(float));
    float *loss2   = MALLOC_CHECK(bt * sizeof(float));
    float *dlosses = MALLOC_CHECK(bt * sizeof(float));
    int   *targets = MALLOC_CHECK(bt * sizeof(int));

    uint64_t rng = 4242ULL;
    for (size_t i = 0; i < bt * (size_t)Vp; i++) {
        logits[i] = llm_rand_normal(&rng);
    }
    for (size_t i = 0; i < bt; i++) {
        targets[i] = (int)(i * 17 % (size_t)V);
        dlosses[i] = 1.0f / (float)bt;
    }

    softmax_forward(probs, logits, B, T, V, Vp);
    crossentropy_forward(loss1, probs, targets, B, T, Vp);
    crossentropy_softmax_backward(dlog1, dlosses, probs, targets, B, T, V, Vp);

    crossentropy_logits_forward(loss2, logits, targets, B, T, V, Vp);
    crossentropy_logits_backward(dlog2, dlosses, logits, targets, B, T, V, Vp);

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(loss1, loss2, bt, 1e-4f);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(dlog1, dlog2, bt * (size_t)Vp, 1e-5f);

    free(logits);
    free(probs);
    free(dlog1);
    free(dlog2);
    free(loss1);
    free(loss2);
    free(dlosses);
    free(targets);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_softmax_and_crossentropy_forward);
    RUN_TEST(test_crossentropy_softmax_backward_matches_finite_differences);
    RUN_TEST(test_fused_crossentropy_large_parallel_vocab);
    return UNITY_END();
}
