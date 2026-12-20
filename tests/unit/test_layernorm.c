#include "unity.h"
#include "test_helpers.h"
#include "layers.h"

static void test_layernorm_forward_and_backward(void) {
    const float x[4] = {1.0f, 3.0f, 5.0f, 7.0f}, w0[4] = {2, 2, 2, 2}, b0[4] = {0.5f, -0.5f, 0.5f, -0.5f};
    float y[4], y2[4], m[1], r[1];
    layernorm_forward(y, m, r, x, w0, b0, 1, 1, 4);
    layernorm_forward(y2, NULL, NULL, x, w0, b0, 1, 1, 4);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 4.0f, m[0]);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 1.0f / sqrtf(5.0f + 1e-5f), r[0]);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(y, y2, 4, 1e-6f);

    const int B = 2, T = 2, C = 4, N = 16;
    float inp[16] = {0.5f, -1.2f, 2.3f, 0.1f, -0.4f, 0.9f, -1.5f, 1.8f,
                     1.1f, 0.3f, -0.7f, 2.0f, -2.1f, 0.4f, 0.8f, -0.2f};
    float w[4] = {1.2f, 0.8f, -0.5f, 1.5f}, b[4] = {0.1f, -0.2f, 0.3f, -0.4f};
    const float dout[16] = {0.3f, -0.7f, 0.5f, 1.1f, -0.2f, 0.4f, 0.9f, -0.6f,
                            0.8f, 0.1f, -0.3f, 0.2f, -0.5f, 0.7f, -0.9f, 0.6f};
    float out[16], mean[4], rstd[4], tmp[16], tm[4], tr[4];
    float dinp[16] = {0}, dw[4] = {0}, db[4] = {0};
    layernorm_forward(out, mean, rstd, inp, w, b, B, T, C);
    layernorm_backward(dinp, dw, db, dout, inp, w, mean, rstd, B, T, C);

    const float eps = 1e-3f;
    float *targets[3] = {inp, w, b};
    const float *grads[3] = {dinp, dw, db};
    int lens[3] = {N, C, C};
    for (int k = 0; k < 3; k++) {
        for (int i = 0; i < lens[k]; i++) {
            float orig = targets[k][i];
            targets[k][i] = orig + eps; layernorm_forward(tmp, tm, tr, inp, w, b, B, T, C);
            float lp = test_dot_loss(tmp, dout, N);
            targets[k][i] = orig - eps; layernorm_forward(tmp, tm, tr, inp, w, b, B, T, C);
            float lm = test_dot_loss(tmp, dout, N);
            targets[k][i] = orig;
            TEST_ASSERT_FLOAT_WITHIN(2e-3f, (lp - lm) / (2.0f * eps), grads[k][i]);
        }
    }
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_layernorm_forward_and_backward);
    return UNITY_END();
}
