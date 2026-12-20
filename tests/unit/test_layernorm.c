#include "unity.h"
#include "test_helpers.h"
#include "layers.h"

static void test_layernorm_forward_and_backward(void) {
    const float x[4]  = {1.0f, 3.0f, 5.0f, 7.0f};
    const float w0[4] = {2.0f, 2.0f, 2.0f, 2.0f};
    const float b0[4] = {0.5f, -0.5f, 0.5f, -0.5f};
    float y[4];
    float y2[4];
    float mean0[1];
    float rstd0[1];

    layernorm_forward(y, mean0, rstd0, x, w0, b0, 1, 1, 4);
    layernorm_forward(y2, NULL, NULL, x, w0, b0, 1, 1, 4);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 4.0f, mean0[0]);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 1.0f / sqrtf(5.0f + 1e-5f), rstd0[0]);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(y, y2, 4, 1e-6f);

    const int B = 2;
    const int T = 2;
    const int C = 4;
    const int N = B * T * C;

    float inp[16] = {
        0.5f, -1.2f, 2.3f, 0.1f, -0.4f, 0.9f, -1.5f, 1.8f,
        1.1f,  0.3f, -0.7f, 2.0f, -2.1f, 0.4f,  0.8f, -0.2f
    };
    float w[4] = {1.2f, 0.8f, -0.5f, 1.5f};
    float b[4] = {0.1f, -0.2f, 0.3f, -0.4f};
    const float dout[16] = {
        0.3f, -0.7f,  0.5f, 1.1f, -0.2f, 0.4f,  0.9f, -0.6f,
        0.8f,  0.1f, -0.3f, 0.2f, -0.5f, 0.7f, -0.9f,  0.6f
    };

    float out[16];
    float mean[4];
    float rstd[4];
    float tmp[16];
    float tmp_mean[4];
    float tmp_rstd[4];
    float dinp[16] = {0};
    float dw[4]    = {0};
    float db[4]    = {0};

    layernorm_forward(out, mean, rstd, inp, w, b, B, T, C);
    layernorm_backward(dinp, dw, db, dout, inp, w, mean, rstd, B, T, C);

    const float  eps        = 1e-3f;
    float       *targets[3] = {inp, w, b};
    const float *grads[3]   = {dinp, dw, db};
    const int    lens[3]    = {N, C, C};

    for (int k = 0; k < 3; k++) {
        for (int i = 0; i < lens[k]; i++) {
            float orig = targets[k][i];

            targets[k][i] = orig + eps;
            layernorm_forward(tmp, tmp_mean, tmp_rstd, inp, w, b, B, T, C);
            float loss_plus = test_dot_loss(tmp, dout, N);

            targets[k][i] = orig - eps;
            layernorm_forward(tmp, tmp_mean, tmp_rstd, inp, w, b, B, T, C);
            float loss_minus = test_dot_loss(tmp, dout, N);

            targets[k][i] = orig;
            float numeric_grad = (loss_plus - loss_minus) / (2.0f * eps);
            TEST_ASSERT_FLOAT_WITHIN(2e-3f, numeric_grad, grads[k][i]);
        }
    }
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_layernorm_forward_and_backward);
    return UNITY_END();
}
