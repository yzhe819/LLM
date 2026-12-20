#include "unity.h"
#include "layers.h"

#include <math.h>
#include <string.h>

/* Unit tests covering src/nn/layernorm.c (forward & backward finite-diff) */

static float dot_loss(const float *out, const float *dout, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += out[i] * dout[i];
    return s;
}

static void test_layernorm_forward_statistics_and_scale_shift(void) {
    /* B=1, T=1, C=4 */
    const float inp[4]    = {1.0f, 3.0f, 5.0f, 7.0f}; /* mean=4, var=5 */
    const float weight[4] = {2.0f, 2.0f, 2.0f, 2.0f};
    const float bias[4]   = {0.5f, -0.5f, 0.5f, -0.5f};
    float out[4], mean[1], rstd[1];

    layernorm_forward(out, mean, rstd, inp, weight, bias, 1, 1, 4);

    float exp_rstd = 1.0f / sqrtf(5.0f + 1e-5f);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 4.0f, mean[0]);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, exp_rstd, rstd[0]);

    for (int i = 0; i < 4; i++) {
        float expected = ((inp[i] - 4.0f) * exp_rstd) * weight[i] + bias[i];
        TEST_ASSERT_FLOAT_WITHIN(1e-5f, expected, out[i]);
    }

    /* Optional NULL mean/rstd (inference fast path) must produce identical output */
    float out_no_stats[4];
    layernorm_forward(out_no_stats, NULL, NULL, inp, weight, bias, 1, 1, 4);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(out, out_no_stats, 4, 1e-6f);
}

static void test_layernorm_backward_matches_finite_differences(void) {
    const int B = 2, T = 2, C = 4;
    const int N = B * T * C;

    float inp[16] = {
        0.5f, -1.2f, 2.3f, 0.1f,   -0.4f, 0.9f, -1.5f, 1.8f,
        1.1f,  0.3f, -0.7f, 2.0f,  -2.1f, 0.4f,  0.8f, -0.2f
    };
    float weight[4] = {1.2f, 0.8f, -0.5f, 1.5f};
    float bias[4]   = {0.1f, -0.2f, 0.3f, -0.4f};
    const float dout[16] = {
        0.3f, -0.7f, 0.5f, 1.1f,   -0.2f, 0.4f, 0.9f, -0.6f,
        0.8f,  0.1f, -0.3f, 0.2f,  -0.5f, 0.7f, -0.9f, 0.6f
    };

    float out[16], mean[4], rstd[4];
    float dinp[16] = {0}, dweight[4] = {0}, dbias[4] = {0};

    layernorm_forward(out, mean, rstd, inp, weight, bias, B, T, C);
    layernorm_backward(dinp, dweight, dbias, dout, inp, weight, mean, rstd, B, T, C);

    const float eps = 1e-3f;
    float tmp_out[16], tmp_m[4], tmp_r[4];

    /* Check dinp */
    for (int i = 0; i < N; i++) {
        float orig = inp[i];
        inp[i] = orig + eps;
        layernorm_forward(tmp_out, tmp_m, tmp_r, inp, weight, bias, B, T, C);
        float lp = dot_loss(tmp_out, dout, N);
        inp[i] = orig - eps;
        layernorm_forward(tmp_out, tmp_m, tmp_r, inp, weight, bias, B, T, C);
        float lm = dot_loss(tmp_out, dout, N);
        inp[i] = orig;
        TEST_ASSERT_FLOAT_WITHIN(2e-3f, (lp - lm) / (2.0f * eps), dinp[i]);
    }

    /* Check dweight & dbias */
    for (int i = 0; i < C; i++) {
        float orig_w = weight[i];
        weight[i] = orig_w + eps;
        layernorm_forward(tmp_out, tmp_m, tmp_r, inp, weight, bias, B, T, C);
        float lp = dot_loss(tmp_out, dout, N);
        weight[i] = orig_w - eps;
        layernorm_forward(tmp_out, tmp_m, tmp_r, inp, weight, bias, B, T, C);
        float lm = dot_loss(tmp_out, dout, N);
        weight[i] = orig_w;
        TEST_ASSERT_FLOAT_WITHIN(2e-3f, (lp - lm) / (2.0f * eps), dweight[i]);

        float orig_b = bias[i];
        bias[i] = orig_b + eps;
        layernorm_forward(tmp_out, tmp_m, tmp_r, inp, weight, bias, B, T, C);
        lp = dot_loss(tmp_out, dout, N);
        bias[i] = orig_b - eps;
        layernorm_forward(tmp_out, tmp_m, tmp_r, inp, weight, bias, B, T, C);
        lm = dot_loss(tmp_out, dout, N);
        bias[i] = orig_b;
        TEST_ASSERT_FLOAT_WITHIN(2e-3f, (lp - lm) / (2.0f * eps), dbias[i]);
    }
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_layernorm_forward_statistics_and_scale_shift);
    RUN_TEST(test_layernorm_backward_matches_finite_differences);
    return UNITY_END();
}
