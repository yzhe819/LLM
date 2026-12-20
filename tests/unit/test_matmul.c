#include "unity.h"
#include "layers.h"

#include <string.h>

/* Unit tests covering src/nn/matmul.c (backend_name, forward, backward) */

static float dot_loss(const float *out, const float *dout, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += out[i] * dout[i];
    return s;
}

static void test_matmul_backend_name_matches_build_mode(void) {
    const char *name = matmul_backend_name();
    TEST_ASSERT_NOT_NULL(name);
#if defined(USE_ACCELERATE)
    TEST_ASSERT_EQUAL_STRING("Apple Accelerate BLAS (cblas_sgemm)", name);
#elif defined(USE_OPENBLAS)
    TEST_ASSERT_EQUAL_STRING("OpenBLAS (cblas_sgemm)", name);
#else
    TEST_ASSERT_EQUAL_STRING("Pure C11 Reference", name);
#endif
}

static void test_matmul_forward_with_and_without_bias(void) {
    /* M = B*T = 2, C = 3, OC = 2 */
    const float inp[6]    = {1.0f, 2.0f, 3.0f,   4.0f, 5.0f, 6.0f};
    const float weight[6] = {1.0f, 0.0f, -1.0f,  0.5f, 1.0f, 0.5f}; /* (OC=2, C=3) */
    const float bias[2]   = {10.0f, -5.0f};
    float out[4];

    /* Without bias */
    matmul_forward(out, inp, weight, NULL, 1, 2, 3, 2);
    const float exp_nobias[4] = {-2.0f, 4.0f,  -2.0f, 10.0f};
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(exp_nobias, out, 4, 1e-5f);

    /* With bias */
    matmul_forward(out, inp, weight, bias, 1, 2, 3, 2);
    const float exp_bias[4] = {8.0f, -1.0f,  8.0f, 5.0f};
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(exp_bias, out, 4, 1e-5f);
}

static void test_matmul_backward_matches_finite_differences(void) {
    const int B = 2, T = 2, C = 3, OC = 4;
    const int IN_N = B * T * C;
    const int OUT_N = B * T * OC;

    float inp[12] = {
        0.2f, -0.5f, 1.1f,   -0.8f, 0.3f, 0.7f,
        1.4f,  0.1f, -0.6f,   0.5f, -0.9f, 0.4f
    };
    float weight[12] = {
        0.5f, -0.3f, 0.2f,
        -0.4f, 0.7f, 0.1f,
        0.8f,  0.2f, -0.6f,
        -0.1f, -0.5f, 0.9f
    };
    float bias[4] = {0.1f, -0.2f, 0.3f, -0.4f};
    const float dout[16] = {
        0.4f, -0.2f, 0.7f, -0.1f,   -0.5f, 0.8f, 0.2f, 0.6f,
        0.3f,  0.9f, -0.4f, 0.5f,   -0.7f, 0.1f, 0.6f, -0.8f
    };

    float dinp[12] = {0}, dweight[12] = {0}, dbias[4] = {0};
    matmul_backward(dinp, dweight, dbias, dout, inp, weight, B, T, C, OC);

    const float eps = 1e-3f;
    float tmp[16];

    for (int i = 0; i < IN_N; i++) {
        float orig = inp[i];
        inp[i] = orig + eps;
        matmul_forward(tmp, inp, weight, bias, B, T, C, OC);
        float lp = dot_loss(tmp, dout, OUT_N);
        inp[i] = orig - eps;
        matmul_forward(tmp, inp, weight, bias, B, T, C, OC);
        float lm = dot_loss(tmp, dout, OUT_N);
        inp[i] = orig;
        TEST_ASSERT_FLOAT_WITHIN(2e-3f, (lp - lm) / (2.0f * eps), dinp[i]);
    }

    for (int i = 0; i < OC * C; i++) {
        float orig = weight[i];
        weight[i] = orig + eps;
        matmul_forward(tmp, inp, weight, bias, B, T, C, OC);
        float lp = dot_loss(tmp, dout, OUT_N);
        weight[i] = orig - eps;
        matmul_forward(tmp, inp, weight, bias, B, T, C, OC);
        float lm = dot_loss(tmp, dout, OUT_N);
        weight[i] = orig;
        TEST_ASSERT_FLOAT_WITHIN(2e-3f, (lp - lm) / (2.0f * eps), dweight[i]);
    }

    for (int i = 0; i < OC; i++) {
        float orig = bias[i];
        bias[i] = orig + eps;
        matmul_forward(tmp, inp, weight, bias, B, T, C, OC);
        float lp = dot_loss(tmp, dout, OUT_N);
        bias[i] = orig - eps;
        matmul_forward(tmp, inp, weight, bias, B, T, C, OC);
        float lm = dot_loss(tmp, dout, OUT_N);
        bias[i] = orig;
        TEST_ASSERT_FLOAT_WITHIN(2e-3f, (lp - lm) / (2.0f * eps), dbias[i]);
    }

    /* Also verify dbias == NULL works and accumulates dinp/dweight */
    float dinp2[12] = {0}, dweight2[12] = {0};
    matmul_backward(dinp2, dweight2, NULL, dout, inp, weight, B, T, C, OC);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(dinp, dinp2, 12, 1e-6f);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(dweight, dweight2, 12, 1e-6f);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_matmul_backend_name_matches_build_mode);
    RUN_TEST(test_matmul_forward_with_and_without_bias);
    RUN_TEST(test_matmul_backward_matches_finite_differences);
    return UNITY_END();
}
