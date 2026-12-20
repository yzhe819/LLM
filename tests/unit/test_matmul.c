#include "unity.h"
#include "test_helpers.h"
#include "layers.h"

static void test_matmul_backend_and_forward_sizes(void) {
    const char *name = matmul_backend_name();
#if defined(USE_ACCELERATE)
    TEST_ASSERT_EQUAL_STRING("Apple Accelerate BLAS (cblas_sgemm)", name);
#elif defined(USE_OPENBLAS)
    TEST_ASSERT_EQUAL_STRING("OpenBLAS (cblas_sgemm)", name);
#else
    TEST_ASSERT_EQUAL_STRING("Pure C11 Reference", name);
#endif
    const float inp[6] = {1, 2, 3, 4, 5, 6}, w[6] = {1, 0, -1, 0.5f, 1, 0.5f}, b[2] = {10, -5};
    float out[4];
    matmul_forward(out, inp, w, NULL, 1, 2, 3, 2);
    const float exp_nb[4] = {-2, 4, -2, 10}, exp_b[4] = {8, -1, 8, 5};
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(exp_nb, out, 4, 1e-5f);
    matmul_forward(out, inp, w, b, 1, 2, 3, 2);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(exp_b, out, 4, 1e-5f);

    /* Exercise M=1 (sgemv fast path), M=8 (full tile), M=11 (tile + remainder) */
    const int ms[3] = {1, 8, 11}, C = 5, OC = 4;
    float wm[20], bm[4];
    for (int i = 0; i < 20; i++) wm[i] = 0.1f * (float)((i % 7) - 3);
    for (int o = 0; o < 4; o++)  bm[o] = 0.25f * (float)(o - 1);
    for (int s = 0; s < 3; s++) {
        int M = ms[s]; float x[55], y[44], ref[44];
        for (int i = 0; i < M * C; i++) x[i] = 0.2f * (float)((i % 9) - 4);
        matmul_forward(y, x, wm, bm, 1, M, C, OC);
        for (int m = 0; m < M; m++)
            for (int o = 0; o < OC; o++) {
                float acc = bm[o];
                for (int i = 0; i < C; i++) acc += x[m * C + i] * wm[o * C + i];
                ref[m * OC + o] = acc;
            }
        TEST_ASSERT_EQUAL_FLOAT_ARRAY(ref, y, (size_t)(M * OC), 1e-5f);
    }
}

static void test_matmul_backward_matches_finite_differences(void) {
    const int B = 2, T = 2, C = 3, OC = 4, OUT_N = 16;
    float inp[12] = {0.2f, -0.5f, 1.1f, -0.8f, 0.3f, 0.7f, 1.4f, 0.1f, -0.6f, 0.5f, -0.9f, 0.4f};
    float w[12]   = {0.5f, -0.3f, 0.2f, -0.4f, 0.7f, 0.1f, 0.8f, 0.2f, -0.6f, -0.1f, -0.5f, 0.9f};
    float b[4]    = {0.1f, -0.2f, 0.3f, -0.4f};
    const float dout[16] = {0.4f, -0.2f, 0.7f, -0.1f, -0.5f, 0.8f, 0.2f, 0.6f,
                            0.3f, 0.9f, -0.4f, 0.5f, -0.7f, 0.1f, 0.6f, -0.8f};
    float dinp[12] = {0}, dw[12] = {0}, db[4] = {0}, tmp[16];
    matmul_backward(dinp, dw, db, dout, inp, w, B, T, C, OC);

    const float eps = 1e-3f;
    float *targets[3] = {inp, w, b};
    const float *grads[3] = {dinp, dw, db};
    int lens[3] = {12, 12, 4};
    for (int k = 0; k < 3; k++) {
        for (int i = 0; i < lens[k]; i++) {
            float orig = targets[k][i];
            targets[k][i] = orig + eps; matmul_forward(tmp, inp, w, b, B, T, C, OC);
            float lp = test_dot_loss(tmp, dout, OUT_N);
            targets[k][i] = orig - eps; matmul_forward(tmp, inp, w, b, B, T, C, OC);
            float lm = test_dot_loss(tmp, dout, OUT_N);
            targets[k][i] = orig;
            TEST_ASSERT_FLOAT_WITHIN(2e-3f, (lp - lm) / (2.0f * eps), grads[k][i]);
        }
    }
    float dinp2[12] = {0}, dw2[12] = {0};
    matmul_backward(dinp2, dw2, NULL, dout, inp, w, B, T, C, OC);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(dinp, dinp2, 12, 1e-6f);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(dw, dw2, 12, 1e-6f);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_matmul_backend_and_forward_sizes);
    RUN_TEST(test_matmul_backward_matches_finite_differences);
    return UNITY_END();
}
