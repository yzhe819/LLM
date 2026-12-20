#include "unity.h"
#include "layers.h"

static void test_gelu_forward_and_backward(void) {
    const float inp[7] = {-25.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 25.0f};
    const float dout[7] = {1.0f, -0.7f, 1.3f, 0.9f, -1.1f, 0.6f, 1.0f};
    float out[7], dinp[7] = {0};
    gelu_forward(out, inp, 7);
    TEST_ASSERT_FLOAT_WITHIN(1e-5f,  0.0f,      out[0]);
    TEST_ASSERT_FLOAT_WITHIN(1e-4f, -0.158808f, out[2]);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f,  0.0f,      out[3]);
    TEST_ASSERT_FLOAT_WITHIN(1e-4f,  0.841192f, out[4]);
    TEST_ASSERT_FLOAT_WITHIN(1e-4f,  1.954598f, out[5]);
    TEST_ASSERT_FLOAT_WITHIN(1e-4f, 25.0f,      out[6]);

    gelu_backward(dinp, inp, dout, 7);
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, 0.0f, dinp[0]);
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, 1.0f, dinp[6]);
    const float eps = 1e-3f;
    for (int i = 1; i <= 5; i++) {
        float xp = inp[i] + eps, xm = inp[i] - eps, yp = 0.0f, ym = 0.0f;
        gelu_forward(&yp, &xp, 1); gelu_forward(&ym, &xm, 1);
        TEST_ASSERT_FLOAT_WITHIN(1e-3f, ((yp - ym) / (2.0f * eps)) * dout[i], dinp[i]);
    }
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_gelu_forward_and_backward);
    return UNITY_END();
}
