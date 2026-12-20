#include "unity.h"
#include "layers.h"

static void test_residual_forward_and_backward(void) {
    const float a[4]     = {1.0f, -2.5f, 3.25f, 0.0f};
    const float b[4]     = {0.5f,  2.5f, -1.25f, 4.0f};
    const float exp_f[4] = {1.5f,  0.0f,  2.0f,  4.0f};
    float       out[4];

    residual_forward(out, a, b, 4);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(exp_f, out, 4, 1e-6f);

    const float dout[4]  = {0.2f, -0.4f, 0.6f, -0.8f};
    float       d1[4]    = {1.0f, 1.0f, 1.0f, 1.0f};
    float       d2[4]    = {-2.0f, 0.0f, 2.0f, 4.0f};
    const float exp_1[4] = {1.2f,  0.6f, 1.6f, 0.2f};
    const float exp_2[4] = {-1.8f, -0.4f, 2.6f, 3.2f};

    residual_backward(d1, d2, dout, 4);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(exp_1, d1, 4, 1e-6f);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(exp_2, d2, 4, 1e-6f);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_residual_forward_and_backward);
    return UNITY_END();
}
