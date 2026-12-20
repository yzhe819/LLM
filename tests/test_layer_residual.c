#include "unity.h"
#include "layers.h"

/* Unit tests covering src/layer_residual.c */

static void test_residual_forward_elementwise_sum(void) {
    const float a[4] = {1.0f, -2.5f, 3.25f, 0.0f};
    const float b[4] = {0.5f,  2.5f, -1.25f, 4.0f};
    float out[4];

    residual_forward(out, a, b, 4);

    const float expected[4] = {1.5f, 0.0f, 2.0f, 4.0f};
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected, out, 4, 1e-6f);
}

static void test_residual_backward_accumulates_both_branches(void) {
    const float dout[4] = {0.2f, -0.4f, 0.6f, -0.8f};
    float dinp1[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float dinp2[4] = {-2.0f, 0.0f, 2.0f, 4.0f};

    residual_backward(dinp1, dinp2, dout, 4);

    const float exp1[4] = {1.2f, 0.6f, 1.6f, 0.2f};
    const float exp2[4] = {-1.8f, -0.4f, 2.6f, 3.2f};
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(exp1, dinp1, 4, 1e-6f);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(exp2, dinp2, 4, 1e-6f);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_residual_forward_elementwise_sum);
    RUN_TEST(test_residual_backward_accumulates_both_branches);
    return UNITY_END();
}
