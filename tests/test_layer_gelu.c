#include "unity.h"
#include "layers.h"

#include <math.h>

/* Unit tests covering src/layer_gelu.c (forward, backward & extreme values) */

static void test_gelu_forward_known_and_extreme_values(void) {
    const float inp[6] = {-25.0f, -1.0f, 0.0f, 1.0f, 2.0f, 25.0f};
    float out[6];

    gelu_forward(out, inp, 6);

    TEST_ASSERT_FLOAT_WITHIN(1e-5f,  0.0f,      out[0]); /* saturates cleanly to 0 */
    TEST_ASSERT_FLOAT_WITHIN(1e-4f, -0.158808f, out[1]);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f,  0.0f,      out[2]);
    TEST_ASSERT_FLOAT_WITHIN(1e-4f,  0.841192f, out[3]);
    TEST_ASSERT_FLOAT_WITHIN(1e-4f,  1.954598f, out[4]);
    TEST_ASSERT_FLOAT_WITHIN(1e-4f, 25.0f,      out[5]); /* saturates cleanly to x */
}

static void test_gelu_backward_matches_finite_differences_and_no_overflow(void) {
    float inp[7]       = {-25.0f, -2.0f, -0.5f, 0.0f, 0.5f, 2.0f, 25.0f};
    const float dout[7] = {1.0f, -0.7f, 1.3f, 0.9f, -1.1f, 0.6f, 1.0f};
    float dinp[7]      = {0};

    gelu_backward(dinp, inp, dout, 7);

    /* Extreme values must never produce NaN/Inf (sech^2 = 1 - tanh^2 guard) */
    TEST_ASSERT_FLOAT_IS_FINITE(dinp[0]);
    TEST_ASSERT_FLOAT_IS_FINITE(dinp[6]);
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, 0.0f, dinp[0]);
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, 1.0f, dinp[6]);

    /* Finite-difference check on interior points */
    const float eps = 1e-3f;
    for (int i = 1; i <= 5; i++) {
        float x = inp[i];
        float xp = x + eps, xm = x - eps;
        float yp = 0.0f, ym = 0.0f;
        gelu_forward(&yp, &xp, 1);
        gelu_forward(&ym, &xm, 1);
        float num = ((yp - ym) / (2.0f * eps)) * dout[i];
        TEST_ASSERT_FLOAT_WITHIN(1e-3f, num, dinp[i]);
    }
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_gelu_forward_known_and_extreme_values);
    RUN_TEST(test_gelu_backward_matches_finite_differences_and_no_overflow);
    return UNITY_END();
}
