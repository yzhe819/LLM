#include "unity.h"
#include "layers.h"

static void test_encoder_forward_and_backward(void) {
    const int   inp[4] = {0, 2, 2, 1};
    const float wte[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const float wpe[4] = {0.1f, 0.2f, 0.3f, 0.4f};
    float       out[8];

    encoder_forward(out, inp, wte, wpe, 2, 2, 2);
    const float expected_out[8] = {1.1f, 2.2f, 5.3f, 6.4f, 5.1f, 6.2f, 3.3f, 4.4f};
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected_out, out, 8, 1e-6f);

    const float dout[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    float       dwte[6] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
    float       dwpe[4] = {1.0f, 1.0f, 1.0f, 1.0f};

    encoder_backward(dwte, dwpe, dout, inp, 2, 2, 2);
    const float expected_wte[6] = {1.5f, 2.5f, 7.5f, 8.5f, 8.5f, 10.5f};
    const float expected_wpe[4] = {7.0f, 9.0f, 11.0f, 13.0f};
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected_wte, dwte, 6, 1e-6f);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected_wpe, dwpe, 4, 1e-6f);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_encoder_forward_and_backward);
    return UNITY_END();
}
