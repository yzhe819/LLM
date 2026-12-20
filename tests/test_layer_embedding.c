#include "unity.h"
#include "layers.h"

#include <string.h>

/* Unit tests covering src/layer_embedding.c (encoder_forward & encoder_backward) */

static void test_encoder_forward_exact(void) {
    /* B=2, T=2, V=3, C=2 */
    const int inp[4] = {0, 2,  2, 1};
    const float wte[6] = {
        1.0f, 2.0f,   /* token 0 */
        3.0f, 4.0f,   /* token 1 */
        5.0f, 6.0f    /* token 2 */
    };
    const float wpe[4] = {
        0.1f, 0.2f,   /* pos 0 */
        0.3f, 0.4f    /* pos 1 */
    };
    float out[8];

    encoder_forward(out, inp, wte, wpe, 2, 2, 2);

    const float expected[8] = {
        1.1f, 2.2f,   /* b=0, t=0: tok 0 + pos 0 */
        5.3f, 6.4f,   /* b=0, t=1: tok 2 + pos 1 */
        5.1f, 6.2f,   /* b=1, t=0: tok 2 + pos 0 */
        3.3f, 4.4f    /* b=1, t=1: tok 1 + pos 1 */
    };
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected, out, 8, 1e-6f);
}

static void test_encoder_backward_accumulates_shared_tokens_and_positions(void) {
    /* Token 2 appears twice; pos 0 and pos 1 each appear twice across batches */
    const int inp[4] = {0, 2,  2, 1};
    const float dout[8] = {
        1.0f,  2.0f,   /* b=0, t=0 (tok 0, pos 0) */
        3.0f,  4.0f,   /* b=0, t=1 (tok 2, pos 1) */
        5.0f,  6.0f,   /* b=1, t=0 (tok 2, pos 0) */
        7.0f,  8.0f    /* b=1, t=1 (tok 1, pos 1) */
    };
    float dwte[6];
    float dwpe[4];
    /* Pre-seed with non-zero values to verify `+=` accumulation */
    for (int i = 0; i < 6; i++) dwte[i] = 0.5f;
    for (int i = 0; i < 4; i++) dwpe[i] = 1.0f;

    encoder_backward(dwte, dwpe, dout, inp, 2, 2, 2);

    const float exp_dwte[6] = {
        0.5f + 1.0f,        0.5f + 2.0f,        /* tok 0 */
        0.5f + 7.0f,        0.5f + 8.0f,        /* tok 1 */
        0.5f + 3.0f + 5.0f, 0.5f + 4.0f + 6.0f  /* tok 2 (appeared twice!) */
    };
    const float exp_dwpe[4] = {
        1.0f + 1.0f + 5.0f, 1.0f + 2.0f + 6.0f, /* pos 0 */
        1.0f + 3.0f + 7.0f, 1.0f + 4.0f + 8.0f  /* pos 1 */
    };
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(exp_dwte, dwte, 6, 1e-6f);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(exp_dwpe, dwpe, 4, 1e-6f);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_encoder_forward_exact);
    RUN_TEST(test_encoder_backward_accumulates_shared_tokens_and_positions);
    return UNITY_END();
}
