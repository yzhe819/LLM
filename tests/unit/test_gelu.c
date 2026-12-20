#include "unity.h"
#include "layers.h"
#include "test_helpers.h"

enum {
    NUM_GELU_SAMPLES   = 7,
    IDX_NEG_ASYMPTOTE  = 0,
    IDX_MINUS_ONE      = 2,
    IDX_ZERO           = 3,
    IDX_PLUS_ONE       = 4,
    IDX_PLUS_TWO       = 5,
    IDX_POS_ASYMPTOTE  = 6,
    INTERIOR_START_IDX = 1,
    INTERIOR_COUNT     = 5
};

static const float GELU_AT_MINUS_ONE = -0.158808f;
static const float GELU_AT_PLUS_ONE  = 0.841192f;
static const float GELU_AT_PLUS_TWO  = 1.954598f;
static const float GELU_POS_TAIL_VAL = 25.0f;
static const float ASYMPTOTE_TOL     = 1e-5f;
static const float REF_VALUE_TOL     = 1e-4f;
static const float ZERO_EXACT_TOL    = 1e-6f;
static const float GELU_GRAD_TOL     = 1e-3f;

typedef struct {
    float       *input;
    const float *grad_output;
    float        scratch_out[NUM_GELU_SAMPLES];
} GeluLossContext;

static float eval_gelu_loss(void *raw_context) {
    GeluLossContext *ctx = (GeluLossContext *)raw_context;
    gelu_forward(ctx->scratch_out, ctx->input, NUM_GELU_SAMPLES);
    return test_dot_product_loss(ctx->scratch_out, ctx->grad_output, NUM_GELU_SAMPLES);
}

static void test_gelu_forward_asymptotes_and_reference_values(void) {
    const float input[NUM_GELU_SAMPLES] = {
        -25.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 25.0f
    };
    float output[NUM_GELU_SAMPLES] = {0};

    gelu_forward(output, input, NUM_GELU_SAMPLES);
    TEST_ASSERT_FLOAT_WITHIN(ASYMPTOTE_TOL,  0.0f,              output[IDX_NEG_ASYMPTOTE]);
    TEST_ASSERT_FLOAT_WITHIN(REF_VALUE_TOL,  GELU_AT_MINUS_ONE, output[IDX_MINUS_ONE]);
    TEST_ASSERT_FLOAT_WITHIN(ZERO_EXACT_TOL, 0.0f,              output[IDX_ZERO]);
    TEST_ASSERT_FLOAT_WITHIN(REF_VALUE_TOL,  GELU_AT_PLUS_ONE,  output[IDX_PLUS_ONE]);
    TEST_ASSERT_FLOAT_WITHIN(REF_VALUE_TOL,  GELU_AT_PLUS_TWO,  output[IDX_PLUS_TWO]);
    TEST_ASSERT_FLOAT_WITHIN(REF_VALUE_TOL,  GELU_POS_TAIL_VAL, output[IDX_POS_ASYMPTOTE]);
}

static void test_gelu_backward_matches_central_finite_differences(void) {
    float input[NUM_GELU_SAMPLES] = {
        -25.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 25.0f
    };
    const float grad_output[NUM_GELU_SAMPLES] = {
        1.0f, -0.7f, 1.3f, 0.9f, -1.1f, 0.6f, 1.0f
    };
    float grad_input[NUM_GELU_SAMPLES] = {0};

    gelu_backward(grad_input, input, grad_output, NUM_GELU_SAMPLES);
    TEST_ASSERT_FLOAT_WITHIN(ASYMPTOTE_TOL, 0.0f, grad_input[IDX_NEG_ASYMPTOTE]);
    TEST_ASSERT_FLOAT_WITHIN(ASYMPTOTE_TOL, 1.0f, grad_input[IDX_POS_ASYMPTOTE]);

    GeluLossContext loss_ctx = {
        .input       = input,
        .grad_output = grad_output
    };
    test_verify_finite_diff_grad(eval_gelu_loss, &loss_ctx,
                                 input + INTERIOR_START_IDX,
                                 grad_input + INTERIOR_START_IDX,
                                 INTERIOR_COUNT, 1, TEST_GRAD_EPSILON, GELU_GRAD_TOL, 0.0f);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_gelu_forward_asymptotes_and_reference_values);
    RUN_TEST(test_gelu_backward_matches_central_finite_differences);
    return UNITY_END();
}
