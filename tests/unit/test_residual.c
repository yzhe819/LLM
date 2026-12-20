#include "unity.h"
#include "layers.h"
#include "test_helpers.h"

#include <stdlib.h>

enum {
    RESIDUAL_VEC_LEN   = 4,
    PARALLEL_ELEM_LEN  = LLM_PARALLEL_MIN_CHUNKS * LLM_PARALLEL_MIN_ELEMENTS
};

static const float EXACT_ARRAY_TOL = 1e-6f;

typedef struct {
    float       *input_a;
    float       *input_b;
    const float *grad_output;
    float        scratch_out[RESIDUAL_VEC_LEN];
} ResidualLossContext;

static float eval_residual_loss(void *raw_context) {
    ResidualLossContext *ctx = (ResidualLossContext *)raw_context;
    residual_forward(ctx->scratch_out, ctx->input_a, ctx->input_b, RESIDUAL_VEC_LEN);
    return test_dot_product_loss(ctx->scratch_out, ctx->grad_output, RESIDUAL_VEC_LEN);
}

static void test_residual_forward_addition_aliasing_and_parallel_sweep(void) {
    const float input_a[RESIDUAL_VEC_LEN]      = {1.0f, -2.5f, 3.25f, 0.0f};
    const float input_b[RESIDUAL_VEC_LEN]      = {0.5f,  2.5f, -1.25f, 4.0f};
    const float expected_sum[RESIDUAL_VEC_LEN] = {1.5f,  0.0f,  2.0f,  4.0f};
    float       output[RESIDUAL_VEC_LEN]       = {0};

    residual_forward(output, input_a, input_b, RESIDUAL_VEC_LEN);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected_sum, output, RESIDUAL_VEC_LEN, EXACT_ARRAY_TOL);

    /* Verify documented in-place aliasing (output == input_a) works identically. */
    float aliased[RESIDUAL_VEC_LEN] = {0};
    memcpy(aliased, input_a, sizeof(aliased));
    residual_forward(aliased, aliased, input_b, RESIDUAL_VEC_LEN);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected_sum, aliased, RESIDUAL_VEC_LEN, EXACT_ARRAY_TOL);

    /* Exercise parallel element threshold across worker pool. */
    float *large_a   = (float *)MALLOC_CHECK(PARALLEL_ELEM_LEN * sizeof(float));
    float *large_b   = (float *)MALLOC_CHECK(PARALLEL_ELEM_LEN * sizeof(float));
    float *large_out = (float *)MALLOC_CHECK(PARALLEL_ELEM_LEN * sizeof(float));
    for (size_t idx = 0; idx < PARALLEL_ELEM_LEN; idx++) {
        large_a[idx] = (float)idx;
        large_b[idx] = -(float)idx + 1.0f;
    }
    residual_forward(large_out, large_a, large_b, PARALLEL_ELEM_LEN);
    for (size_t idx = 0; idx < PARALLEL_ELEM_LEN; idx++) {
        TEST_ASSERT_FLOAT_WITHIN(EXACT_ARRAY_TOL, 1.0f, large_out[idx]);
    }
    free(large_a);
    free(large_b);
    free(large_out);
}

static void test_residual_backward_accumulates_and_matches_finite_differences(void) {
    const float grad_output[RESIDUAL_VEC_LEN]     = {0.2f, -0.4f, 0.6f, -0.8f};
    float       accum_grad_a[RESIDUAL_VEC_LEN]    = {1.0f, 1.0f, 1.0f, 1.0f};
    float       accum_grad_b[RESIDUAL_VEC_LEN]    = {-2.0f, 0.0f, 2.0f, 4.0f};
    const float expected_grad_a[RESIDUAL_VEC_LEN] = {1.2f,  0.6f, 1.6f, 0.2f};
    const float expected_grad_b[RESIDUAL_VEC_LEN] = {-1.8f, -0.4f, 2.6f, 3.2f};

    residual_backward(accum_grad_a, accum_grad_b, grad_output, RESIDUAL_VEC_LEN);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected_grad_a, accum_grad_a, RESIDUAL_VEC_LEN, EXACT_ARRAY_TOL);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected_grad_b, accum_grad_b, RESIDUAL_VEC_LEN, EXACT_ARRAY_TOL);

    float input_a[RESIDUAL_VEC_LEN]      = {1.0f, -2.5f, 3.25f, 0.0f};
    float input_b[RESIDUAL_VEC_LEN]      = {0.5f,  2.5f, -1.25f, 4.0f};
    float zero_grad_a[RESIDUAL_VEC_LEN]  = {0};
    float zero_grad_b[RESIDUAL_VEC_LEN]  = {0};
    residual_backward(zero_grad_a, zero_grad_b, grad_output, RESIDUAL_VEC_LEN);

    ResidualLossContext loss_ctx = {
        .input_a     = input_a,
        .input_b     = input_b,
        .grad_output = grad_output
    };
    test_verify_finite_diff_grad(eval_residual_loss, &loss_ctx, input_a, zero_grad_a,
                                 RESIDUAL_VEC_LEN, 1, TEST_GRAD_EPSILON, TEST_GRAD_ABS_TOL, 0.0f);
    test_verify_finite_diff_grad(eval_residual_loss, &loss_ctx, input_b, zero_grad_b,
                                 RESIDUAL_VEC_LEN, 1, TEST_GRAD_EPSILON, TEST_GRAD_ABS_TOL, 0.0f);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_residual_forward_addition_aliasing_and_parallel_sweep);
    RUN_TEST(test_residual_backward_accumulates_and_matches_finite_differences);
    return UNITY_END();
}
