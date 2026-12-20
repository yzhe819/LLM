#include "unity.h"
#include "layers.h"
#include "test_helpers.h"

enum {
    SMALL_SEQ_LEN      = 2,
    SMALL_IN_CHANNELS  = 3,
    SMALL_OUT_CHANNELS = 2,
    SMALL_IN_FLOATS    = SMALL_SEQ_LEN * SMALL_IN_CHANNELS,
    SMALL_WT_FLOATS    = SMALL_OUT_CHANNELS * SMALL_IN_CHANNELS,
    SMALL_OUT_FLOATS   = SMALL_SEQ_LEN * SMALL_OUT_CHANNELS,

    TILE_TAIL_EXTRA    = 3,
    TILE_MAX_ROWS      = LLM_MATMUL_TILE_ROWS + TILE_TAIL_EXTRA,
    TILE_IN_CHANNELS   = 5,
    TILE_OUT_CHANNELS  = 4,
    TILE_WT_FLOATS     = TILE_OUT_CHANNELS * TILE_IN_CHANNELS,
    TILE_MAX_IN_FLOATS = TILE_MAX_ROWS * TILE_IN_CHANNELS,
    TILE_MAX_OUT       = TILE_MAX_ROWS * TILE_OUT_CHANNELS,
    WEIGHT_MODULUS     = 7,
    WEIGHT_SHIFT       = 3,
    INPUT_MODULUS      = 9,
    INPUT_SHIFT        = 4,

    GRAD_BATCH_SIZE    = 2,
    GRAD_SEQ_LEN       = 2,
    GRAD_IN_CHANNELS   = 3,
    GRAD_OUT_CHANNELS  = 4,
    GRAD_IN_FLOATS     = GRAD_BATCH_SIZE * GRAD_SEQ_LEN * GRAD_IN_CHANNELS,
    GRAD_WT_FLOATS     = GRAD_OUT_CHANNELS * GRAD_IN_CHANNELS,
    GRAD_OUT_FLOATS    = GRAD_BATCH_SIZE * GRAD_SEQ_LEN * GRAD_OUT_CHANNELS
};

static const float WEIGHT_STEP_SCALE = 0.1f;
static const float BIAS_STEP_SCALE   = 0.25f;
static const float INPUT_STEP_SCALE  = 0.2f;
static const float FORWARD_TOL       = 1e-5f;
static const float EXACT_TOL         = 1e-6f;

typedef struct {
    float       *input;
    float       *weight;
    float       *bias;
    const float *grad_output;
    float        scratch_out[GRAD_OUT_FLOATS];
} MatmulLossContext;

static float eval_matmul_loss(void *raw_context) {
    MatmulLossContext *ctx = (MatmulLossContext *)raw_context;
    matmul_forward(ctx->scratch_out, ctx->input, ctx->weight, ctx->bias,
                   GRAD_BATCH_SIZE, GRAD_SEQ_LEN, GRAD_IN_CHANNELS, GRAD_OUT_CHANNELS);
    return test_dot_product_loss(ctx->scratch_out, ctx->grad_output, GRAD_OUT_FLOATS);
}

static void test_matmul_backend_name_and_optional_bias_forward(void) {
    const char *backend_name = matmul_backend_name();
#if defined(USE_ACCELERATE)
    TEST_ASSERT_EQUAL_STRING("Apple Accelerate BLAS (cblas_sgemm)", backend_name);
#elif defined(USE_OPENBLAS)
    TEST_ASSERT_EQUAL_STRING("OpenBLAS (cblas_sgemm)", backend_name);
#else
    TEST_ASSERT_EQUAL_STRING("Pure C11 Reference", backend_name);
#endif

    const float input[SMALL_IN_FLOATS]   = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const float weight[SMALL_WT_FLOATS]  = {1.0f, 0.0f, -1.0f, 0.5f, 1.0f, 0.5f};
    const float bias[SMALL_OUT_CHANNELS] = {10.0f, -5.0f};
    float       output[SMALL_OUT_FLOATS] = {0};

    matmul_forward(output, input, weight, NULL,
                   LLM_INFER_BATCH_ONE, SMALL_SEQ_LEN, SMALL_IN_CHANNELS, SMALL_OUT_CHANNELS);
    const float expected_no_bias[SMALL_OUT_FLOATS] = {-2.0f, 4.0f, -2.0f, 10.0f};
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected_no_bias, output, SMALL_OUT_FLOATS, FORWARD_TOL);

    matmul_forward(output, input, weight, bias,
                   LLM_INFER_BATCH_ONE, SMALL_SEQ_LEN, SMALL_IN_CHANNELS, SMALL_OUT_CHANNELS);
    const float expected_with_bias[SMALL_OUT_FLOATS] = {8.0f, -1.0f, 8.0f, 5.0f};
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected_with_bias, output, SMALL_OUT_FLOATS, FORWARD_TOL);
}

static void test_matmul_forward_across_single_row_full_tile_and_tail_shapes(void) {
    const int row_counts[] = {
        LLM_INFER_SEQ_ONE,
        LLM_MATMUL_TILE_ROWS,
        LLM_MATMUL_TILE_ROWS + TILE_TAIL_EXTRA
    };
    float weights[TILE_WT_FLOATS]   = {0};
    float bias[TILE_OUT_CHANNELS]   = {0};

    for (int idx = 0; idx < TILE_WT_FLOATS; idx++) {
        weights[idx] = WEIGHT_STEP_SCALE * (float)((idx % WEIGHT_MODULUS) - WEIGHT_SHIFT);
    }
    for (int col = 0; col < TILE_OUT_CHANNELS; col++) {
        bias[col] = BIAS_STEP_SCALE * (float)(col - 1);
    }

    for (size_t case_idx = 0; case_idx < TEST_ARRAY_LEN(row_counts); case_idx++) {
        int   num_rows                  = row_counts[case_idx];
        float input[TILE_MAX_IN_FLOATS] = {0};
        float output[TILE_MAX_OUT]      = {0};
        float reference[TILE_MAX_OUT]   = {0};

        for (int idx = 0; idx < num_rows * TILE_IN_CHANNELS; idx++) {
            input[idx] = INPUT_STEP_SCALE * (float)((idx % INPUT_MODULUS) - INPUT_SHIFT);
        }
        matmul_forward(output, input, weights, bias,
                       LLM_INFER_BATCH_ONE, num_rows, TILE_IN_CHANNELS, TILE_OUT_CHANNELS);

        for (int row = 0; row < num_rows; row++) {
            for (int out_col = 0; out_col < TILE_OUT_CHANNELS; out_col++) {
                float dot_sum = bias[out_col];
                for (int in_col = 0; in_col < TILE_IN_CHANNELS; in_col++) {
                    dot_sum += input[row * TILE_IN_CHANNELS + in_col]
                             * weights[out_col * TILE_IN_CHANNELS + in_col];
                }
                reference[row * TILE_OUT_CHANNELS + out_col] = dot_sum;
            }
        }
        TEST_ASSERT_EQUAL_FLOAT_ARRAY(reference, output,
                                      (size_t)(num_rows * TILE_OUT_CHANNELS), FORWARD_TOL);
    }
}

static void test_matmul_backward_matches_finite_differences_with_and_without_bias(void) {
    float input[GRAD_IN_FLOATS] = {
        0.2f, -0.5f, 1.1f, -0.8f, 0.3f, 0.7f,
        1.4f,  0.1f, -0.6f, 0.5f, -0.9f, 0.4f
    };
    float weight[GRAD_WT_FLOATS] = {
        0.5f, -0.3f, 0.2f, -0.4f,  0.7f, 0.1f,
        0.8f,  0.2f, -0.6f, -0.1f, -0.5f, 0.9f
    };
    float bias[GRAD_OUT_CHANNELS] = {0.1f, -0.2f, 0.3f, -0.4f};
    const float grad_output[GRAD_OUT_FLOATS] = {
        0.4f, -0.2f,  0.7f, -0.1f, -0.5f, 0.8f, 0.2f,  0.6f,
        0.3f,  0.9f, -0.4f,  0.5f, -0.7f, 0.1f, 0.6f, -0.8f
    };

    float grad_input[GRAD_IN_FLOATS]     = {0};
    float grad_weight[GRAD_WT_FLOATS]    = {0};
    float grad_bias[GRAD_OUT_CHANNELS]   = {0};

    matmul_backward(grad_input, grad_weight, grad_bias, grad_output, input, weight,
                    GRAD_BATCH_SIZE, GRAD_SEQ_LEN, GRAD_IN_CHANNELS, GRAD_OUT_CHANNELS);

    MatmulLossContext loss_ctx = {
        .input       = input,
        .weight      = weight,
        .bias        = bias,
        .grad_output = grad_output
    };
    test_verify_finite_diff_grad(eval_matmul_loss, &loss_ctx, input, grad_input,
                                 GRAD_IN_FLOATS, 1, TEST_GRAD_EPSILON, TEST_GRAD_ABS_TOL, 0.0f);
    test_verify_finite_diff_grad(eval_matmul_loss, &loss_ctx, weight, grad_weight,
                                 GRAD_WT_FLOATS, 1, TEST_GRAD_EPSILON, TEST_GRAD_ABS_TOL, 0.0f);
    test_verify_finite_diff_grad(eval_matmul_loss, &loss_ctx, bias, grad_bias,
                                 GRAD_OUT_CHANNELS, 1, TEST_GRAD_EPSILON, TEST_GRAD_ABS_TOL, 0.0f);

    float grad_input_no_bias[GRAD_IN_FLOATS]  = {0};
    float grad_weight_no_bias[GRAD_WT_FLOATS] = {0};
    matmul_backward(grad_input_no_bias, grad_weight_no_bias, NULL, grad_output, input, weight,
                    GRAD_BATCH_SIZE, GRAD_SEQ_LEN, GRAD_IN_CHANNELS, GRAD_OUT_CHANNELS);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(grad_input, grad_input_no_bias, GRAD_IN_FLOATS, EXACT_TOL);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(grad_weight, grad_weight_no_bias, GRAD_WT_FLOATS, EXACT_TOL);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_matmul_backend_name_and_optional_bias_forward);
    RUN_TEST(test_matmul_forward_across_single_row_full_tile_and_tail_shapes);
    RUN_TEST(test_matmul_backward_matches_finite_differences_with_and_without_bias);
    return UNITY_END();
}
