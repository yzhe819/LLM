#include "unity.h"
#include "layers.h"
#include "test_helpers.h"

#include <stdlib.h>

enum {
    SINGLE_CHANNELS   = 4,
    GRAD_BATCH_SIZE   = 2,
    GRAD_SEQ_LEN      = 2,
    GRAD_CHANNELS     = 4,
    GRAD_NUM_TOKENS   = GRAD_BATCH_SIZE * GRAD_SEQ_LEN,
    GRAD_TOTAL_FLOATS = GRAD_NUM_TOKENS * GRAD_CHANNELS,
    PAR_BATCH_SIZE    = 2,
    PAR_SEQ_LEN       = 32,
    PAR_CHANNELS      = 16,
    WIDE_CHANNELS     = LLM_LAYERNORM_STACK_MAX_CHANNELS + 16,
    WIDE_SEQ_LEN      = 4
};

static const uint64_t LAYERNORM_RNG_SEED  = 7777ULL;
static const float    SINGLE_EXPECTED_AVG = 4.0f;
static const float    SINGLE_EXPECTED_VAR = 5.0f;
static const float    PARAM_PERTURB_SCALE = 0.1f;
static const float    EXACT_TOL           = 1e-6f;
static const float    PAR_ACT_TOL         = 1e-5f;
static const float    PAR_PARAM_TOL       = 1e-4f;

typedef struct {
    float       *input;
    float       *weight;
    float       *bias;
    const float *grad_output;
    float        scratch_out[GRAD_TOTAL_FLOATS];
    float        scratch_mean[GRAD_NUM_TOKENS];
    float        scratch_inv_std[GRAD_NUM_TOKENS];
} LayerNormLossContext;

static float eval_layernorm_loss(void *raw_context) {
    LayerNormLossContext *ctx = (LayerNormLossContext *)raw_context;
    layernorm_forward(ctx->scratch_out, ctx->scratch_mean, ctx->scratch_inv_std,
                      ctx->input, ctx->weight, ctx->bias,
                      GRAD_BATCH_SIZE, GRAD_SEQ_LEN, GRAD_CHANNELS);
    return test_dot_product_loss(ctx->scratch_out, ctx->grad_output, GRAD_TOTAL_FLOATS);
}

static void test_layernorm_forward_mean_inv_std_and_nullable_inference_stats(void) {
    const float input[SINGLE_CHANNELS]  = {1.0f, 3.0f, 5.0f, 7.0f};
    const float weight[SINGLE_CHANNELS] = {2.0f, 2.0f, 2.0f, 2.0f};
    const float bias[SINGLE_CHANNELS]   = {0.5f, -0.5f, 0.5f, -0.5f};
    float output[SINGLE_CHANNELS]       = {0};
    float infer_output[SINGLE_CHANNELS] = {0};
    float mean_stat[1]                  = {0};
    float inv_std_stat[1]               = {0};

    layernorm_forward(output, mean_stat, inv_std_stat, input, weight, bias,
                      LLM_INFER_BATCH_ONE, LLM_INFER_SEQ_ONE, SINGLE_CHANNELS);
    layernorm_forward(infer_output, NULL, NULL, input, weight, bias,
                      LLM_INFER_BATCH_ONE, LLM_INFER_SEQ_ONE, SINGLE_CHANNELS);

    float expected_inv_std = 1.0f / sqrtf(SINGLE_EXPECTED_VAR + LLM_LAYERNORM_EPSILON);
    TEST_ASSERT_FLOAT_WITHIN(EXACT_TOL, SINGLE_EXPECTED_AVG, mean_stat[0]);
    TEST_ASSERT_FLOAT_WITHIN(EXACT_TOL, expected_inv_std, inv_std_stat[0]);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(output, infer_output, SINGLE_CHANNELS, EXACT_TOL);
}

static void test_layernorm_backward_matches_central_finite_differences(void) {
    float input[GRAD_TOTAL_FLOATS] = {
        0.5f, -1.2f, 2.3f, 0.1f, -0.4f, 0.9f, -1.5f, 1.8f,
        1.1f,  0.3f, -0.7f, 2.0f, -2.1f, 0.4f,  0.8f, -0.2f
    };
    float weight[GRAD_CHANNELS] = {1.2f, 0.8f, -0.5f, 1.5f};
    float bias[GRAD_CHANNELS]   = {0.1f, -0.2f, 0.3f, -0.4f};
    const float grad_output[GRAD_TOTAL_FLOATS] = {
        0.3f, -0.7f,  0.5f, 1.1f, -0.2f, 0.4f,  0.9f, -0.6f,
        0.8f,  0.1f, -0.3f, 0.2f, -0.5f, 0.7f, -0.9f,  0.6f
    };

    float output[GRAD_TOTAL_FLOATS]     = {0};
    float mean[GRAD_NUM_TOKENS]         = {0};
    float inv_std[GRAD_NUM_TOKENS]      = {0};
    float grad_input[GRAD_TOTAL_FLOATS] = {0};
    float grad_weight[GRAD_CHANNELS]    = {0};
    float grad_bias[GRAD_CHANNELS]      = {0};

    layernorm_forward(output, mean, inv_std, input, weight, bias,
                      GRAD_BATCH_SIZE, GRAD_SEQ_LEN, GRAD_CHANNELS);
    layernorm_backward(grad_input, grad_weight, grad_bias, grad_output, input, weight,
                       mean, inv_std, GRAD_BATCH_SIZE, GRAD_SEQ_LEN, GRAD_CHANNELS);

    LayerNormLossContext loss_ctx = {
        .input       = input,
        .weight      = weight,
        .bias        = bias,
        .grad_output = grad_output
    };
    test_verify_finite_diff_grad(eval_layernorm_loss, &loss_ctx, input, grad_input,
                                 GRAD_TOTAL_FLOATS, 1, TEST_GRAD_EPSILON, TEST_GRAD_ABS_TOL, 0.0f);
    test_verify_finite_diff_grad(eval_layernorm_loss, &loss_ctx, weight, grad_weight,
                                 GRAD_CHANNELS, 1, TEST_GRAD_EPSILON, TEST_GRAD_ABS_TOL, 0.0f);
    test_verify_finite_diff_grad(eval_layernorm_loss, &loss_ctx, bias, grad_bias,
                                 GRAD_CHANNELS, 1, TEST_GRAD_EPSILON, TEST_GRAD_ABS_TOL, 0.0f);
}

static void verify_layernorm_matches_tokenwise_reference(int batch_size, int seq_len,
                                                         int channels) {
    size_t num_tokens   = (size_t)batch_size * (size_t)seq_len;
    size_t total_floats = num_tokens * (size_t)channels;
    size_t chan_count   = (size_t)channels;

    /* Single contiguous arena keeps forward/backward comparison concise and leak-free. */
    size_t arena_len = 6U * total_floats + 6U * chan_count + 4U * num_tokens;
    float *arena     = (float *)CALLOC_CHECK(arena_len, sizeof(float));
    float *cursor    = arena;
    float *input       = cursor; cursor += total_floats;
    float *grad_output = cursor; cursor += total_floats;
    float *out_par     = cursor; cursor += total_floats;
    float *out_ref     = cursor; cursor += total_floats;
    float *gin_par     = cursor; cursor += total_floats;
    float *gin_ref     = cursor; cursor += total_floats;
    float *weight      = cursor; cursor += chan_count;
    float *bias        = cursor; cursor += chan_count;
    float *gw_par      = cursor; cursor += chan_count;
    float *gb_par      = cursor; cursor += chan_count;
    float *gw_ref      = cursor; cursor += chan_count;
    float *gb_ref      = cursor; cursor += chan_count;
    float *mean_par    = cursor; cursor += num_tokens;
    float *rstd_par    = cursor; cursor += num_tokens;
    float *mean_ref    = cursor; cursor += num_tokens;
    float *rstd_ref    = cursor;

    uint64_t rng = LAYERNORM_RNG_SEED;
    for (size_t idx = 0; idx < total_floats; idx++) {
        input[idx]       = llm_rand_normal(&rng);
        grad_output[idx] = llm_rand_normal(&rng);
    }
    for (size_t chan = 0; chan < chan_count; chan++) {
        weight[chan] = LLM_INIT_LAYERNORM_WEIGHT + PARAM_PERTURB_SCALE * llm_rand_normal(&rng);
        bias[chan]   = PARAM_PERTURB_SCALE * llm_rand_normal(&rng);
    }

    layernorm_forward(out_par, mean_par, rstd_par, input, weight, bias,
                      batch_size, seq_len, channels);
    layernorm_backward(gin_par, gw_par, gb_par, grad_output, input, weight,
                       mean_par, rstd_par, batch_size, seq_len, channels);

    for (size_t tok_idx = 0; tok_idx < num_tokens; tok_idx++) {
        size_t offset = tok_idx * chan_count;
        layernorm_forward(out_ref + offset, mean_ref + tok_idx, rstd_ref + tok_idx,
                          input + offset, weight, bias,
                          LLM_INFER_BATCH_ONE, LLM_INFER_SEQ_ONE, channels);
        layernorm_backward(gin_ref + offset, gw_ref, gb_ref,
                           grad_output + offset, input + offset, weight,
                           mean_ref + tok_idx, rstd_ref + tok_idx,
                           LLM_INFER_BATCH_ONE, LLM_INFER_SEQ_ONE, channels);
    }

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(out_ref, out_par, total_floats, PAR_ACT_TOL);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(gin_ref, gin_par, total_floats, PAR_ACT_TOL);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(gw_ref,  gw_par,  chan_count,   PAR_PARAM_TOL);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(gb_ref,  gb_par,  chan_count,   PAR_PARAM_TOL);
    free(arena);
}

static void test_layernorm_parallel_and_wide_channel_paths_match_reference(void) {
    verify_layernorm_matches_tokenwise_reference(PAR_BATCH_SIZE, PAR_SEQ_LEN, PAR_CHANNELS);
    verify_layernorm_matches_tokenwise_reference(LLM_INFER_BATCH_ONE, WIDE_SEQ_LEN, WIDE_CHANNELS);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_layernorm_forward_mean_inv_std_and_nullable_inference_stats);
    RUN_TEST(test_layernorm_backward_matches_central_finite_differences);
    RUN_TEST(test_layernorm_parallel_and_wide_channel_paths_match_reference);
    return UNITY_END();
}
