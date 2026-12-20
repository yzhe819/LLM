#include "unity.h"
#include "layers.h"
#include "test_helpers.h"

#include <stdlib.h>

enum {
    CAUSAL_BATCH_SIZE  = 1,
    CAUSAL_SEQ_LEN     = 4,
    CAUSAL_CHANNELS    = 4,
    CAUSAL_NUM_HEADS   = 2,
    CAUSAL_QKV_WIDTH   = LLM_QKV_FACTOR * CAUSAL_CHANNELS,
    CAUSAL_IN_FLOATS   = CAUSAL_BATCH_SIZE * CAUSAL_SEQ_LEN * CAUSAL_QKV_WIDTH,
    CAUSAL_OUT_FLOATS  = CAUSAL_BATCH_SIZE * CAUSAL_SEQ_LEN * CAUSAL_CHANNELS,
    CAUSAL_ATTN_FLOATS = CAUSAL_BATCH_SIZE * CAUSAL_NUM_HEADS * CAUSAL_SEQ_LEN * CAUSAL_SEQ_LEN,
    CAUSAL_EARLY_ELEMS = (CAUSAL_SEQ_LEN - 1) * CAUSAL_CHANNELS,

    GRAD_BATCH_SIZE    = 2,
    GRAD_SEQ_LEN       = 3,
    GRAD_CHANNELS      = 4,
    GRAD_NUM_HEADS     = 2,
    GRAD_IN_FLOATS     = GRAD_BATCH_SIZE * GRAD_SEQ_LEN * LLM_QKV_FACTOR * GRAD_CHANNELS,
    GRAD_OUT_FLOATS    = GRAD_BATCH_SIZE * GRAD_SEQ_LEN * GRAD_CHANNELS,
    GRAD_ATTN_FLOATS   = GRAD_BATCH_SIZE * GRAD_NUM_HEADS * GRAD_SEQ_LEN * GRAD_SEQ_LEN,

    PAR_BATCH_SIZE     = 2,
    PAR_SEQ_LEN        = LLM_ATTENTION_BLAS_MIN_SEQ_LEN + 4,
    PAR_CHANNELS       = 16,
    PAR_NUM_HEADS      = 4,
    PAR_SPOT_SAMPLES   = 8,

    KV_SEQ_LEN         = 6,
    KV_CHANNELS        = 8,
    KV_NUM_HEADS       = 2,
    KV_QKV_WIDTH       = LLM_QKV_FACTOR * KV_CHANNELS,
    KV_IN_FLOATS       = KV_SEQ_LEN * KV_QKV_WIDTH,
    KV_OUT_FLOATS      = KV_SEQ_LEN * KV_CHANNELS,
    KV_ATTN_FLOATS     = KV_NUM_HEADS * KV_SEQ_LEN * KV_SEQ_LEN
};

static const uint64_t CAUSAL_RNG_SEED     = 99ULL;
static const uint64_t GRAD_RNG_SEED       = 321ULL;
static const uint64_t PAR_RNG_SEED        = 54321ULL;
static const uint64_t KV_RNG_SEED         = 8080ULL;
static const float    INIT_INPUT_SCALE    = 0.4f;
static const float    FUTURE_PERTURBATION = 10.0f;
static const float    ROW_SUM_TOL         = 1e-4f;
static const float    FORWARD_TOL         = 1e-5f;
static const float    EXACT_TOL           = 1e-6f;
static const float    BLAS_GRAD_TOL       = 3e-3f;

typedef struct {
    float       *qkv_input;
    const float *grad_output;
    float       *scratch_out;
    float       *scratch_scores;
    float       *scratch_weights;
    int          batch_size;
    int          seq_len;
    int          channels;
    int          num_heads;
} AttentionLossContext;

static float eval_attention_loss(void *raw_context) {
    AttentionLossContext *ctx = (AttentionLossContext *)raw_context;
    attention_forward(ctx->scratch_out, ctx->scratch_scores, ctx->scratch_weights,
                      ctx->qkv_input, ctx->batch_size, ctx->seq_len,
                      ctx->channels, ctx->num_heads);
    size_t out_count = (size_t)ctx->batch_size * (size_t)ctx->seq_len * (size_t)ctx->channels;
    return test_dot_product_loss(ctx->scratch_out, ctx->grad_output, out_count);
}

static void test_attention_forward_enforces_strict_causal_masking(void) {
    uint64_t rng = CAUSAL_RNG_SEED;
    float qkv_input[CAUSAL_IN_FLOATS]         = {0};
    float perturbed_input[CAUSAL_IN_FLOATS]   = {0};
    float baseline_out[CAUSAL_OUT_FLOATS]     = {0};
    float perturbed_out[CAUSAL_OUT_FLOATS]    = {0};
    float attn_scores[CAUSAL_ATTN_FLOATS]     = {0};
    float attn_weights[CAUSAL_ATTN_FLOATS]    = {0};

    for (int idx = 0; idx < CAUSAL_IN_FLOATS; idx++) {
        qkv_input[idx] = llm_rand_normal(&rng) * INIT_INPUT_SCALE;
    }
    attention_forward(baseline_out, attn_scores, attn_weights, qkv_input,
                      CAUSAL_BATCH_SIZE, CAUSAL_SEQ_LEN, CAUSAL_CHANNELS, CAUSAL_NUM_HEADS);

    for (int head = 0; head < CAUSAL_NUM_HEADS; head++) {
        for (int query_pos = 0; query_pos < CAUSAL_SEQ_LEN; query_pos++) {
            float row_sum = 0.0f;
            for (int key_pos = 0; key_pos < CAUSAL_SEQ_LEN; key_pos++) {
                float prob = attn_weights[(head * CAUSAL_SEQ_LEN + query_pos)
                                          * CAUSAL_SEQ_LEN + key_pos];
                if (key_pos > query_pos) {
                    TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, prob);
                } else {
                    TEST_ASSERT_GREATER_OR_EQUAL(0.0f, prob);
                    row_sum += prob;
                }
            }
            TEST_ASSERT_FLOAT_WITHIN(FORWARD_TOL, 1.0f, row_sum);
        }
    }

    memcpy(perturbed_input, qkv_input, sizeof(qkv_input));
    int last_tok_base = (CAUSAL_SEQ_LEN - 1) * CAUSAL_QKV_WIDTH;
    for (int idx = 0; idx < CAUSAL_QKV_WIDTH; idx++) {
        perturbed_input[last_tok_base + idx] += FUTURE_PERTURBATION;
    }
    attention_forward(perturbed_out, attn_scores, attn_weights, perturbed_input,
                      CAUSAL_BATCH_SIZE, CAUSAL_SEQ_LEN, CAUSAL_CHANNELS, CAUSAL_NUM_HEADS);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(baseline_out, perturbed_out, CAUSAL_EARLY_ELEMS, EXACT_TOL);
}

static void test_attention_backward_matches_central_finite_differences(void) {
    uint64_t rng = GRAD_RNG_SEED;
    float qkv_input[GRAD_IN_FLOATS]      = {0};
    float grad_output[GRAD_OUT_FLOATS]   = {0};
    float output[GRAD_OUT_FLOATS]        = {0};
    float attn_scores[GRAD_ATTN_FLOATS]  = {0};
    float attn_weights[GRAD_ATTN_FLOATS] = {0};
    float grad_input[GRAD_IN_FLOATS]     = {0};
    float grad_scores[GRAD_ATTN_FLOATS]  = {0};
    float grad_weights[GRAD_ATTN_FLOATS] = {0};
    float scratch_out[GRAD_OUT_FLOATS]   = {0};
    float scratch_scr[GRAD_ATTN_FLOATS]  = {0};
    float scratch_wt[GRAD_ATTN_FLOATS]   = {0};

    for (int idx = 0; idx < GRAD_IN_FLOATS; idx++) {
        qkv_input[idx] = llm_rand_normal(&rng) * INIT_INPUT_SCALE;
    }
    for (int idx = 0; idx < GRAD_OUT_FLOATS; idx++) {
        grad_output[idx] = llm_rand_normal(&rng) * INIT_INPUT_SCALE;
    }

    attention_forward(output, attn_scores, attn_weights, qkv_input,
                      GRAD_BATCH_SIZE, GRAD_SEQ_LEN, GRAD_CHANNELS, GRAD_NUM_HEADS);
    attention_backward(grad_input, grad_scores, grad_weights, grad_output,
                       qkv_input, attn_weights,
                       GRAD_BATCH_SIZE, GRAD_SEQ_LEN, GRAD_CHANNELS, GRAD_NUM_HEADS);

    AttentionLossContext loss_ctx = {
        .qkv_input       = qkv_input,
        .grad_output     = grad_output,
        .scratch_out     = scratch_out,
        .scratch_scores  = scratch_scr,
        .scratch_weights = scratch_wt,
        .batch_size      = GRAD_BATCH_SIZE,
        .seq_len         = GRAD_SEQ_LEN,
        .channels        = GRAD_CHANNELS,
        .num_heads       = GRAD_NUM_HEADS
    };
    test_verify_finite_diff_grad(eval_attention_loss, &loss_ctx, qkv_input, grad_input,
                                 GRAD_IN_FLOATS, 1, TEST_GRAD_EPSILON, TEST_GRAD_ABS_TOL, 0.0f);
}

static void verify_causal_last_rows(const float *attn_weights,
                                    int batch_size, int num_heads, int seq_len) {
    for (int batch_idx = 0; batch_idx < batch_size; batch_idx++) {
        for (int head = 0; head < num_heads; head++) {
            float  last_row_sum = 0.0f;
            size_t head_base    = ((size_t)batch_idx * (size_t)num_heads + (size_t)head)
                                * (size_t)seq_len * (size_t)seq_len;
            size_t last_row     = head_base + (size_t)(seq_len - 1) * (size_t)seq_len;
            for (int key_pos = 0; key_pos < seq_len; key_pos++) {
                last_row_sum += attn_weights[last_row + (size_t)key_pos];
            }
            TEST_ASSERT_FLOAT_WITHIN(ROW_SUM_TOL, 1.0f, last_row_sum);
            TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, attn_weights[head_base + 1]);
        }
    }
}

static void test_attention_multithreaded_blas_forward_and_backward(void) {
    size_t in_count   = (size_t)PAR_BATCH_SIZE * (size_t)PAR_SEQ_LEN
                      * LLM_QKV_FACTOR * (size_t)PAR_CHANNELS;
    size_t out_count  = (size_t)PAR_BATCH_SIZE * (size_t)PAR_SEQ_LEN * (size_t)PAR_CHANNELS;
    size_t attn_count = (size_t)PAR_BATCH_SIZE * (size_t)PAR_NUM_HEADS
                      * (size_t)PAR_SEQ_LEN * (size_t)PAR_SEQ_LEN;

    /* Single contiguous arena keeps test allocation & cleanup compact and leak-free. */
    size_t total_floats = 2U * in_count + 3U * out_count + 6U * attn_count;
    float *arena        = (float *)CALLOC_CHECK(total_floats, sizeof(float));
    float *cursor       = arena;
    float *qkv_input    = cursor; cursor += in_count;
    float *grad_input   = cursor; cursor += in_count;
    float *output       = cursor; cursor += out_count;
    float *grad_output  = cursor; cursor += out_count;
    float *scratch_out  = cursor; cursor += out_count;
    float *attn_scores  = cursor; cursor += attn_count;
    float *attn_weights = cursor; cursor += attn_count;
    float *grad_scores  = cursor; cursor += attn_count;
    float *grad_weights = cursor; cursor += attn_count;
    float *scratch_scr  = cursor; cursor += attn_count;
    float *scratch_wt   = cursor;

    uint64_t rng = PAR_RNG_SEED;
    for (size_t idx = 0; idx < in_count; idx++) {
        qkv_input[idx] = llm_rand_normal(&rng) * INIT_INPUT_SCALE;
    }
    for (size_t idx = 0; idx < out_count; idx++) {
        grad_output[idx] = llm_rand_normal(&rng) * INIT_INPUT_SCALE;
    }

    attention_forward(output, attn_scores, attn_weights, qkv_input,
                      PAR_BATCH_SIZE, PAR_SEQ_LEN, PAR_CHANNELS, PAR_NUM_HEADS);
    attention_backward(grad_input, grad_scores, grad_weights, grad_output,
                       qkv_input, attn_weights,
                       PAR_BATCH_SIZE, PAR_SEQ_LEN, PAR_CHANNELS, PAR_NUM_HEADS);
    verify_causal_last_rows(attn_weights, PAR_BATCH_SIZE, PAR_NUM_HEADS, PAR_SEQ_LEN);

    AttentionLossContext loss_ctx = {
        .qkv_input       = qkv_input,
        .grad_output     = grad_output,
        .scratch_out     = scratch_out,
        .scratch_scores  = scratch_scr,
        .scratch_weights = scratch_wt,
        .batch_size      = PAR_BATCH_SIZE,
        .seq_len         = PAR_SEQ_LEN,
        .channels        = PAR_CHANNELS,
        .num_heads       = PAR_NUM_HEADS
    };
    test_verify_finite_diff_grad(eval_attention_loss, &loss_ctx, qkv_input, grad_input,
                                 in_count, in_count / PAR_SPOT_SAMPLES,
                                 TEST_GRAD_EPSILON, BLAS_GRAD_TOL, 0.0f);
    free(arena);
}

static void test_attention_kv_step_matches_full_sequence_forward(void) {
    float qkv_input[KV_IN_FLOATS]     = {0};
    float full_output[KV_OUT_FLOATS]  = {0};
    float attn_scores[KV_ATTN_FLOATS] = {0};
    float attn_weights[KV_ATTN_FLOATS] = {0};

    uint64_t rng = KV_RNG_SEED;
    for (int idx = 0; idx < KV_IN_FLOATS; idx++) {
        qkv_input[idx] = llm_rand_normal(&rng) * INIT_INPUT_SCALE;
    }
    attention_forward(full_output, attn_scores, attn_weights, qkv_input,
                      LLM_INFER_BATCH_ONE, KV_SEQ_LEN, KV_CHANNELS, KV_NUM_HEADS);

    float key_cache[KV_OUT_FLOATS]   = {0};
    float value_cache[KV_OUT_FLOATS] = {0};
    float step_scores[KV_SEQ_LEN]    = {0};
    float step_output[KV_CHANNELS]   = {0};

    for (int pos = 0; pos < KV_SEQ_LEN; pos++) {
        attention_kv_step(step_output, key_cache, value_cache, step_scores,
                          qkv_input + (size_t)pos * (size_t)KV_QKV_WIDTH,
                          KV_SEQ_LEN, pos, KV_CHANNELS, KV_NUM_HEADS);
        TEST_ASSERT_EQUAL_FLOAT_ARRAY(full_output + (size_t)pos * (size_t)KV_CHANNELS,
                                      step_output, (size_t)KV_CHANNELS, FORWARD_TOL);
    }
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_attention_forward_enforces_strict_causal_masking);
    RUN_TEST(test_attention_backward_matches_central_finite_differences);
    RUN_TEST(test_attention_multithreaded_blas_forward_and_backward);
    RUN_TEST(test_attention_kv_step_matches_full_sequence_forward);
    return UNITY_END();
}
