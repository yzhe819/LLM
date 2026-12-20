#include "unity.h"
#include "layers.h"
#include "test_helpers.h"

enum {
    EMBED_BATCH_SIZE   = 2,
    EMBED_SEQ_LEN      = 2,
    EMBED_CHANNELS     = 2,
    EMBED_VOCAB_SIZE   = 3,
    EMBED_TOKEN_COUNT  = EMBED_BATCH_SIZE * EMBED_SEQ_LEN,
    EMBED_WTE_FLOATS   = EMBED_VOCAB_SIZE * EMBED_CHANNELS,
    EMBED_WPE_FLOATS   = EMBED_SEQ_LEN * EMBED_CHANNELS,
    EMBED_OUT_FLOATS   = EMBED_TOKEN_COUNT * EMBED_CHANNELS
};

static const float EXACT_ARRAY_TOL = 1e-6f;

typedef struct {
    const int   *token_ids;
    float       *token_embedding;
    float       *position_embedding;
    const float *grad_output;
    float        scratch_out[EMBED_OUT_FLOATS];
} EmbeddingLossContext;

static float eval_embedding_loss(void *raw_context) {
    EmbeddingLossContext *ctx = (EmbeddingLossContext *)raw_context;
    embedding_forward(ctx->scratch_out, ctx->token_ids,
                      ctx->token_embedding, ctx->position_embedding,
                      EMBED_BATCH_SIZE, EMBED_SEQ_LEN, EMBED_CHANNELS);
    return test_dot_product_loss(ctx->scratch_out, ctx->grad_output, EMBED_OUT_FLOATS);
}

static void test_embedding_forward_sums_token_and_position_vectors(void) {
    const int   token_ids[EMBED_TOKEN_COUNT]        = {0, 2, 2, 1};
    const float token_embedding[EMBED_WTE_FLOATS]   = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const float position_embedding[EMBED_WPE_FLOATS] = {0.1f, 0.2f, 0.3f, 0.4f};
    float       output[EMBED_OUT_FLOATS]            = {0};

    embedding_forward(output, token_ids, token_embedding, position_embedding,
                      EMBED_BATCH_SIZE, EMBED_SEQ_LEN, EMBED_CHANNELS);

    const float expected_output[EMBED_OUT_FLOATS] = {
        1.1f, 2.2f, 5.3f, 6.4f, 5.1f, 6.2f, 3.3f, 4.4f
    };
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected_output, output, EMBED_OUT_FLOATS, EXACT_ARRAY_TOL);
}

static void test_embedding_backward_accumulates_and_matches_finite_differences(void) {
    const int   token_ids[EMBED_TOKEN_COUNT] = {0, 2, 2, 1};
    const float grad_output[EMBED_OUT_FLOATS] = {
        1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f
    };

    float accum_grad_wte[EMBED_WTE_FLOATS] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
    float accum_grad_wpe[EMBED_WPE_FLOATS] = {1.0f, 1.0f, 1.0f, 1.0f};
    embedding_backward(accum_grad_wte, accum_grad_wpe, grad_output, token_ids,
                       EMBED_BATCH_SIZE, EMBED_SEQ_LEN, EMBED_CHANNELS);

    const float expected_accum_wte[EMBED_WTE_FLOATS] = {1.5f, 2.5f, 7.5f, 8.5f, 8.5f, 10.5f};
    const float expected_accum_wpe[EMBED_WPE_FLOATS] = {7.0f, 9.0f, 11.0f, 13.0f};
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected_accum_wte, accum_grad_wte,
                                  EMBED_WTE_FLOATS, EXACT_ARRAY_TOL);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected_accum_wpe, accum_grad_wpe,
                                  EMBED_WPE_FLOATS, EXACT_ARRAY_TOL);

    float token_embedding[EMBED_WTE_FLOATS]    = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    float position_embedding[EMBED_WPE_FLOATS] = {0.1f, 0.2f, 0.3f, 0.4f};
    float zeroed_grad_wte[EMBED_WTE_FLOATS]    = {0};
    float zeroed_grad_wpe[EMBED_WPE_FLOATS]    = {0};
    embedding_backward(zeroed_grad_wte, zeroed_grad_wpe, grad_output, token_ids,
                       EMBED_BATCH_SIZE, EMBED_SEQ_LEN, EMBED_CHANNELS);

    EmbeddingLossContext loss_ctx = {
        .token_ids          = token_ids,
        .token_embedding    = token_embedding,
        .position_embedding = position_embedding,
        .grad_output        = grad_output
    };
    test_verify_finite_diff_grad(eval_embedding_loss, &loss_ctx,
                                 token_embedding, zeroed_grad_wte,
                                 EMBED_WTE_FLOATS, 1,
                                 TEST_GRAD_EPSILON, TEST_GRAD_ABS_TOL, TEST_GRAD_REL_TOL);
    test_verify_finite_diff_grad(eval_embedding_loss, &loss_ctx,
                                 position_embedding, zeroed_grad_wpe,
                                 EMBED_WPE_FLOATS, 1,
                                 TEST_GRAD_EPSILON, TEST_GRAD_ABS_TOL, TEST_GRAD_REL_TOL);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_embedding_forward_sums_token_and_position_vectors);
    RUN_TEST(test_embedding_backward_accumulates_and_matches_finite_differences);
    return UNITY_END();
}
