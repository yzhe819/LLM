#include "unity.h"
#include "layers.h"
#include "test_helpers.h"
#include "utils.h"

#include <stdlib.h>

enum {
    SOFTMAX_VOCAB_SIZE   = 3,
    SOFTMAX_PADDED_VOCAB = 5,
    CE_SEQ_LEN           = 2,
    CE_PADDED_VOCAB      = 4,
    CE_PROB_FLOATS       = CE_SEQ_LEN * CE_PADDED_VOCAB,

    GRAD_BATCH_SIZE      = 1,
    GRAD_SEQ_LEN         = 2,
    GRAD_VOCAB_SIZE      = 4,
    GRAD_PADDED_VOCAB    = 6,
    GRAD_LOGIT_FLOATS    = GRAD_BATCH_SIZE * GRAD_SEQ_LEN * GRAD_PADDED_VOCAB,

    LARGE_BATCH_SIZE     = 4,
    LARGE_SEQ_LEN        = 16,
    LARGE_VOCAB_SIZE     = 520,
    LARGE_PADDED_VOCAB   = 576,
    TARGET_PRIME_STRIDE  = 17
};

static const uint64_t LARGE_CE_RNG_SEED     = 4242ULL;
static const float    PADDED_LOGIT_SENTINEL = 99999.0f;
static const float    OVERWRITE_SENTINEL    = 999.0f;
static const float    ZERO_PROB_MIN_LOSS    = 50.0f;
static const float    EXPECTED_HALF_PROB    = 0.5f;
static const float    EXACT_TOL             = 1e-6f;
static const float    FUSED_GRAD_TOL        = 1e-5f;
static const float    LARGE_LOSS_TOL        = 1e-4f;

typedef struct {
    float       *logits;
    const int   *targets;
    const float *grad_losses;
    float        scratch_losses[GRAD_SEQ_LEN];
} CrossEntropyLossContext;

static float eval_cross_entropy_loss(void *raw_context) {
    CrossEntropyLossContext *ctx = (CrossEntropyLossContext *)raw_context;
    cross_entropy_logits_forward(ctx->scratch_losses, ctx->logits, ctx->targets,
                                 GRAD_BATCH_SIZE, GRAD_SEQ_LEN,
                                 GRAD_VOCAB_SIZE, GRAD_PADDED_VOCAB);
    return test_dot_product_loss(ctx->scratch_losses, ctx->grad_losses, GRAD_SEQ_LEN);
}

static void test_softmax_and_cross_entropy_forward_ignore_padded_vocab_tail(void) {
    const float logits[SOFTMAX_PADDED_VOCAB] = {
        1000.0f, 1001.0f, 1002.0f, PADDED_LOGIT_SENTINEL, -PADDED_LOGIT_SENTINEL
    };
    float probs[SOFTMAX_PADDED_VOCAB] = {0};

    softmax_forward(probs, logits, LLM_INFER_BATCH_ONE, LLM_INFER_SEQ_ONE,
                    SOFTMAX_VOCAB_SIZE, SOFTMAX_PADDED_VOCAB);
    TEST_ASSERT_FLOAT_WITHIN(EXACT_TOL, 1.0f, probs[0] + probs[1] + probs[2]);
    TEST_ASSERT_GREATER_THAN(probs[0], probs[1]);
    TEST_ASSERT_GREATER_THAN(probs[1], probs[2]);
    TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, probs[SOFTMAX_VOCAB_SIZE]);
    TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, probs[SOFTMAX_VOCAB_SIZE + 1]);

    const float token_probs[CE_PROB_FLOATS] = {
        0.2f, EXPECTED_HALF_PROB, 0.3f, 0.0f,
        0.0f, 1.0f,               0.0f, 0.0f
    };
    const int targets[CE_SEQ_LEN] = {1, 0};
    float     losses[CE_SEQ_LEN]  = {0};

    cross_entropy_forward(losses, token_probs, targets,
                          LLM_INFER_BATCH_ONE, CE_SEQ_LEN, CE_PADDED_VOCAB);
    TEST_ASSERT_FLOAT_WITHIN(EXACT_TOL, -logf(EXPECTED_HALF_PROB), losses[0]);
    TEST_ASSERT_FLOAT_IS_FINITE(losses[1]);
    TEST_ASSERT_GREATER_THAN(ZERO_PROB_MIN_LOSS, losses[1]);
}

static void test_cross_entropy_backward_and_fused_logits_match_finite_differences(void) {
    float logits[GRAD_LOGIT_FLOATS] = {
        0.5f, -1.0f,  2.0f, 0.1f, 9.9f, -9.9f,
        -0.3f, 0.8f, -0.2f, 1.5f, 8.8f, -8.8f
    };
    const int   targets[GRAD_SEQ_LEN]       = {2, 0};
    const float grad_losses[GRAD_SEQ_LEN]   = {EXPECTED_HALF_PROB, EXPECTED_HALF_PROB};
    float       probs[GRAD_LOGIT_FLOATS]    = {0};
    float       losses[GRAD_SEQ_LEN]        = {0};
    float       grad_logits[GRAD_LOGIT_FLOATS] = {0};

    softmax_forward(probs, logits, GRAD_BATCH_SIZE, GRAD_SEQ_LEN,
                    GRAD_VOCAB_SIZE, GRAD_PADDED_VOCAB);
    cross_entropy_forward(losses, probs, targets,
                          GRAD_BATCH_SIZE, GRAD_SEQ_LEN, GRAD_PADDED_VOCAB);
    cross_entropy_softmax_backward(grad_logits, grad_losses, probs, targets,
                                   GRAD_BATCH_SIZE, GRAD_SEQ_LEN,
                                   GRAD_VOCAB_SIZE, GRAD_PADDED_VOCAB);

    float fused_losses[GRAD_SEQ_LEN]           = {0};
    float fused_grad_logits[GRAD_LOGIT_FLOATS] = {0};
    for (int idx = 0; idx < GRAD_LOGIT_FLOATS; idx++) {
        fused_grad_logits[idx] = OVERWRITE_SENTINEL;
    }
    cross_entropy_logits_forward(fused_losses, logits, targets, GRAD_BATCH_SIZE, GRAD_SEQ_LEN,
                                 GRAD_VOCAB_SIZE, GRAD_PADDED_VOCAB);
    cross_entropy_logits_backward(fused_grad_logits, grad_losses, logits, targets,
                                  GRAD_BATCH_SIZE, GRAD_SEQ_LEN,
                                  GRAD_VOCAB_SIZE, GRAD_PADDED_VOCAB);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(losses, fused_losses, GRAD_SEQ_LEN, FUSED_GRAD_TOL);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(grad_logits, fused_grad_logits,
                                  GRAD_LOGIT_FLOATS, FUSED_GRAD_TOL);

    for (int tok = 0; tok < GRAD_SEQ_LEN; tok++) {
        for (int col = GRAD_VOCAB_SIZE; col < GRAD_PADDED_VOCAB; col++) {
            TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, grad_logits[tok * GRAD_PADDED_VOCAB + col]);
            TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, fused_grad_logits[tok * GRAD_PADDED_VOCAB + col]);
        }
    }

    CrossEntropyLossContext loss_ctx = {
        .logits      = logits,
        .targets     = targets,
        .grad_losses = grad_losses
    };
    for (int tok = 0; tok < GRAD_SEQ_LEN; tok++) {
        size_t row_base = (size_t)tok * (size_t)GRAD_PADDED_VOCAB;
        test_verify_finite_diff_grad(eval_cross_entropy_loss, &loss_ctx,
                                     logits + row_base, grad_logits + row_base,
                                     GRAD_VOCAB_SIZE, 1,
                                     TEST_GRAD_EPSILON, TEST_GRAD_ABS_TOL, 0.0f);
    }
}

static void test_fused_cross_entropy_matches_two_pass_on_large_parallel_vocab(void) {
    size_t num_tokens   = (size_t)LARGE_BATCH_SIZE * (size_t)LARGE_SEQ_LEN;
    size_t logit_floats = num_tokens * (size_t)LARGE_PADDED_VOCAB;

    float *logits          = (float *)MALLOC_CHECK(logit_floats * sizeof(float));
    float *probs           = (float *)MALLOC_CHECK(logit_floats * sizeof(float));
    float *ref_grad_logits = (float *)CALLOC_CHECK(logit_floats, sizeof(float));
    float *fus_grad_logits = (float *)MALLOC_CHECK(logit_floats * sizeof(float));
    float *ref_losses      = (float *)MALLOC_CHECK(num_tokens * sizeof(float));
    float *fused_losses    = (float *)MALLOC_CHECK(num_tokens * sizeof(float));
    float *grad_losses     = (float *)MALLOC_CHECK(num_tokens * sizeof(float));
    int   *targets         = (int *)MALLOC_CHECK(num_tokens * sizeof(int));

    uint64_t rng = LARGE_CE_RNG_SEED;
    for (size_t idx = 0; idx < logit_floats; idx++) {
        logits[idx] = llm_rand_normal(&rng);
    }
    for (size_t tok = 0; tok < num_tokens; tok++) {
        targets[tok]     = (int)((tok * TARGET_PRIME_STRIDE) % (size_t)LARGE_VOCAB_SIZE);
        grad_losses[tok] = 1.0f / (float)num_tokens;
    }

    softmax_forward(probs, logits, LARGE_BATCH_SIZE, LARGE_SEQ_LEN,
                    LARGE_VOCAB_SIZE, LARGE_PADDED_VOCAB);
    cross_entropy_forward(ref_losses, probs, targets,
                          LARGE_BATCH_SIZE, LARGE_SEQ_LEN, LARGE_PADDED_VOCAB);
    cross_entropy_softmax_backward(ref_grad_logits, grad_losses, probs, targets,
                                   LARGE_BATCH_SIZE, LARGE_SEQ_LEN,
                                   LARGE_VOCAB_SIZE, LARGE_PADDED_VOCAB);

    cross_entropy_logits_forward(fused_losses, logits, targets, LARGE_BATCH_SIZE, LARGE_SEQ_LEN,
                                 LARGE_VOCAB_SIZE, LARGE_PADDED_VOCAB);
    cross_entropy_logits_backward(fus_grad_logits, grad_losses, logits, targets,
                                  LARGE_BATCH_SIZE, LARGE_SEQ_LEN,
                                  LARGE_VOCAB_SIZE, LARGE_PADDED_VOCAB);

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(ref_losses, fused_losses, num_tokens, LARGE_LOSS_TOL);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(ref_grad_logits, fus_grad_logits, logit_floats, FUSED_GRAD_TOL);

    free(logits);
    free(probs);
    free(ref_grad_logits);
    free(fus_grad_logits);
    free(ref_losses);
    free(fused_losses);
    free(grad_losses);
    free(targets);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_softmax_and_cross_entropy_forward_ignore_padded_vocab_tail);
    RUN_TEST(test_cross_entropy_backward_and_fused_logits_match_finite_differences);
    RUN_TEST(test_fused_cross_entropy_matches_two_pass_on_large_parallel_vocab);
    return UNITY_END();
}
