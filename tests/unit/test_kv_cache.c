#include "unity.h"
#include "model.h"
#include "test_helpers.h"

enum {
    SHORT_SEQ_TOKENS     = 6,
    SHIFTED_CACHE_LEN    = SHORT_SEQ_TOKENS - 1,
    NEXT_DECODE_TOKEN_ID = 2,
    OUT_OF_RANGE_TOKEN   = 99,
    WIDE_PADDED_VOCAB    = 32,
    MISMATCHED_HEADS     = 4,

    LONG_CONTEXT_SEQ_LEN = LLM_ATTENTION_BLAS_MIN_SEQ_LEN + 4,
    LONG_CONTEXT_MAX_SEQ = LLM_ATTENTION_BLAS_MIN_SEQ_LEN + 8,
    LONG_VOCAB_SIZE      = 16,
    LONG_NUM_LAYERS      = 2,
    LONG_NUM_HEADS       = 2,
    LONG_CHANNELS        = 8,
    TOKEN_GEN_STRIDE     = 5,
    TOKEN_GEN_OFFSET     = 3
};

static const uint64_t SHORT_KV_RNG_SEED = 2026ULL;
static const uint64_t LONG_KV_RNG_SEED  = 9001ULL;
static const float    SHORT_LOGIT_TOL   = 1e-5f;
static const float    LONG_LOGIT_TOL    = 1e-4f;

static void test_kv_cache_step_by_step_decode_matches_batched_forward(void) {
    GPT2Config config = test_make_tiny_gpt2_config();
    uint64_t   rng    = SHORT_KV_RNG_SEED;
    GPT2       model  = {0};
    KVCache    cache  = {0};

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_init_random(&model, config, &rng));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, kv_cache_init(&cache, config));

    const int tokens[SHORT_SEQ_TOKENS] = {3, 7, 1, 12, 0, 5};
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          gpt2_forward(&model, tokens, NULL,
                                       LLM_INFER_BATCH_ONE, SHORT_SEQ_TOKENS));

    for (int pos = 0; pos < SHORT_SEQ_TOKENS; pos++) {
        const float *step_logits = gpt2_forward_step(&model, &cache, tokens[pos], pos);
        const float *full_logits = model.acts.logits
                                 + (size_t)pos * (size_t)config.padded_vocab_size;
        TEST_ASSERT_NOT_NULL(step_logits);
        TEST_ASSERT_EQUAL_INT(pos + 1, cache.seq_len);
        TEST_ASSERT_EQUAL_FLOAT_ARRAY(full_logits, step_logits,
                                      (size_t)config.vocab_size, SHORT_LOGIT_TOL);
    }

    kv_cache_free(&cache);
    gpt2_free(&model);
}

static void test_kv_cache_sliding_window_shift_reset_and_bounds_guards(void) {
    GPT2Config config = test_make_tiny_gpt2_config();
    uint64_t   rng    = SHORT_KV_RNG_SEED;
    GPT2       model  = {0};
    KVCache    cache  = {0};

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_init_random(&model, config, &rng));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, kv_cache_init(&cache, config));

    const int tokens[SHORT_SEQ_TOKENS] = {3, 7, 1, 12, 0, 5};
    for (int pos = 0; pos < SHORT_SEQ_TOKENS; pos++) {
        TEST_ASSERT_NOT_NULL(gpt2_forward_step(&model, &cache, tokens[pos], pos));
    }

    kv_cache_shift_left(&cache);
    TEST_ASSERT_EQUAL_INT(SHIFTED_CACHE_LEN, cache.seq_len);
    TEST_ASSERT_NOT_NULL(gpt2_forward_step(&model, &cache,
                                           NEXT_DECODE_TOKEN_ID, SHIFTED_CACHE_LEN));

    kv_cache_reset(&cache);
    TEST_ASSERT_EQUAL_INT(0, cache.seq_len);

    TEST_ASSERT_NULL(gpt2_forward_step(&model, &cache, LLM_TOKEN_ID_NONE, 0));
    TEST_ASSERT_NULL(gpt2_forward_step(&model, &cache, OUT_OF_RANGE_TOKEN, 0));
    TEST_ASSERT_NULL(gpt2_forward_step(&model, &cache, 0, config.max_seq_len));
    TEST_ASSERT_NULL(gpt2_forward_step(NULL, &cache, 0, 0));
    TEST_ASSERT_NULL(gpt2_forward_step(&model, NULL, 0, 0));

    KVCache    bad_cache = {0};
    GPT2Config bad_cfg   = {0};
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, kv_cache_init(&bad_cache, bad_cfg));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, kv_cache_init(NULL, config));

    kv_cache_free(&cache);
    kv_cache_free(NULL);
    gpt2_free(&model);
}

static void test_kv_cache_rejects_mismatched_num_heads_or_padded_vocab_size(void) {
    GPT2Config model_cfg = test_make_tiny_gpt2_config();
    model_cfg.padded_vocab_size = WIDE_PADDED_VOCAB;

    uint64_t rng   = SHORT_KV_RNG_SEED;
    GPT2     model = {0};
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_init_random(&model, model_cfg, &rng));

    GPT2Config wrong_heads_cfg = model_cfg;
    wrong_heads_cfg.num_heads = MISMATCHED_HEADS;
    KVCache wrong_heads_cache = {0};
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, kv_cache_init(&wrong_heads_cache, wrong_heads_cfg));
    TEST_ASSERT_NULL(gpt2_forward_step(&model, &wrong_heads_cache, 0, 0));
    kv_cache_free(&wrong_heads_cache);

    /* Smaller cache padded_vocab_size would overflow cache.logits during LM head matmul. */
    GPT2Config narrow_vocab_cfg = model_cfg;
    narrow_vocab_cfg.padded_vocab_size = TEST_TINY_PADDED_VOCAB;
    KVCache narrow_vocab_cache = {0};
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, kv_cache_init(&narrow_vocab_cache, narrow_vocab_cfg));
    TEST_ASSERT_NULL(gpt2_forward_step(&model, &narrow_vocab_cache, 0, 0));
    kv_cache_free(&narrow_vocab_cache);

    gpt2_free(&model);
}

static void test_kv_cache_long_context_blas_attention_matches_batched_forward(void) {
    GPT2Config long_cfg = {
        .max_seq_len       = LONG_CONTEXT_MAX_SEQ,
        .vocab_size        = LONG_VOCAB_SIZE,
        .padded_vocab_size = LONG_VOCAB_SIZE,
        .num_layers        = LONG_NUM_LAYERS,
        .num_heads         = LONG_NUM_HEADS,
        .channels          = LONG_CHANNELS
    };
    uint64_t rng        = LONG_KV_RNG_SEED;
    GPT2     long_model = {0};
    KVCache  long_cache = {0};

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_init_random(&long_model, long_cfg, &rng));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, kv_cache_init(&long_cache, long_cfg));

    int sequence[LONG_CONTEXT_SEQ_LEN] = {0};
    for (int idx = 0; idx < LONG_CONTEXT_SEQ_LEN; idx++) {
        sequence[idx] = (idx * TOKEN_GEN_STRIDE + TOKEN_GEN_OFFSET) % long_cfg.vocab_size;
    }
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          gpt2_forward(&long_model, sequence, NULL,
                                       LLM_INFER_BATCH_ONE, LONG_CONTEXT_SEQ_LEN));

    for (int pos = 0; pos < LONG_CONTEXT_SEQ_LEN; pos++) {
        const float *step_logits = gpt2_forward_step(&long_model, &long_cache, sequence[pos], pos);
        const float *full_logits = long_model.acts.logits
                                 + (size_t)pos * (size_t)long_cfg.padded_vocab_size;
        TEST_ASSERT_NOT_NULL(step_logits);
        TEST_ASSERT_EQUAL_FLOAT_ARRAY(full_logits, step_logits,
                                      (size_t)long_cfg.vocab_size, LONG_LOGIT_TOL);
    }

    kv_cache_free(&long_cache);
    gpt2_free(&long_model);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_kv_cache_step_by_step_decode_matches_batched_forward);
    RUN_TEST(test_kv_cache_sliding_window_shift_reset_and_bounds_guards);
    RUN_TEST(test_kv_cache_rejects_mismatched_num_heads_or_padded_vocab_size);
    RUN_TEST(test_kv_cache_long_context_blas_attention_matches_batched_forward);
    return UNITY_END();
}
