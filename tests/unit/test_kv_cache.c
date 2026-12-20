#include "unity.h"
#include "test_helpers.h"
#include "model.h"

static void test_kv_cache_matches_full_forward_exact(void) {
    GPT2Config cfg = test_tiny_cfg();
    uint64_t   rng = 2026ULL;
    GPT2       model;
    gpt2_init_random(&model, cfg, &rng);

    const int tokens[6] = {3, 7, 1, 12, 0, 5};
    TEST_ASSERT_EQUAL_INT(0, gpt2_forward(&model, tokens, NULL, 1, 6));

    KVCache cache;
    KVCache bad_cache;
    TEST_ASSERT_EQUAL_INT(0, kv_cache_init(&cache, cfg));

    for (int pos = 0; pos < 6; pos++) {
        const float *step_logits = gpt2_forward_step(&model, &cache, tokens[pos], pos);
        const float *full_logits = model.acts.logits + (size_t)pos * (size_t)cfg.padded_vocab_size;

        TEST_ASSERT_NOT_NULL(step_logits);
        TEST_ASSERT_EQUAL_INT(pos + 1, cache.seq_len);
        TEST_ASSERT_EQUAL_FLOAT_ARRAY(full_logits, step_logits, (size_t)cfg.vocab_size, 1e-5f);
    }

    kv_cache_shift_left(&cache);
    TEST_ASSERT_EQUAL_INT(5, cache.seq_len);
    TEST_ASSERT_NOT_NULL(gpt2_forward_step(&model, &cache, 2, 5));

    kv_cache_reset(&cache);
    TEST_ASSERT_EQUAL_INT(0, cache.seq_len);

    TEST_ASSERT_NULL(gpt2_forward_step(&model, &cache, -1, 0));
    TEST_ASSERT_NULL(gpt2_forward_step(&model, &cache, 99, 0));
    TEST_ASSERT_NULL(gpt2_forward_step(&model, &cache, 0, cfg.max_seq_len));
    TEST_ASSERT_NULL(gpt2_forward_step(NULL, &cache, 0, 0));

    GPT2Config bad_cfg = {0};
    TEST_ASSERT_EQUAL_INT(-1, kv_cache_init(&bad_cache, bad_cfg));

    kv_cache_free(&cache);
    kv_cache_free(NULL);
    gpt2_free(&model);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_kv_cache_matches_full_forward_exact);
    return UNITY_END();
}
