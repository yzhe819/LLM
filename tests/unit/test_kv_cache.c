#include "unity.h"
#include "kv_cache.h"
#include "model.h"
#include "utils.h"

/* Unit tests covering src/model/kv_cache.c and incremental gpt2_forward_step() */

static void test_kv_cache_matches_full_forward_exact(void) {
    GPT2Config cfg = {
        .max_seq_len = 8, .vocab_size = 13, .padded_vocab_size = 16,
        .num_layers = 2, .num_heads = 2, .channels = 8
    };
    uint64_t rng = 2026ULL;
    GPT2 model;
    gpt2_init_random(&model, cfg, &rng);

    const int tokens[6] = {3, 7, 1, 12, 0, 5};
    TEST_ASSERT_EQUAL_INT(0, gpt2_forward(&model, tokens, NULL, 1, 6));

    KVCache cache;
    TEST_ASSERT_EQUAL_INT(0, kv_cache_init(&cache, cfg));
    TEST_ASSERT_EQUAL_INT(0, cache.seq_len);

    /* Every single position's incremental logits MUST match full gpt2_forward logits! */
    for (int pos = 0; pos < 6; pos++) {
        const float *step_logits = gpt2_forward_step(&model, &cache, tokens[pos], pos);
        TEST_ASSERT_NOT_NULL(step_logits);
        TEST_ASSERT_EQUAL_INT(pos + 1, cache.seq_len);

        const float *full_logits = model.acts.logits + (size_t)pos * (size_t)cfg.padded_vocab_size;
        TEST_ASSERT_EQUAL_FLOAT_ARRAY(full_logits, step_logits, (size_t)cfg.vocab_size, 1e-5f);
    }

    /* Reset & shift_left sliding window safety */
    kv_cache_shift_left(&cache);
    TEST_ASSERT_EQUAL_INT(5, cache.seq_len);
    const float *after_shift = gpt2_forward_step(&model, &cache, 2, 5);
    TEST_ASSERT_NOT_NULL(after_shift);
    TEST_ASSERT_FLOAT_IS_FINITE(after_shift[0]);

    kv_cache_reset(&cache);
    TEST_ASSERT_EQUAL_INT(0, cache.seq_len);

    /* Error guards */
    TEST_ASSERT_NULL(gpt2_forward_step(&model, &cache, -1, 0));
    TEST_ASSERT_NULL(gpt2_forward_step(&model, &cache, 99, 0));
    TEST_ASSERT_NULL(gpt2_forward_step(&model, &cache, 0, -1));
    TEST_ASSERT_NULL(gpt2_forward_step(&model, &cache, 0, cfg.max_seq_len));
    TEST_ASSERT_NULL(gpt2_forward_step(NULL, &cache, 0, 0));

    GPT2Config bad_cfg = {0};
    KVCache bad_cache;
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
