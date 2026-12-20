#include "unity.h"
#include "config.h"

/* Unit tests for include/config.h */

static void test_pad_vocab_size_aligns_up(void) {
    TEST_ASSERT_EQUAL_INT(50304, llm_pad_vocab_size(50257, 128));
    TEST_ASSERT_EQUAL_INT(256,   llm_pad_vocab_size(256, 64));
    TEST_ASSERT_EQUAL_INT(128,   llm_pad_vocab_size(65, 64));
    TEST_ASSERT_EQUAL_INT(1,     llm_pad_vocab_size(1, 1));
    TEST_ASSERT_EQUAL_INT(17,    llm_pad_vocab_size(17, 0));
    TEST_ASSERT_EQUAL_INT(17,    llm_pad_vocab_size(17, -4));
}

static void test_gpt2_config_valid_and_invalid_cases(void) {
    GPT2Config valid = {
        .max_seq_len = 1024, .vocab_size = 50257, .padded_vocab_size = 50304,
        .num_layers = 12, .num_heads = 12, .channels = 768
    };
    TEST_ASSERT_EQUAL_INT(1, gpt2_config_is_valid(&valid));
    TEST_ASSERT_EQUAL_INT(0, gpt2_config_is_valid(NULL));

    GPT2Config bad = valid;
    bad.max_seq_len = 0;
    TEST_ASSERT_EQUAL_INT(0, gpt2_config_is_valid(&bad));

    bad = valid;
    bad.vocab_size = 0;
    TEST_ASSERT_EQUAL_INT(0, gpt2_config_is_valid(&bad));

    bad = valid;
    bad.padded_vocab_size = valid.vocab_size - 1;
    TEST_ASSERT_EQUAL_INT(0, gpt2_config_is_valid(&bad));

    bad = valid;
    bad.num_layers = 0;
    TEST_ASSERT_EQUAL_INT(0, gpt2_config_is_valid(&bad));

    bad = valid;
    bad.num_heads = 0;
    TEST_ASSERT_EQUAL_INT(0, gpt2_config_is_valid(&bad));

    bad = valid;
    bad.channels = 0;
    TEST_ASSERT_EQUAL_INT(0, gpt2_config_is_valid(&bad));

    /* channels must be evenly divisible by num_heads */
    bad = valid;
    bad.channels = 770;
    TEST_ASSERT_EQUAL_INT(0, gpt2_config_is_valid(&bad));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_pad_vocab_size_aligns_up);
    RUN_TEST(test_gpt2_config_valid_and_invalid_cases);
    return UNITY_END();
}
