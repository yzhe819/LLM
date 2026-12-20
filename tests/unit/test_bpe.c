#include "unity.h"
#include "bpe.h"
#include "test_helpers.h"
#include "utils.h"

/* UTF-8 encoding of U+0120 ('Ġ'), OpenAI GPT-2's printable surrogate for ASCII space 0x20. */
#define GPT2_SPACE_UTF8 "\xC4\xA0"

enum {
    BPE_EXTRA_TOKEN_COUNT = 5,
    BPE_TOK_HE_ID         = 256,
    BPE_TOK_LL_ID         = 257,
    BPE_TOK_HELL_ID       = 258,
    BPE_TOK_SPACE_WORLD   = 259,
    BPE_TOK_EOT_ID        = 260,
    BPE_OUTPUT_CAPACITY   = 32,
    BPE_SHORT_CAPACITY    = 8,
    DECODED_BUFFER_SIZE   = 64,
    LONG_COMMENT_PAD_LEN  = 4600
};

static const char *BPE_TOK_PATH    = "build/test_bpe_tok.bin";
static const char *BPE_MERGES_PATH = "build/test_bpe_merges.txt";

void setUp(void) {
    test_ensure_build_dir();
    const char *const extra_pieces[BPE_EXTRA_TOKEN_COUNT] = {
        "he", "ll", "hell", " world", "<|endoftext|>"
    };
    test_write_byte_bpe_tokenizer(BPE_TOK_PATH, extra_pieces,
                                  BPE_EXTRA_TOKEN_COUNT, BPE_TOK_EOT_ID);

    FILE *merges_file = FOPEN_CHECK(BPE_MERGES_PATH, "w");
    fputs("#version: 0.2\n"
          "h e\n"
          "l l\n"
          "he ll\n"
          GPT2_SPACE_UTF8 " w\n"
          GPT2_SPACE_UTF8 "w o\n"
          GPT2_SPACE_UTF8 "wo r\n"
          GPT2_SPACE_UTF8 "wor l\n"
          GPT2_SPACE_UTF8 "worl d\n",
          merges_file);
    fclose(merges_file);
}

void tearDown(void) {
    remove(BPE_TOK_PATH);
    remove(BPE_MERGES_PATH);
}

static void test_bpe_exact_merges_and_contraction_roundtrip(void) {
    Tokenizer  tokenizer = {0};
    BPEEncoder encoder   = {0};
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, tokenizer_init(&tokenizer, BPE_TOK_PATH));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, bpe_init(&encoder, &tokenizer, BPE_MERGES_PATH));
    TEST_ASSERT_TRUE(encoder.has_merges);

    int token_ids[BPE_OUTPUT_CAPACITY] = {0};
    int num_hello = bpe_encode(&encoder, "hello world!", token_ids, BPE_OUTPUT_CAPACITY);
    TEST_ASSERT_EQUAL_INT(4, num_hello);
    TEST_ASSERT_EQUAL_INT(BPE_TOK_HELL_ID, token_ids[0]);
    TEST_ASSERT_EQUAL_INT('o', token_ids[1]);
    TEST_ASSERT_EQUAL_INT(BPE_TOK_SPACE_WORLD, token_ids[2]);
    TEST_ASSERT_EQUAL_INT('!', token_ids[3]);

    const char *contraction_text = "it's 42  we're";
    int num_tokens = bpe_encode(&encoder, contraction_text, token_ids, BPE_OUTPUT_CAPACITY);
    char decoded[DECODED_BUFFER_SIZE] = {0};
    size_t used = 0;
    for (int idx = 0; idx < num_tokens; idx++) {
        const char *piece = tokenizer_decode(&tokenizer, (uint32_t)token_ids[idx]);
        TEST_ASSERT_NOT_NULL(piece);
        int written = snprintf(decoded + used, sizeof(decoded) - used, "%s", piece);
        TEST_ASSERT_GREATER_OR_EQUAL(0, written);
        used += (size_t)written;
    }
    TEST_ASSERT_EQUAL_STRING(contraction_text, decoded);

    bpe_free(&encoder);
    tokenizer_free(&tokenizer);
}

static void test_bpe_ignores_long_comment_line_without_spurious_merge_split(void) {
    FILE *merges_file = FOPEN_CHECK(BPE_MERGES_PATH, "w");
    fputc('#', merges_file);
    for (int pos = 0; pos < LONG_COMMENT_PAD_LEN; pos++) {
        fputc('c', merges_file);
    }
    fputs(" l l\n"
          "h e\n",
          merges_file);
    fclose(merges_file);

    Tokenizer  tokenizer = {0};
    BPEEncoder encoder   = {0};
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, tokenizer_init(&tokenizer, BPE_TOK_PATH));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, bpe_init(&encoder, &tokenizer, BPE_MERGES_PATH));
    TEST_ASSERT_EQUAL_SIZE_T(1U, encoder.num_merges);

    int token_ids[BPE_SHORT_CAPACITY] = {0};
    int count = bpe_encode(&encoder, "hell", token_ids, BPE_SHORT_CAPACITY);
    TEST_ASSERT_EQUAL_INT(3, count);
    TEST_ASSERT_EQUAL_INT(BPE_TOK_HE_ID, token_ids[0]);
    TEST_ASSERT_EQUAL_INT('l', token_ids[1]);
    TEST_ASSERT_EQUAL_INT('l', token_ids[2]);

    bpe_free(&encoder);
    tokenizer_free(&tokenizer);
}

static void test_bpe_hash_longest_match_without_merges_and_error_guards(void) {
    Tokenizer  tokenizer   = {0};
    BPEEncoder encoder     = {0};
    BPEEncoder bad_encoder = {0};

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, tokenizer_init(&tokenizer, BPE_TOK_PATH));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, bpe_init(&encoder, &tokenizer, NULL));
    TEST_ASSERT_FALSE(encoder.has_merges);

    int token_ids[BPE_SHORT_CAPACITY] = {0};
    TEST_ASSERT_EQUAL_INT(3, bpe_encode(&encoder, "hello!", token_ids, BPE_SHORT_CAPACITY));
    TEST_ASSERT_EQUAL_INT(BPE_TOK_HELL_ID, token_ids[0]);
    TEST_ASSERT_EQUAL_INT('o', token_ids[1]);
    TEST_ASSERT_EQUAL_INT('!', token_ids[2]);
    bpe_free(&encoder);

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, bpe_init(NULL, &tokenizer, NULL));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR,
                          bpe_init(&bad_encoder, &tokenizer, "build/no_merges.txt"));
    TEST_ASSERT_EQUAL_INT(0, bpe_encode(NULL, "hi", token_ids, BPE_SHORT_CAPACITY));

    bpe_free(NULL);
    tokenizer_free(&tokenizer);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_bpe_exact_merges_and_contraction_roundtrip);
    RUN_TEST(test_bpe_ignores_long_comment_line_without_spurious_merge_split);
    RUN_TEST(test_bpe_hash_longest_match_without_merges_and_error_guards);
    return UNITY_END();
}
