#include "unity.h"
#include "test_helpers.h"
#include "tokenizer.h"

#include <unistd.h>

enum {
    V2_VOCAB_COUNT       = 6,
    V2_HELLO_TOKEN_ID    = 4,
    V2_EOT_TOKEN_ID      = 5,
    OUT_OF_RANGE_ID      = 99,
    OUT_OF_RANGE_EOT     = 999,
    GREEDY_OUT_CAPACITY  = 8,
    INVALID_TOK_MAGIC    = 123456U,
    INVALID_TOK_VERSION  = 99U,
    TRUNCATED_VOCAB_SIZE = 5U,
    CAPTURE_BUFFER_SIZE  = 256
};

static const char *TOK_V2_PATH      = "build/test_tok_v2.bin";
static const char *TOK_V1_PATH      = "build/test_tok_v1.bin";
static const char *TOK_CORRUPT_PATH = "build/test_tok_bad.bin";
static const char *STDOUT_CAP_PATH  = "build/test_tok_stdout.txt";

void setUp(void) {
    test_ensure_build_dir();
}

void tearDown(void) {
    remove(TOK_V2_PATH);
    remove(TOK_V1_PATH);
    remove(TOK_CORRUPT_PATH);
    remove(STDOUT_CAP_PATH);
}

static void test_tokenizer_v2_decode_and_greedy_longest_match_encode(void) {
    const char *const pieces[V2_VOCAB_COUNT] = {
        "h", "e", "l", "o", "hello", "<|endoftext|>"
    };
    test_write_dummy_tokenizer(TOK_V2_PATH, pieces, V2_VOCAB_COUNT, V2_EOT_TOKEN_ID);

    Tokenizer tokenizer = {0};
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, tokenizer_init(&tokenizer, TOK_V2_PATH));
    TEST_ASSERT_TRUE(tokenizer.is_initialized);
    TEST_ASSERT_EQUAL_UINT(V2_VOCAB_COUNT, tokenizer.vocab_size);
    TEST_ASSERT_EQUAL_INT(V2_EOT_TOKEN_ID, tokenizer.eot_token);
    TEST_ASSERT_EQUAL_STRING("hello", tokenizer_decode(&tokenizer, V2_HELLO_TOKEN_ID));
    TEST_ASSERT_NULL(tokenizer_decode(&tokenizer, OUT_OF_RANGE_ID));
    TEST_ASSERT_NULL(tokenizer_decode(NULL, 0));

    int encoded_ids[GREEDY_OUT_CAPACITY] = {0};
    int count = tokenizer_encode_greedy(&tokenizer, "hello!he", encoded_ids, GREEDY_OUT_CAPACITY);
    TEST_ASSERT_EQUAL_INT(3, count);
    TEST_ASSERT_EQUAL_INT(V2_HELLO_TOKEN_ID, encoded_ids[0]);
    TEST_ASSERT_EQUAL_INT(0, encoded_ids[1]);
    TEST_ASSERT_EQUAL_INT(1, encoded_ids[2]);
    TEST_ASSERT_EQUAL_INT(1, tokenizer_encode_greedy(&tokenizer, "hellohe", encoded_ids, 1));
    TEST_ASSERT_EQUAL_INT(0, tokenizer_encode_greedy(NULL, "hi", encoded_ids, GREEDY_OUT_CAPACITY));

    tokenizer_free(&tokenizer);
    tokenizer_free(NULL);
}

static void test_tokenizer_v1_eot_fallback_and_out_of_range_v2_eot_clamp(void) {
    const char *const minimal_pieces[] = {"a", "b"};
    uint32_t minimal_count = (uint32_t)TEST_ARRAY_LEN(minimal_pieces);

    test_write_tokenizer_with_header(TOK_V1_PATH, LLMC_TOKENIZER_MAGIC,
                                     LLMC_TOKENIZER_VERSION_V1, minimal_pieces,
                                     minimal_count, 0U);
    Tokenizer tokenizer = {0};
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, tokenizer_init(&tokenizer, TOK_V1_PATH));
    TEST_ASSERT_EQUAL_INT(LLM_FALLBACK_EOT_TOKEN, tokenizer.eot_token);
    tokenizer_free(&tokenizer);

    test_write_dummy_tokenizer(TOK_CORRUPT_PATH, minimal_pieces, minimal_count, OUT_OF_RANGE_EOT);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, tokenizer_init(&tokenizer, TOK_CORRUPT_PATH));
    TEST_ASSERT_EQUAL_INT(LLM_TOKEN_ID_NONE, tokenizer.eot_token);
    tokenizer_free(&tokenizer);
}

static void test_tokenizer_safe_print_blocks_controls_and_invalid_utf8_bytes(void) {
    fflush(stdout);
    int saved_stdout_fd = dup(STDOUT_FILENO);
    TEST_ASSERT_GREATER_OR_EQUAL(0, saved_stdout_fd);

    FILE *capture_file = FOPEN_CHECK(STDOUT_CAP_PATH, "wb");
    TEST_ASSERT_GREATER_OR_EQUAL(0, dup2(fileno(capture_file), STDOUT_FILENO));
    fclose(capture_file);

    const char *expected_valid = "hello\tworld\ncaf\xC3\xA9\xE2\x80\x94\xF0\x9F\x9A\x80";
    tokenizer_safe_print(NULL);
    tokenizer_safe_print("");
    tokenizer_safe_print("\x01");
    tokenizer_safe_print("\x7f");
    tokenizer_safe_print("\x80");
    tokenizer_safe_print("\xf7");
    tokenizer_safe_print("\xff");
    tokenizer_safe_print("\xC0\x80");
    tokenizer_safe_print("\xE2\x80");
    tokenizer_safe_print("\x1b[31mred\x1b[0m");
    tokenizer_safe_print("ok\rFAKE_OVERWRITE");
    tokenizer_safe_print(expected_valid);
    fflush(stdout);

    TEST_ASSERT_GREATER_OR_EQUAL(0, dup2(saved_stdout_fd, STDOUT_FILENO));
    close(saved_stdout_fd);

    char captured[CAPTURE_BUFFER_SIZE] = {0};
    test_read_file_to_buffer(STDOUT_CAP_PATH, captured, sizeof(captured));
    TEST_ASSERT_NULL(strchr(captured, '\x1b'));
    TEST_ASSERT_NULL(strchr(captured, '\r'));
    TEST_ASSERT_NULL(strchr(captured, '\xf7'));
    TEST_ASSERT_NULL(strchr(captured, '\xff'));
    TEST_ASSERT_EQUAL_STRING(expected_valid, captured);
}

static void test_tokenizer_rejects_missing_corrupt_and_truncated_files(void) {
    const char *const minimal_pieces[] = {"a", "b"};
    uint32_t minimal_count = (uint32_t)TEST_ARRAY_LEN(minimal_pieces);
    Tokenizer tokenizer = {0};

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, tokenizer_init(NULL, TOK_V1_PATH));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, tokenizer_init(&tokenizer, NULL));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, tokenizer_init(&tokenizer, "build/no_tok.bin"));

    test_write_tokenizer_with_header(TOK_CORRUPT_PATH, INVALID_TOK_MAGIC,
                                     LLMC_TOKENIZER_VERSION_V2, minimal_pieces, minimal_count, 0U);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, tokenizer_init(&tokenizer, TOK_CORRUPT_PATH));

    test_write_tokenizer_with_header(TOK_CORRUPT_PATH, LLMC_TOKENIZER_MAGIC,
                                     INVALID_TOK_VERSION, minimal_pieces, minimal_count, 0U);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, tokenizer_init(&tokenizer, TOK_CORRUPT_PATH));

    FILE *trunc_file = FOPEN_CHECK(TOK_CORRUPT_PATH, "wb");
    uint32_t header[LLM_HEADER_INTS] = {0};
    header[LLM_TOK_HDR_MAGIC]      = LLMC_TOKENIZER_MAGIC;
    header[LLM_TOK_HDR_VERSION]    = LLMC_TOKENIZER_VERSION_V2;
    header[LLM_TOK_HDR_VOCAB_SIZE] = TRUNCATED_VOCAB_SIZE;
    FWRITE_CHECK(header, sizeof(uint32_t), LLM_HEADER_INTS, trunc_file);
    fclose(trunc_file);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, tokenizer_init(&tokenizer, TOK_CORRUPT_PATH));

    FILE *huge_file = FOPEN_CHECK(TOK_CORRUPT_PATH, "wb");
    header[LLM_TOK_HDR_VOCAB_SIZE] = UINT32_MAX;
    FWRITE_CHECK(header, sizeof(uint32_t), LLM_HEADER_INTS, huge_file);
    fclose(huge_file);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, tokenizer_init(&tokenizer, TOK_CORRUPT_PATH));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_tokenizer_v2_decode_and_greedy_longest_match_encode);
    RUN_TEST(test_tokenizer_v1_eot_fallback_and_out_of_range_v2_eot_clamp);
    RUN_TEST(test_tokenizer_safe_print_blocks_controls_and_invalid_utf8_bytes);
    RUN_TEST(test_tokenizer_rejects_missing_corrupt_and_truncated_files);
    return UNITY_END();
}
