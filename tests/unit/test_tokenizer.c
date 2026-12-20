#include "unity.h"
#include "test_helpers.h"
#include "tokenizer.h"

static const char *TOK_V2  = "build/test_tok_v2.bin";
static const char *TOK_V1  = "build/test_tok_v1.bin";
static const char *TOK_BAD = "build/test_tok_bad.bin";

void tearDown(void) {
    remove(TOK_V2);
    remove(TOK_V1);
    remove(TOK_BAD);
}

static void test_tokenizer_v2_v1_encode_print_and_errors(void) {
    const char *pieces[6] = {"h", "e", "l", "o", "hello", "<|endoftext|>"};
    test_write_tokenizer(TOK_V2, LLMC_TOKENIZER_MAGIC, 2, pieces, 6, 5);

    Tokenizer tok;
    TEST_ASSERT_EQUAL_INT(0, tokenizer_init(&tok, TOK_V2));
    TEST_ASSERT_EQUAL_UINT(6, tok.vocab_size);
    TEST_ASSERT_EQUAL_INT(5, tok.eot_token);
    TEST_ASSERT_EQUAL_STRING("hello", tokenizer_decode(&tok, 4));
    TEST_ASSERT_NULL(tokenizer_decode(&tok, 99));
    TEST_ASSERT_NULL(tokenizer_decode(NULL, 0));

    int out[8];
    TEST_ASSERT_EQUAL_INT(3, tokenizer_encode_greedy(&tok, "hello!he", out, 8));
    TEST_ASSERT_EQUAL_INT(4, out[0]);
    TEST_ASSERT_EQUAL_INT(0, out[1]);
    TEST_ASSERT_EQUAL_INT(1, out[2]);
    TEST_ASSERT_EQUAL_INT(1, tokenizer_encode_greedy(&tok, "hellohe", out, 1));
    TEST_ASSERT_EQUAL_INT(0, tokenizer_encode_greedy(NULL, "hi", out, 4));

    tokenizer_safe_print(NULL);
    tokenizer_safe_print("");
    tokenizer_safe_print("\x01");
    tokenizer_safe_print(" ");
    tokenizer_free(&tok);
    tokenizer_free(NULL);

    /* v1 compatibility and out-of-range v2 eot safely clamped to -1. */
    const char *p2[2] = {"a", "b"};
    test_write_tokenizer(TOK_V1, LLMC_TOKENIZER_MAGIC, 1, p2, 2, 0);
    TEST_ASSERT_EQUAL_INT(0, tokenizer_init(&tok, TOK_V1));
    TEST_ASSERT_EQUAL_INT(0, tok.eot_token);
    tokenizer_free(&tok);

    test_write_tokenizer(TOK_BAD, LLMC_TOKENIZER_MAGIC, 2, p2, 2, 999);
    TEST_ASSERT_EQUAL_INT(0, tokenizer_init(&tok, TOK_BAD));
    TEST_ASSERT_EQUAL_INT(-1, tok.eot_token);
    tokenizer_free(&tok);

    /* Error cases: NULL, missing, bad magic, bad version, truncated, oversized vocab. */
    TEST_ASSERT_EQUAL_INT(-1, tokenizer_init(NULL, TOK_V1));
    TEST_ASSERT_EQUAL_INT(-1, tokenizer_init(&tok, NULL));
    TEST_ASSERT_EQUAL_INT(-1, tokenizer_init(&tok, "build/no_tok.bin"));

    test_write_tokenizer(TOK_BAD, 123456, 2, p2, 2, 0);
    TEST_ASSERT_EQUAL_INT(-1, tokenizer_init(&tok, TOK_BAD));

    test_write_tokenizer(TOK_BAD, LLMC_TOKENIZER_MAGIC, 99, p2, 2, 0);
    TEST_ASSERT_EQUAL_INT(-1, tokenizer_init(&tok, TOK_BAD));

    FILE *fp = FOPEN_CHECK(TOK_BAD, "wb");
    uint32_t hdr[LLM_HEADER_INTS] = {LLMC_TOKENIZER_MAGIC, 2, 5, 0};
    FWRITE_CHECK(hdr, sizeof(uint32_t), LLM_HEADER_INTS, fp);
    fclose(fp);
    TEST_ASSERT_EQUAL_INT(-1, tokenizer_init(&tok, TOK_BAD));

    fp = FOPEN_CHECK(TOK_BAD, "wb");
    hdr[HDR_TOK_VOCAB_SIZE] = 0xFFFFFFFFU;
    FWRITE_CHECK(hdr, sizeof(uint32_t), LLM_HEADER_INTS, fp);
    fclose(fp);
    TEST_ASSERT_EQUAL_INT(-1, tokenizer_init(&tok, TOK_BAD));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_tokenizer_v2_v1_encode_print_and_errors);
    return UNITY_END();
}
