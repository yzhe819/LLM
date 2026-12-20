#include "unity.h"
#include "tokenizer.h"
#include "utils.h"

#include <stdio.h>
#include <string.h>

/* Unit tests covering every function in src/data/tokenizer.c */

static const char *TOK_V2  = "build/test_tok_v2.bin";
static const char *TOK_V1  = "build/test_tok_v1.bin";
static const char *TOK_BAD = "build/test_tok_bad.bin";

static void write_test_tokenizer(const char *path, uint32_t magic, uint32_t version,
                                 const char **pieces, uint32_t count, uint32_t eot) {
    FILE *fp = FOPEN_CHECK(path, "wb");
    uint32_t hdr[256];
    memset(hdr, 0, sizeof(hdr));
    hdr[0] = magic;
    hdr[1] = version;
    hdr[2] = count;
    hdr[3] = eot;
    FWRITE_CHECK(hdr, sizeof(uint32_t), 256, fp);
    for (uint32_t i = 0; i < count; i++) {
        uint8_t len = (uint8_t)strlen(pieces[i]);
        FWRITE_CHECK(&len, 1, 1, fp);
        if (len > 0) FWRITE_CHECK(pieces[i], 1, len, fp);
    }
    fclose(fp);
}

void tearDown(void) {
    remove(TOK_V2);
    remove(TOK_V1);
    remove(TOK_BAD);
}

static void test_tokenizer_v2_decode_encode_and_safe_print(void) {
    const char *pieces[6] = {"h", "e", "l", "o", "hello", "<|endoftext|>"};
    write_test_tokenizer(TOK_V2, LLMC_TOKENIZER_MAGIC, 2, pieces, 6, 5);

    Tokenizer tok;
    TEST_ASSERT_EQUAL_INT(0, tokenizer_init(&tok, TOK_V2));
    TEST_ASSERT_EQUAL_INT(1, tok.init_ok);
    TEST_ASSERT_EQUAL_UINT(6, tok.vocab_size);
    TEST_ASSERT_EQUAL_INT(5, tok.eot_token);

    /* Decode valid & out-of-range IDs */
    TEST_ASSERT_EQUAL_STRING("hello", tokenizer_decode(&tok, 4));
    TEST_ASSERT_NULL(tokenizer_decode(&tok, 99));
    TEST_ASSERT_NULL(tokenizer_decode(NULL, 0));

    /* Greedy longest-match should pick token 4 ("hello") before single chars,
     * and skip unknown character '!' cleanly */
    int out[8];
    int n = tokenizer_encode_greedy(&tok, "hello!he", out, 8);
    TEST_ASSERT_EQUAL_INT(3, n);
    TEST_ASSERT_EQUAL_INT(4, out[0]); /* "hello" */
    TEST_ASSERT_EQUAL_INT(0, out[1]); /* "h"     */
    TEST_ASSERT_EQUAL_INT(1, out[2]); /* "e"     */

    /* Respects max_tokens cap & handles NULL args safely */
    TEST_ASSERT_EQUAL_INT(1, tokenizer_encode_greedy(&tok, "hellohe", out, 1));
    TEST_ASSERT_EQUAL_INT(0, tokenizer_encode_greedy(NULL, "hi", out, 4));
    TEST_ASSERT_EQUAL_INT(0, tokenizer_encode_greedy(&tok, "hi", out, 0));

    /* Safe print: printable, multi-char, control byte (0x01 filtered), NULL/empty */
    tokenizer_safe_print(NULL);
    tokenizer_safe_print("");
    tokenizer_safe_print("\x01");
    tokenizer_safe_print(" ");

    tokenizer_free(&tok);
    TEST_ASSERT_EQUAL_INT(0, tok.init_ok);
    TEST_ASSERT_NULL(tokenizer_decode(&tok, 0));
    tokenizer_free(NULL);
}

static void test_tokenizer_v1_compat_and_error_cases(void) {
    const char *pieces[2] = {"a", "b"};
    write_test_tokenizer(TOK_V1, LLMC_TOKENIZER_MAGIC, 1, pieces, 2, 0);

    Tokenizer tok;
    TEST_ASSERT_EQUAL_INT(0, tokenizer_init(&tok, TOK_V1));
    TEST_ASSERT_EQUAL_INT(0, tok.eot_token);
    TEST_ASSERT_EQUAL_STRING("b", tokenizer_decode(&tok, 1));
    tokenizer_free(&tok);

    /* Missing file */
    TEST_ASSERT_EQUAL_INT(-1, tokenizer_init(&tok, "build/does_not_exist_tok.bin"));

    /* Bad magic */
    write_test_tokenizer(TOK_BAD, 123456, 2, pieces, 2, 0);
    TEST_ASSERT_EQUAL_INT(-1, tokenizer_init(&tok, TOK_BAD));

    /* Bad version */
    write_test_tokenizer(TOK_BAD, LLMC_TOKENIZER_MAGIC, 99, pieces, 2, 0);
    TEST_ASSERT_EQUAL_INT(-1, tokenizer_init(&tok, TOK_BAD));

    /* Truncated header */
    FILE *fp = FOPEN_CHECK(TOK_BAD, "wb");
    uint32_t tiny = LLMC_TOKENIZER_MAGIC;
    FWRITE_CHECK(&tiny, sizeof(uint32_t), 1, fp);
    fclose(fp);
    TEST_ASSERT_EQUAL_INT(-1, tokenizer_init(&tok, TOK_BAD));

    /* Truncated token body */
    fp = FOPEN_CHECK(TOK_BAD, "wb");
    uint32_t hdr[256];
    memset(hdr, 0, sizeof(hdr));
    hdr[0] = LLMC_TOKENIZER_MAGIC;
    hdr[1] = 2;
    hdr[2] = 5; /* claims 5 tokens, writes 0 */
    FWRITE_CHECK(hdr, sizeof(uint32_t), 256, fp);
    fclose(fp);
    TEST_ASSERT_EQUAL_INT(-1, tokenizer_init(&tok, TOK_BAD));

    /* Corrupt/huge vocab_size rejected before allocation (no OOM) */
    fp = FOPEN_CHECK(TOK_BAD, "wb");
    hdr[2] = 0xFFFFFFFFU;
    FWRITE_CHECK(hdr, sizeof(uint32_t), 256, fp);
    fclose(fp);
    TEST_ASSERT_EQUAL_INT(-1, tokenizer_init(&tok, TOK_BAD));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_tokenizer_v2_decode_encode_and_safe_print);
    RUN_TEST(test_tokenizer_v1_compat_and_error_cases);
    return UNITY_END();
}
