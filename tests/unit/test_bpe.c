#include "unity.h"
#include "bpe.h"
#include "utils.h"

#include <stdio.h>
#include <string.h>

/* Unit tests covering every function in src/data/bpe.c (hash-greedy + exact GPT-2 BPE merges) */

static const char *TOK_FILE    = "build/test_bpe_tok.bin";
static const char *MERGES_FILE = "build/test_bpe_merges.txt";

static void create_bpe_test_files(void) {
    /* 256 raw byte tokens [0..255] + merged tokens 256..260:
     *   256 = "he"
     *   257 = "ll"
     *   258 = "hell"
     *   259 = " world"
     *   260 = "<|endoftext|>"
     */
    FILE *fp = FOPEN_CHECK(TOK_FILE, "wb");
    uint32_t hdr[LLM_HEADER_INTS];
    memset(hdr, 0, sizeof(hdr));
    hdr[HDR_MAGIC]          = LLMC_TOKENIZER_MAGIC;
    hdr[HDR_VERSION]        = LLMC_TOKENIZER_VERSION_V2;
    hdr[HDR_TOK_VOCAB_SIZE] = 261;
    hdr[HDR_TOK_EOT_TOKEN]  = 260;
    FWRITE_CHECK(hdr, sizeof(uint32_t), LLM_HEADER_INTS, fp);

    for (int b = 0; b < 256; b++) {
        uint8_t len = 1;
        uint8_t ch = (uint8_t)b;
        FWRITE_CHECK(&len, 1, 1, fp);
        FWRITE_CHECK(&ch, 1, 1, fp);
    }
    const char *extras[5] = {"he", "ll", "hell", " world", "<|endoftext|>"};
    for (int i = 0; i < 5; i++) {
        uint8_t len = (uint8_t)strlen(extras[i]);
        FWRITE_CHECK(&len, 1, 1, fp);
        FWRITE_CHECK(extras[i], 1, len, fp);
    }
    fclose(fp);

    /* GPT-2 byte-to-unicode space is U+0120 = UTF-8 bytes 0xC4 0xA0 ("Ġ") */
    FILE *mf = FOPEN_CHECK(MERGES_FILE, "w");
    fprintf(mf, "#version: 0.2\n");
    fprintf(mf, "h e\n");
    fprintf(mf, "l l\n");
    fprintf(mf, "he ll\n");
    fprintf(mf, "\xC4\xA0 w\n");
    fprintf(mf, "\xC4\xA0w o\n");
    fprintf(mf, "\xC4\xA0wo r\n");
    fprintf(mf, "\xC4\xA0wor l\n");
    fprintf(mf, "\xC4\xA0worl d\n");
    fclose(mf);
}

void setUp(void) {
    create_bpe_test_files();
}

void tearDown(void) {
    remove(TOK_FILE);
    remove(MERGES_FILE);
}

static void test_bpe_exact_merges_and_contractions(void) {
    Tokenizer tok;
    TEST_ASSERT_EQUAL_INT(0, tokenizer_init(&tok, TOK_FILE));

    BPEEncoder bpe;
    TEST_ASSERT_EQUAL_INT(0, bpe_init(&bpe, &tok, MERGES_FILE));
    TEST_ASSERT_EQUAL_INT(1, bpe.has_merges);

    /* "hello world!" -> [258("hell"), 'o'(111), 259(" world"), '!'(33)] */
    int ids[32];
    int n = bpe_encode(&bpe, "hello world!", ids, 32);
    TEST_ASSERT_EQUAL_INT(4, n);
    TEST_ASSERT_EQUAL_INT(258,   ids[0]);
    TEST_ASSERT_EQUAL_INT('o',   ids[1]);
    TEST_ASSERT_EQUAL_INT(259,   ids[2]);
    TEST_ASSERT_EQUAL_INT('!',   ids[3]);

    /* Verify contractions, digits, and whitespace chunking round-trip cleanly */
    const char *complex = "it's 42  we're";
    int n2 = bpe_encode(&bpe, complex, ids, 32);
    TEST_ASSERT_GREATER_THAN(0, n2);
    char decoded[64] = {0};
    for (int i = 0; i < n2; i++) {
        strcat(decoded, tokenizer_decode(&tok, (uint32_t)ids[i]));
    }
    TEST_ASSERT_EQUAL_STRING(complex, decoded);

    bpe_free(&bpe);
    tokenizer_free(&tok);
}

static void test_bpe_hash_mode_without_merges_and_errors(void) {
    Tokenizer tok;
    TEST_ASSERT_EQUAL_INT(0, tokenizer_init(&tok, TOK_FILE));

    BPEEncoder bpe;
    TEST_ASSERT_EQUAL_INT(0, bpe_init(&bpe, &tok, NULL));
    TEST_ASSERT_EQUAL_INT(0, bpe.has_merges);

    int ids[16];
    int n = bpe_encode(&bpe, "hello!", ids, 16);
    TEST_ASSERT_EQUAL_INT(3, n);
    TEST_ASSERT_EQUAL_INT(258, ids[0]); /* "hell" */
    TEST_ASSERT_EQUAL_INT('o', ids[1]);
    TEST_ASSERT_EQUAL_INT('!', ids[2]);

    bpe_free(&bpe);

    /* Error cases */
    BPEEncoder bad_bpe;
    TEST_ASSERT_EQUAL_INT(-1, bpe_init(NULL, &tok, NULL));
    TEST_ASSERT_EQUAL_INT(-1, bpe_init(&bad_bpe, &tok, "build/no_merges.txt"));
    TEST_ASSERT_EQUAL_INT(0,  bpe_encode(NULL, "hi", ids, 8));

    bpe_free(NULL);
    tokenizer_free(&tok);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_bpe_exact_merges_and_contractions);
    RUN_TEST(test_bpe_hash_mode_without_merges_and_errors);
    return UNITY_END();
}
