#include "unity.h"
#include "bpe.h"
#include "utils.h"

static const char *TOK_FILE    = "build/test_bpe_tok.bin";
static const char *MERGES_FILE = "build/test_bpe_merges.txt";

void setUp(void) {
    FILE *fp = FOPEN_CHECK(TOK_FILE, "wb");
    uint32_t hdr[LLM_HEADER_INTS] = {0};
    hdr[HDR_MAGIC]          = LLMC_TOKENIZER_MAGIC;
    hdr[HDR_VERSION]        = LLMC_TOKENIZER_VERSION_V2;
    hdr[HDR_TOK_VOCAB_SIZE] = 261;
    hdr[HDR_TOK_EOT_TOKEN]  = 260;
    FWRITE_CHECK(hdr, sizeof(uint32_t), LLM_HEADER_INTS, fp);

    for (int b = 0; b < 256; b++) {
        uint8_t pair[2] = {1, (uint8_t)b};
        FWRITE_CHECK(pair, 1, 2, fp);
    }

    const char *extras[5] = {"he", "ll", "hell", " world", "<|endoftext|>"};
    for (int i = 0; i < 5; i++) {
        uint8_t len = (uint8_t)strlen(extras[i]);
        FWRITE_CHECK(&len, 1, 1, fp);
        FWRITE_CHECK(extras[i], 1, len, fp);
    }
    fclose(fp);

    FILE *mf = FOPEN_CHECK(MERGES_FILE, "w");
    fprintf(mf,
            "#version: 0.2\n"
            "h e\n"
            "l l\n"
            "he ll\n"
            "\xC4\xA0 w\n"
            "\xC4\xA0w o\n"
            "\xC4\xA0wo r\n"
            "\xC4\xA0wor l\n"
            "\xC4\xA0worl d\n");
    fclose(mf);
}

void tearDown(void) {
    remove(TOK_FILE);
    remove(MERGES_FILE);
}

static void test_bpe_exact_merges_and_contractions(void) {
    Tokenizer  tok;
    BPEEncoder bpe;
    TEST_ASSERT_EQUAL_INT(0, tokenizer_init(&tok, TOK_FILE));
    TEST_ASSERT_EQUAL_INT(0, bpe_init(&bpe, &tok, MERGES_FILE));
    TEST_ASSERT_EQUAL_INT(1, bpe.has_merges);

    int ids[32];
    TEST_ASSERT_EQUAL_INT(4, bpe_encode(&bpe, "hello world!", ids, 32));
    TEST_ASSERT_EQUAL_INT(258, ids[0]);
    TEST_ASSERT_EQUAL_INT('o', ids[1]);
    TEST_ASSERT_EQUAL_INT(259, ids[2]);
    TEST_ASSERT_EQUAL_INT('!', ids[3]);

    const char *complex = "it's 42  we're";
    int n2 = bpe_encode(&bpe, complex, ids, 32);
    char decoded[64] = {0};
    for (int i = 0; i < n2; i++) {
        strcat(decoded, tokenizer_decode(&tok, (uint32_t)ids[i]));
    }
    TEST_ASSERT_EQUAL_STRING(complex, decoded);

    bpe_free(&bpe);
    tokenizer_free(&tok);
}

static void test_bpe_hash_mode_without_merges_and_errors(void) {
    Tokenizer  tok;
    BPEEncoder bpe;
    BPEEncoder bad_bpe;

    TEST_ASSERT_EQUAL_INT(0, tokenizer_init(&tok, TOK_FILE));
    TEST_ASSERT_EQUAL_INT(0, bpe_init(&bpe, &tok, NULL));
    TEST_ASSERT_EQUAL_INT(0, bpe.has_merges);

    int ids[16];
    TEST_ASSERT_EQUAL_INT(3, bpe_encode(&bpe, "hello!", ids, 16));
    TEST_ASSERT_EQUAL_INT(258, ids[0]);
    TEST_ASSERT_EQUAL_INT('o', ids[1]);
    TEST_ASSERT_EQUAL_INT('!', ids[2]);
    bpe_free(&bpe);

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
