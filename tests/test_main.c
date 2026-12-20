#include "unity.h"
#include "checkpoint.h"
#include "dataloader.h"
#include "tokenizer.h"
#include "utils.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Unit tests covering src/main.c (llm_run, run_train_mode, evaluate_validation,
 * run_generate_mode, inspect mode, resume, fine-tune, and error paths).
 * Linked against src/main.c compiled with -DLLM_NO_MAIN.
 */
extern int llm_run(int argc, char **argv);

static const char *TRAIN_BIN  = "build/test_main_train.bin";
static const char *VAL_BIN    = "build/test_main_val.bin";
static const char *TOK_BIN    = "build/test_main_tok.bin";
static const char *CKPT_PATH  = "build/test_main_run.ckpt";
static const char *EXPORT_BIN = "build/test_main_export.bin";
static const char *STOP_FILE  = "build/test_main_STOP";

static void create_test_assets(void) {
    /* Synthetic train & val shards (vocab 16) */
    const char *paths[2] = {TRAIN_BIN, VAL_BIN};
    for (int p = 0; p < 2; p++) {
        FILE *fp = FOPEN_CHECK(paths[p], "wb");
        int32_t hdr[256];
        memset(hdr, 0, sizeof(hdr));
        hdr[0] = LLMC_DATA_MAGIC;
        hdr[1] = LLMC_DATA_VERSION;
        hdr[2] = 128;
        FWRITE_CHECK(hdr, sizeof(int32_t), 256, fp);
        for (int i = 0; i < 128; i++) {
            uint16_t tok = (uint16_t)(i % 15);
            FWRITE_CHECK(&tok, sizeof(uint16_t), 1, fp);
        }
        fclose(fp);
    }

    /* Small 16-token tokenizer (eot = 15) */
    FILE *tf = FOPEN_CHECK(TOK_BIN, "wb");
    uint32_t thdr[256];
    memset(thdr, 0, sizeof(thdr));
    thdr[0] = LLMC_TOKENIZER_MAGIC;
    thdr[1] = 2;
    thdr[2] = 16;
    thdr[3] = 15;
    FWRITE_CHECK(thdr, sizeof(uint32_t), 256, tf);
    for (int i = 0; i < 16; i++) {
        char ch = (char)('a' + i);
        uint8_t len = 1;
        FWRITE_CHECK(&len, 1, 1, tf);
        FWRITE_CHECK(&ch, 1, 1, tf);
    }
    fclose(tf);
}

void setUp(void) {
    create_test_assets();
    remove(CKPT_PATH);
    remove(EXPORT_BIN);
    remove(STOP_FILE);
}

void tearDown(void) {
    remove(TRAIN_BIN);
    remove(VAL_BIN);
    remove(TOK_BIN);
    remove(CKPT_PATH);
    remove(EXPORT_BIN);
    remove(STOP_FILE);
}

static void test_main_train_val_sample_export_inspect_resume_and_generate(void) {
    /* 1. Train from scratch for 4 steps with val, sample, periodic save & export */
    char *train_argv[] = {
        "llm", "train", "--init-scratch",
        "--layers", "1", "--heads", "2", "--channels", "8",
        "--vocab-size", "16", "--max-seq-len", "32",
        "--train-data", (char *)TRAIN_BIN,
        "--val-data",   (char *)VAL_BIN,
        "--tokenizer",  (char *)TOK_BIN,
        "-B", "2", "-T", "8", "--steps", "4",
        "--val-every", "2", "--sample-every", "2", "--sample-tokens", "4",
        "--save-every", "2",
        "--checkpoint", (char *)CKPT_PATH,
        "--export",     (char *)EXPORT_BIN,
        "--stop-file",  (char *)STOP_FILE
    };
    TEST_ASSERT_EQUAL_INT(EXIT_SUCCESS,
                          llm_run((int)(sizeof(train_argv)/sizeof(train_argv[0])), train_argv));
    TEST_ASSERT_EQUAL_INT(1, llm_file_exists(CKPT_PATH));
    TEST_ASSERT_EQUAL_INT(1, llm_file_exists(EXPORT_BIN));

    /* 2. Inspect both .ckpt and .bin */
    char *ins_ckpt[] = {"llm", "inspect", (char *)CKPT_PATH};
    char *ins_bin[]  = {"llm", "inspect", (char *)EXPORT_BIN};
    TEST_ASSERT_EQUAL_INT(EXIT_SUCCESS, llm_run(3, ins_ckpt));
    TEST_ASSERT_EQUAL_INT(EXIT_SUCCESS, llm_run(3, ins_bin));

    /* 3. Resume training from .ckpt up to step 6 */
    char *resume_argv[] = {
        "llm", "train",
        "--resume", (char *)CKPT_PATH,
        "--train-data", (char *)TRAIN_BIN,
        "-B", "2", "-T", "8", "--steps", "6",
        "--checkpoint", (char *)CKPT_PATH,
        "--stop-file",  (char *)STOP_FILE
    };
    TEST_ASSERT_EQUAL_INT(EXIT_SUCCESS,
                          llm_run((int)(sizeof(resume_argv)/sizeof(resume_argv[0])), resume_argv));

    /* 4. Fine-tune from exported .bin weights (stopped immediately via stop-file!) */
    FILE *sf = FOPEN_CHECK(STOP_FILE, "wb");
    fclose(sf);
    char *ft_argv[] = {
        "llm", "train",
        "--model", (char *)EXPORT_BIN,
        "--train-data", (char *)TRAIN_BIN,
        "-B", "2", "-T", "8", "--steps", "10",
        "--checkpoint", (char *)CKPT_PATH,
        "--stop-file",  (char *)STOP_FILE
    };
    TEST_ASSERT_EQUAL_INT(EXIT_SUCCESS,
                          llm_run((int)(sizeof(ft_argv)/sizeof(ft_argv[0])), ft_argv));
    /* Stop-file must be cleaned up automatically */
    TEST_ASSERT_EQUAL_INT(0, llm_file_exists(STOP_FILE));

    /* 5. Generate text from .bin with prompt & tokenizer */
    char *gen_argv[] = {
        "llm", "generate",
        "--model", (char *)EXPORT_BIN,
        "--tokenizer", (char *)TOK_BIN,
        "--prompt", "abc",
        "--max-tokens", "6", "--temperature", "0.0"
    };
    TEST_ASSERT_EQUAL_INT(EXIT_SUCCESS,
                          llm_run((int)(sizeof(gen_argv)/sizeof(gen_argv[0])), gen_argv));
}

static void test_main_error_paths(void) {
    char *help_argv[] = {"llm", "--help"};
    TEST_ASSERT_EQUAL_INT(EXIT_SUCCESS, llm_run(2, help_argv));

    char *bad_cli[] = {"llm", "--invalid-flag"};
    TEST_ASSERT_EQUAL_INT(EXIT_FAILURE, llm_run(2, bad_cli));

    char *gen_no_model[] = {"llm", "generate"};
    TEST_ASSERT_EQUAL_INT(EXIT_FAILURE, llm_run(2, gen_no_model));

    char *train_no_data[] = {"llm", "train", "--init-scratch"};
    TEST_ASSERT_EQUAL_INT(EXIT_FAILURE, llm_run(3, train_no_data));

    char *train_no_src[] = {"llm", "train", "--train-data", (char *)TRAIN_BIN};
    TEST_ASSERT_EQUAL_INT(EXIT_FAILURE, llm_run(4, train_no_src));

    char *ins_bad[] = {"llm", "inspect", "build/missing_file.bin"};
    TEST_ASSERT_EQUAL_INT(EXIT_FAILURE, llm_run(3, ins_bad));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_main_train_val_sample_export_inspect_resume_and_generate);
    RUN_TEST(test_main_error_paths);
    return UNITY_END();
}
