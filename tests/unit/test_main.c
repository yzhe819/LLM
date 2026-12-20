#include "unity.h"
#include "test_helpers.h"
#include "cli.h"

#include <stdlib.h>

static const char *TRAIN_BIN  = "build/test_main_train.bin";
static const char *VAL_BIN    = "build/test_main_val.bin";
static const char *TOK_BIN    = "build/test_main_tok.bin";
static const char *CKPT_PATH  = "build/test_main_run.ckpt";
static const char *EXPORT_BIN = "build/test_main_export.bin";
static const char *STOP_FILE  = "build/test_main_STOP";
static const char *LOG_CSV    = "build/test_main_log.csv";

void setUp(void) {
    test_write_dataset(TRAIN_BIN, LLMC_DATA_VERSION, 128, 128, 0, 15);
    test_write_dataset(VAL_BIN,   LLMC_DATA_VERSION, 128, 128, 0, 15);
    const char *pieces[16] = {
        "a", "b", "c", "d", "e", "f", "g", "h",
        "i", "j", "k", "l", "m", "n", "o", "p"
    };
    test_write_tokenizer(TOK_BIN, LLMC_TOKENIZER_MAGIC, LLMC_TOKENIZER_VERSION_V2, pieces, 16, 15);
    remove(CKPT_PATH);
    remove(EXPORT_BIN);
    remove(STOP_FILE);
    remove(LOG_CSV);
}

void tearDown(void) {
    remove(TRAIN_BIN);
    remove(VAL_BIN);
    remove(TOK_BIN);
    remove(CKPT_PATH);
    remove(EXPORT_BIN);
    remove(STOP_FILE);
    remove(LOG_CSV);
}

static void test_main_end_to_end_train_resume_stop_inspect_generate(void) {
    const char *train_argv[] = {
        "llm", "train", "--init-scratch",
        "--layers", "1", "--heads", "2", "--channels", "8",
        "--vocab-size", "16", "--max-seq-len", "32",
        "--train-data", TRAIN_BIN, "--val-data", VAL_BIN, "--tokenizer", TOK_BIN,
        "-B", "2", "-T", "8", "--steps", "4",
        "--val-every", "2", "--sample-every", "2", "--sample-tokens", "4", "--save-every", "2",
        "--checkpoint", CKPT_PATH, "--export", EXPORT_BIN,
        "--stop-file", STOP_FILE, "--log-file", LOG_CSV
    };
    int train_argc = (int)(sizeof(train_argv) / sizeof(train_argv[0]));
    TEST_ASSERT_EQUAL_INT(EXIT_SUCCESS, llm_run(train_argc, train_argv));
    TEST_ASSERT_EQUAL_INT(1, llm_file_exists(CKPT_PATH));
    TEST_ASSERT_EQUAL_INT(1, llm_file_exists(EXPORT_BIN));
    TEST_ASSERT_EQUAL_INT(1, llm_file_exists(LOG_CSV));

    const char *ins_ckpt[] = {"llm", "inspect", CKPT_PATH};
    const char *ins_bin[]  = {"llm", "inspect", EXPORT_BIN};
    TEST_ASSERT_EQUAL_INT(EXIT_SUCCESS, llm_run(3, ins_ckpt));
    TEST_ASSERT_EQUAL_INT(EXIT_SUCCESS, llm_run(3, ins_bin));

    const char *resume_argv[] = {
        "llm", "train", "--resume", CKPT_PATH, "--train-data", TRAIN_BIN,
        "-B", "2", "-T", "8", "--grad-accum", "2", "--steps", "6", "--shuffle",
        "--checkpoint", CKPT_PATH, "--stop-file", STOP_FILE, "--log-file", LOG_CSV
    };
    int resume_argc = (int)(sizeof(resume_argv) / sizeof(resume_argv[0]));
    TEST_ASSERT_EQUAL_INT(EXIT_SUCCESS, llm_run(resume_argc, resume_argv));

    FILE *sf = FOPEN_CHECK(STOP_FILE, "wb");
    fclose(sf);
    const char *finetune_argv[] = {
        "llm", "train", "--model", EXPORT_BIN, "--train-data", TRAIN_BIN,
        "-B", "2", "-T", "8", "--steps", "10",
        "--checkpoint", CKPT_PATH, "--stop-file", STOP_FILE, "--log-file", LOG_CSV
    };
    int finetune_argc = (int)(sizeof(finetune_argv) / sizeof(finetune_argv[0]));
    TEST_ASSERT_EQUAL_INT(EXIT_SUCCESS, llm_run(finetune_argc, finetune_argv));
    TEST_ASSERT_EQUAL_INT(0, llm_file_exists(STOP_FILE));

    const char *gen_argv[] = {
        "llm", "generate", "--model", EXPORT_BIN, "--tokenizer", TOK_BIN,
        "--prompt", "abc", "--max-tokens", "6", "--temperature", "0.0"
    };
    int gen_argc = (int)(sizeof(gen_argv) / sizeof(gen_argv[0]));
    TEST_ASSERT_EQUAL_INT(EXIT_SUCCESS, llm_run(gen_argc, gen_argv));
}

static void test_main_error_paths(void) {
    const char *help[]     = {"llm", "--help"};
    const char *bad_flag[] = {"llm", "--invalid-flag"};
    const char *gen_no[]   = {"llm", "generate"};
    const char *no_data[]  = {"llm", "train", "--init-scratch"};
    const char *no_src[]   = {"llm", "train", "--train-data", TRAIN_BIN};
    const char *bad_acc[]  = {
        "llm", "train", "--init-scratch", "--train-data", TRAIN_BIN, "--grad-accum", "0"
    };
    const char *bad_beta[] = {
        "llm", "train", "--init-scratch", "--train-data", TRAIN_BIN, "--beta1", "1.0"
    };
    const char *missing[]  = {"llm", "inspect", "build/missing_file.bin"};

    TEST_ASSERT_EQUAL_INT(EXIT_SUCCESS, llm_run(2, help));
    TEST_ASSERT_EQUAL_INT(EXIT_FAILURE, llm_run(2, bad_flag));
    TEST_ASSERT_EQUAL_INT(EXIT_FAILURE, llm_run(2, gen_no));
    TEST_ASSERT_EQUAL_INT(EXIT_FAILURE, llm_run(3, no_data));
    TEST_ASSERT_EQUAL_INT(EXIT_FAILURE, llm_run(4, no_src));
    TEST_ASSERT_EQUAL_INT(EXIT_FAILURE, llm_run(7, bad_acc));
    TEST_ASSERT_EQUAL_INT(EXIT_FAILURE, llm_run(7, bad_beta));
    TEST_ASSERT_EQUAL_INT(EXIT_FAILURE, llm_run(3, missing));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_main_end_to_end_train_resume_stop_inspect_generate);
    RUN_TEST(test_main_error_paths);
    return UNITY_END();
}
