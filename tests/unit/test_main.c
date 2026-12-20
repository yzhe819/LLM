#include "unity.h"
#include "cli.h"
#include "test_helpers.h"

#include <stdlib.h>

enum {
    MAIN_DATASET_TOKENS = 128,
    MAIN_VOCAB_SIZE     = 16,
    MAIN_EOT_TOKEN_ID   = 15,
    LOG_BUFFER_SIZE     = 1024,
    MAX_ERR_CASE_ARGS   = 8
};

static const char *MAIN_TRAIN_BIN  = "build/test_main_train.bin";
static const char *MAIN_VAL_BIN    = "build/test_main_val.bin";
static const char *MAIN_TOK_BIN    = "build/test_main_tok.bin";
static const char *MAIN_MERGES_TXT = "build/test_main_merges.txt";
static const char *MAIN_CKPT_PATH  = "build/test_main_run.ckpt";
static const char *MAIN_EXPORT_BIN = "build/test_main_export.bin";
static const char *MAIN_STOP_FILE  = "build/test_main_STOP";
static const char *MAIN_LOG_CSV    = "build/test_main_log.csv";

typedef struct {
    int         argc;
    const char *argv[MAX_ERR_CASE_ARGS];
} MainErrorCase;

void setUp(void) {
    test_ensure_build_dir();
    test_write_dataset_shard(MAIN_TRAIN_BIN, LLMC_DATA_VERSION,
                             MAIN_DATASET_TOKENS, MAIN_DATASET_TOKENS, 0, MAIN_EOT_TOKEN_ID);
    test_write_dataset_shard(MAIN_VAL_BIN, LLMC_DATA_VERSION,
                             MAIN_DATASET_TOKENS, MAIN_DATASET_TOKENS, 0, MAIN_EOT_TOKEN_ID);
    const char *const pieces[MAIN_VOCAB_SIZE] = {
        "a", "b", "c", "d", "e", "f", "g", "h",
        "i", "j", "k", "l", "m", "n", "ab", "<|eot|>"
    };
    test_write_dummy_tokenizer(MAIN_TOK_BIN, pieces, MAIN_VOCAB_SIZE, MAIN_EOT_TOKEN_ID);

    FILE *merges_file = FOPEN_CHECK(MAIN_MERGES_TXT, "w");
    fputs("#version: 0.2\n"
          "a b\n",
          merges_file);
    fclose(merges_file);

    remove(MAIN_CKPT_PATH);
    remove(MAIN_EXPORT_BIN);
    remove(MAIN_STOP_FILE);
    remove(MAIN_LOG_CSV);
}

void tearDown(void) {
    remove(MAIN_TRAIN_BIN);
    remove(MAIN_VAL_BIN);
    remove(MAIN_TOK_BIN);
    remove(MAIN_MERGES_TXT);
    remove(MAIN_CKPT_PATH);
    remove(MAIN_EXPORT_BIN);
    remove(MAIN_STOP_FILE);
    remove(MAIN_LOG_CSV);
}

static void run_tiny_scratch_train(void) {
    const char *const train_argv[] = {
        "llm", "train", "--init-scratch",
        "--layers", "1", "--heads", "2", "--channels", "8",
        "--vocab-size", "16", "--max-seq-len", "32",
        "--train-data", MAIN_TRAIN_BIN, "--val-data", MAIN_VAL_BIN, "--tokenizer", MAIN_TOK_BIN,
        "-B", "2", "-T", "8", "--steps", "4",
        "--val-every", "2", "--sample-every", "2", "--sample-tokens", "4", "--save-every", "2",
        "--checkpoint", MAIN_CKPT_PATH, "--export", MAIN_EXPORT_BIN,
        "--stop-file", MAIN_STOP_FILE, "--log-file", MAIN_LOG_CSV
    };
    TEST_ASSERT_EQUAL_INT(EXIT_SUCCESS, llm_run((int)TEST_ARRAY_LEN(train_argv), train_argv));
}

static void test_main_train_from_scratch_with_validation_sampling_and_export(void) {
    run_tiny_scratch_train();
    TEST_ASSERT_TRUE(llm_file_exists(MAIN_CKPT_PATH));
    TEST_ASSERT_TRUE(llm_file_exists(MAIN_EXPORT_BIN));
    TEST_ASSERT_TRUE(llm_file_exists(MAIN_LOG_CSV));

    char csv_contents[LOG_BUFFER_SIZE] = {0};
    test_read_file_to_buffer(MAIN_LOG_CSV, csv_contents, sizeof(csv_contents));
    TEST_ASSERT_NOT_NULL(strstr(csv_contents, "step,train_loss,val_loss"));
    TEST_ASSERT_NOT_NULL(strstr(csv_contents, "\n4,"));
}

static void test_main_resume_checkpoint_and_stop_file_graceful_halt(void) {
    run_tiny_scratch_train();

    const char *const resume_argv[] = {
        "llm", "train", "--resume", MAIN_CKPT_PATH, "--train-data", MAIN_TRAIN_BIN,
        "-B", "2", "-T", "8", "--grad-accum", "2", "--steps", "6", "--shuffle",
        "--checkpoint", MAIN_CKPT_PATH, "--stop-file", MAIN_STOP_FILE, "--log-file", MAIN_LOG_CSV
    };
    TEST_ASSERT_EQUAL_INT(EXIT_SUCCESS, llm_run((int)TEST_ARRAY_LEN(resume_argv), resume_argv));

    FILE *stop_file = FOPEN_CHECK(MAIN_STOP_FILE, "wb");
    fclose(stop_file);
    const char *const finetune_argv[] = {
        "llm", "train", "--model", MAIN_EXPORT_BIN, "--train-data", MAIN_TRAIN_BIN,
        "-B", "2", "-T", "8", "--steps", "10",
        "--checkpoint", MAIN_CKPT_PATH, "--stop-file", MAIN_STOP_FILE, "--log-file", MAIN_LOG_CSV
    };
    TEST_ASSERT_EQUAL_INT(EXIT_SUCCESS,
                          llm_run((int)TEST_ARRAY_LEN(finetune_argv), finetune_argv));
    TEST_ASSERT_FALSE(llm_file_exists(MAIN_STOP_FILE));
}

static void test_main_inspect_and_generate_with_tokenizer_and_bpe_merges(void) {
    run_tiny_scratch_train();

    const char *const inspect_ckpt[] = {"llm", "inspect", MAIN_CKPT_PATH};
    const char *const inspect_bin[]  = {"llm", "inspect", MAIN_EXPORT_BIN};
    TEST_ASSERT_EQUAL_INT(EXIT_SUCCESS, llm_run((int)TEST_ARRAY_LEN(inspect_ckpt), inspect_ckpt));
    TEST_ASSERT_EQUAL_INT(EXIT_SUCCESS, llm_run((int)TEST_ARRAY_LEN(inspect_bin), inspect_bin));

    const char *const gen_bpe_argv[] = {
        "llm", "generate", "--model", MAIN_EXPORT_BIN, "--tokenizer", MAIN_TOK_BIN,
        "--merges", MAIN_MERGES_TXT, "--prompt", "abc",
        "--max-tokens", "4", "--temperature", "0.0"
    };
    TEST_ASSERT_EQUAL_INT(EXIT_SUCCESS, llm_run((int)TEST_ARRAY_LEN(gen_bpe_argv), gen_bpe_argv));

    const char *const gen_raw_argv[] = {
        "llm", "generate", "--resume", MAIN_CKPT_PATH, "--max-tokens", "3", "--temperature", "0.0"
    };
    TEST_ASSERT_EQUAL_INT(EXIT_SUCCESS, llm_run((int)TEST_ARRAY_LEN(gen_raw_argv), gen_raw_argv));
}

static void test_main_fails_fast_on_invalid_val_data_tokenizer_or_orphan_prompt(void) {
    run_tiny_scratch_train();

    const char *const bad_val_argv[] = {
        "llm", "train", "--init-scratch", "--layers", "1", "--heads", "2", "--channels", "8",
        "--vocab-size", "16", "--max-seq-len", "32", "-B", "2", "-T", "8", "--steps", "1",
        "--train-data", MAIN_TRAIN_BIN, "--val-data", "build/missing_val.bin",
        "--checkpoint", MAIN_CKPT_PATH, "--stop-file", MAIN_STOP_FILE
    };
    TEST_ASSERT_EQUAL_INT(EXIT_FAILURE, llm_run((int)TEST_ARRAY_LEN(bad_val_argv), bad_val_argv));

    const char *const bad_train_tok_argv[] = {
        "llm", "train", "--init-scratch", "--layers", "1", "--heads", "2", "--channels", "8",
        "--vocab-size", "16", "--max-seq-len", "32", "-B", "2", "-T", "8", "--steps", "1",
        "--train-data", MAIN_TRAIN_BIN, "--tokenizer", "build/missing_tok.bin",
        "--checkpoint", MAIN_CKPT_PATH, "--stop-file", MAIN_STOP_FILE
    };
    TEST_ASSERT_EQUAL_INT(EXIT_FAILURE,
                          llm_run((int)TEST_ARRAY_LEN(bad_train_tok_argv), bad_train_tok_argv));

    const char *const bad_gen_tok_argv[] = {
        "llm", "generate", "--model", MAIN_EXPORT_BIN,
        "--tokenizer", "build/missing_tok.bin", "--max-tokens", "2"
    };
    TEST_ASSERT_EQUAL_INT(EXIT_FAILURE,
                          llm_run((int)TEST_ARRAY_LEN(bad_gen_tok_argv), bad_gen_tok_argv));

    const char *const prompt_without_tok_argv[] = {
        "llm", "generate", "--model", MAIN_EXPORT_BIN, "--prompt", "abc", "--max-tokens", "2"
    };
    TEST_ASSERT_EQUAL_INT(EXIT_FAILURE,
                          llm_run((int)TEST_ARRAY_LEN(prompt_without_tok_argv),
                                  prompt_without_tok_argv));

    const char *const bad_export_argv[] = {
        "llm", "train", "--init-scratch", "--layers", "1", "--heads", "2", "--channels", "8",
        "--vocab-size", "16", "--max-seq-len", "32", "-B", "2", "-T", "8", "--steps", "1",
        "--train-data", MAIN_TRAIN_BIN, "--export", "build/test_main_train.bin/blocked.bin",
        "--checkpoint", MAIN_CKPT_PATH, "--stop-file", MAIN_STOP_FILE
    };
    TEST_ASSERT_EQUAL_INT(EXIT_FAILURE,
                          llm_run((int)TEST_ARRAY_LEN(bad_export_argv), bad_export_argv));

    const char *const bad_merges_argv[] = {
        "llm", "generate", "--model", MAIN_EXPORT_BIN, "--tokenizer", MAIN_TOK_BIN,
        "--merges", "build/missing_merges.txt", "--prompt", "abc", "--max-tokens", "2"
    };
    TEST_ASSERT_EQUAL_INT(EXIT_FAILURE,
                          llm_run((int)TEST_ARRAY_LEN(bad_merges_argv), bad_merges_argv));
}

static void test_main_rejects_invalid_cli_flags_hyperparameters_and_missing_files(void) {
    const char *const help_argv[] = {"llm", "--help"};
    TEST_ASSERT_EQUAL_INT(EXIT_SUCCESS, llm_run((int)TEST_ARRAY_LEN(help_argv), help_argv));

    const MainErrorCase error_cases[] = {
        {2, {"llm", "--invalid-flag"}},
        {2, {"llm", "generate"}},
        {3, {"llm", "train", "--init-scratch"}},
        {4, {"llm", "train", "--train-data", MAIN_TRAIN_BIN}},
        {7, {"llm", "train", "--init-scratch", "--train-data", MAIN_TRAIN_BIN,
             "--grad-accum", "0"}},
        {7, {"llm", "train", "--init-scratch", "--train-data", MAIN_TRAIN_BIN,
             "--beta1", "1.0"}},
        {3, {"llm", "inspect", "build/missing_file.bin"}}
    };
    for (size_t idx = 0; idx < TEST_ARRAY_LEN(error_cases); idx++) {
        TEST_ASSERT_EQUAL_INT(EXIT_FAILURE,
                              llm_run(error_cases[idx].argc, error_cases[idx].argv));
    }
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_main_train_from_scratch_with_validation_sampling_and_export);
    RUN_TEST(test_main_resume_checkpoint_and_stop_file_graceful_halt);
    RUN_TEST(test_main_inspect_and_generate_with_tokenizer_and_bpe_merges);
    RUN_TEST(test_main_fails_fast_on_invalid_val_data_tokenizer_or_orphan_prompt);
    RUN_TEST(test_main_rejects_invalid_cli_flags_hyperparameters_and_missing_files);
    return UNITY_END();
}
