#include "unity.h"
#include "cli.h"
#include "test_helpers.h"
#include "utils.h"

enum {
    FLAG_TEST_LAYERS     = 6,
    FLAG_TEST_VOCAB      = 300,
    FLAG_TEST_BATCH_SIZE = 8,
    FLAG_TEST_SEQ_LEN    = 128,
    FLAG_TEST_GRAD_ACCUM = 4,
    FLAG_TEST_TOP_K      = 20,
    CONF_FILE_LAYERS     = 8,
    OVERRIDE_BATCH_SIZE  = 2,
    MAX_CLI_CASE_ARGS    = 6
};

static const uint64_t FLAG_TEST_SEED   = 777ULL;
static const float    FLAG_TEST_LR     = 0.001f;
static const float    OVERRIDE_LR      = 0.0002f;
static const float    LR_FLOAT_TOL     = 1e-6f;

static const char *TEMP_CLI_CONF = "build/test_cli.conf";

typedef struct {
    int         argc;
    const char *argv[MAX_CLI_CASE_ARGS];
} CliArgCase;

void setUp(void) {
    test_ensure_build_dir();
}

void tearDown(void) {
    remove(TEMP_CLI_CONF);
}

static void test_cli_defaults_and_usage_banner(void) {
    CLIOptions options = {0};
    cli_set_defaults(&options);
    cli_set_defaults(NULL);
    TEST_ASSERT_EQUAL_INT(LLM_MODE_TRAIN, options.mode);
    TEST_ASSERT_EQUAL_INT(LLM_DEFAULT_BATCH_SIZE, options.train_config.batch_size);
    TEST_ASSERT_EQUAL_STRING(LLM_DEFAULT_CHECKPOINT_PATH, options.paths.checkpoint_path);
    cli_print_usage("llm");
}

static void test_cli_parses_all_train_flags_and_short_aliases(void) {
    const char *const argv[] = {
        "llm", "train", "--init-scratch",
        "--layers", "6", "--heads", "6", "--channels", "192",
        "--vocab-size", "300", "--max-seq-len", "512",
        "--train-data", "d/train.bin", "--val-data", "d/val.bin",
        "--tokenizer", "d/tok.bin",
        "-B", "8", "-T", "128", "--grad-accum", "4", "--steps", "500",
        "--lr", "0.001", "--min-lr", "0.0001", "--warmup", "20",
        "--weight-decay", "0.05", "--grad-clip", "2.0",
        "--val-every", "10", "--sample-every", "50", "--sample-tokens", "32",
        "--save-every", "100", "--shuffle",
        "--checkpoint", "c/run.ckpt", "--export", "c/weights.bin",
        "--stop-file", "c/STOP", "--log-file", "c/metrics.csv",
        "--seed", "777"
    };

    CLIOptions options = {0};
    TEST_ASSERT_EQUAL_INT(LLM_CLI_PARSE_OK,
                          cli_parse((int)TEST_ARRAY_LEN(argv), argv, &options));
    TEST_ASSERT_EQUAL_INT(LLM_MODE_TRAIN, options.mode);
    TEST_ASSERT_TRUE(options.init_from_scratch);
    TEST_ASSERT_EQUAL_INT(FLAG_TEST_LAYERS, options.model_config.num_layers);
    TEST_ASSERT_EQUAL_INT(llm_pad_vocab_size(FLAG_TEST_VOCAB, LLM_VOCAB_ALIGN_SCRATCH),
                          options.model_config.padded_vocab_size);
    TEST_ASSERT_EQUAL_INT(FLAG_TEST_BATCH_SIZE, options.train_config.batch_size);
    TEST_ASSERT_EQUAL_INT(FLAG_TEST_SEQ_LEN, options.train_config.seq_len);
    TEST_ASSERT_EQUAL_INT(FLAG_TEST_GRAD_ACCUM, options.train_config.grad_accum_steps);
    TEST_ASSERT_TRUE(options.train_config.shuffle);
    TEST_ASSERT_FLOAT_WITHIN(LR_FLOAT_TOL, FLAG_TEST_LR, options.train_config.learning_rate);
    TEST_ASSERT_EQUAL_UINT64(FLAG_TEST_SEED, options.train_config.seed);
    TEST_ASSERT_EQUAL_STRING("c/metrics.csv", options.paths.log_file_path);
}

static void test_cli_preloads_config_file_and_applies_flag_overrides(void) {
    FILE *conf_file = FOPEN_CHECK(TEMP_CLI_CONF, "w");
    fputs("layers = 8\n"
          "batch_size = 16\n"
          "lr = 0.005\n"
          "shuffle = true\n"
          "checkpoint = from_conf.ckpt\n",
          conf_file);
    fclose(conf_file);

    const char *const argv[] = {
        "llm", "train", "--batch-size", "2", "--no-shuffle",
        "--config", TEMP_CLI_CONF, "--lr", "0.0002"
    };

    CLIOptions options = {0};
    TEST_ASSERT_EQUAL_INT(LLM_CLI_PARSE_OK,
                          cli_parse((int)TEST_ARRAY_LEN(argv), argv, &options));
    TEST_ASSERT_EQUAL_INT(CONF_FILE_LAYERS, options.model_config.num_layers);
    TEST_ASSERT_EQUAL_INT(OVERRIDE_BATCH_SIZE, options.train_config.batch_size);
    TEST_ASSERT_FALSE(options.train_config.shuffle);
    TEST_ASSERT_FLOAT_WITHIN(LR_FLOAT_TOL, OVERRIDE_LR, options.train_config.learning_rate);
    TEST_ASSERT_EQUAL_STRING("from_conf.ckpt", options.paths.checkpoint_path);
}

static void test_cli_generate_inspect_and_inspect_help_safety(void) {
    CLIOptions options = {0};

    const char *const gen_argv[] = {
        "llm", "generate", "--model", "m/gpt2.bin", "--resume", "c/r.ckpt",
        "--prompt", "Hello world", "--max-tokens", "64",
        "--temperature", "0.7", "--top-k", "20", "--top-p", "0.9"
    };
    TEST_ASSERT_EQUAL_INT(LLM_CLI_PARSE_OK,
                          cli_parse((int)TEST_ARRAY_LEN(gen_argv), gen_argv, &options));
    TEST_ASSERT_EQUAL_INT(LLM_MODE_GENERATE, options.mode);
    TEST_ASSERT_EQUAL_STRING("Hello world", options.prompt);
    TEST_ASSERT_EQUAL_INT(FLAG_TEST_TOP_K, options.sample_config.top_k);

    const char *const inspect_argv[] = {"llm", "inspect", "m/gpt2.bin"};
    TEST_ASSERT_EQUAL_INT(LLM_CLI_PARSE_OK,
                          cli_parse((int)TEST_ARRAY_LEN(inspect_argv), inspect_argv, &options));
    TEST_ASSERT_EQUAL_INT(LLM_MODE_INSPECT, options.mode);
    TEST_ASSERT_EQUAL_STRING("m/gpt2.bin", options.paths.model_path);

    const CliArgCase help_cases[] = {
        {1, {"llm"}},
        {2, {"llm", "--help"}},
        {2, {"llm", "-h"}},
        {3, {"llm", "train", "-h"}},
        {3, {"llm", "inspect", "--help"}},
        {3, {"llm", "inspect", "-h"}}
    };
    for (size_t idx = 0; idx < TEST_ARRAY_LEN(help_cases); idx++) {
        TEST_ASSERT_EQUAL_INT(LLM_CLI_PARSE_HELP,
                              cli_parse(help_cases[idx].argc, help_cases[idx].argv, &options));
        TEST_ASSERT_EQUAL_STRING("", options.paths.model_path);
    }
}

static void test_cli_rejects_unknown_commands_missing_values_and_bad_numbers(void) {
    CLIOptions options = {0};
    const CliArgCase error_cases[] = {
        {2, {"llm", "unknown_cmd"}},
        {2, {"llm", "inspect"}},
        {4, {"llm", "inspect", "a.bin", "extra"}},
        {3, {"llm", "train", "--no-such-flag"}},
        {3, {"llm", "train", "--lr"}},
        {3, {"llm", "train", "--prompt"}},
        {3, {"llm", "train", "--config"}},
        {4, {"llm", "train", "--config", "build/missing.conf"}},
        {4, {"llm", "train", "--lr", "abc"}}
    };
    for (size_t idx = 0; idx < TEST_ARRAY_LEN(error_cases); idx++) {
        TEST_ASSERT_EQUAL_INT(LLM_CLI_PARSE_ERROR,
                              cli_parse(error_cases[idx].argc, error_cases[idx].argv, &options));
    }
    TEST_ASSERT_EQUAL_INT(LLM_CLI_PARSE_ERROR, cli_parse(0, NULL, &options));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_cli_defaults_and_usage_banner);
    RUN_TEST(test_cli_parses_all_train_flags_and_short_aliases);
    RUN_TEST(test_cli_preloads_config_file_and_applies_flag_overrides);
    RUN_TEST(test_cli_generate_inspect_and_inspect_help_safety);
    RUN_TEST(test_cli_rejects_unknown_commands_missing_values_and_bad_numbers);
    return UNITY_END();
}
