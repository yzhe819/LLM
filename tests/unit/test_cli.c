#include "unity.h"
#include "cli.h"
#include "utils.h"

static const char *TMP_CONF = "build/test_cli.conf";

void tearDown(void) {
    remove(TMP_CONF);
}

static void test_cli_defaults_and_usage(void) {
    CLIOptions opts;
    cli_set_defaults(&opts);
    TEST_ASSERT_EQUAL_INT(MODE_TRAIN, opts.mode);
    TEST_ASSERT_EQUAL_INT(LLM_DEFAULT_BATCH_SIZE, opts.train_cfg.batch_size);
    TEST_ASSERT_EQUAL_STRING(LLM_DEFAULT_CHECKPOINT_PATH, opts.paths.checkpoint_path);
    cli_print_usage("llm");
}

static void test_cli_parse_all_train_flags(void) {
    const char *argv[] = {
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
    int argc = (int)(sizeof(argv) / sizeof(argv[0]));

    CLIOptions opts;
    TEST_ASSERT_EQUAL_INT(0, cli_parse(argc, argv, &opts));
    TEST_ASSERT_EQUAL_INT(MODE_TRAIN, opts.mode);
    TEST_ASSERT_EQUAL_INT(1, opts.init_scratch);
    TEST_ASSERT_EQUAL_INT(6, opts.model_cfg.num_layers);
    TEST_ASSERT_EQUAL_INT(320, opts.model_cfg.padded_vocab_size);
    TEST_ASSERT_EQUAL_INT(8, opts.train_cfg.batch_size);
    TEST_ASSERT_EQUAL_INT(128, opts.train_cfg.seq_len);
    TEST_ASSERT_EQUAL_INT(4, opts.train_cfg.grad_accum_steps);
    TEST_ASSERT_EQUAL_INT(1, opts.train_cfg.shuffle);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.001f, opts.train_cfg.learning_rate);
    TEST_ASSERT_EQUAL_UINT64(777ULL, opts.train_cfg.seed);
    TEST_ASSERT_EQUAL_STRING("c/metrics.csv", opts.paths.log_file_path);
}

static void test_cli_config_file_loaded_and_overridden_by_flags(void) {
    FILE *fp = FOPEN_CHECK(TMP_CONF, "w");
    fprintf(fp,
            "layers = 8\n"
            "batch_size = 16\n"
            "lr = 0.005\n"
            "shuffle = 1\n"
            "checkpoint = from_conf.ckpt\n");
    fclose(fp);

    const char *argv[] = {
        "llm", "train", "--batch-size", "2", "--no-shuffle",
        "--config", TMP_CONF, "--lr", "0.0002"
    };
    int argc = (int)(sizeof(argv) / sizeof(argv[0]));

    CLIOptions opts;
    TEST_ASSERT_EQUAL_INT(0, cli_parse(argc, argv, &opts));
    TEST_ASSERT_EQUAL_INT(8, opts.model_cfg.num_layers);
    TEST_ASSERT_EQUAL_INT(2, opts.train_cfg.batch_size);
    TEST_ASSERT_EQUAL_INT(0, opts.train_cfg.shuffle);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.0002f, opts.train_cfg.learning_rate);
    TEST_ASSERT_EQUAL_STRING("from_conf.ckpt", opts.paths.checkpoint_path);
}

static void test_cli_parse_generate_inspect_help_and_errors(void) {
    CLIOptions opts;

    const char *gen[] = {
        "llm", "generate", "--model", "m/gpt2.bin", "--resume", "c/r.ckpt",
        "--prompt", "Hello world", "--max-tokens", "64",
        "--temperature", "0.7", "--top-k", "20", "--top-p", "0.9"
    };
    int gen_argc = (int)(sizeof(gen) / sizeof(gen[0]));
    TEST_ASSERT_EQUAL_INT(0, cli_parse(gen_argc, gen, &opts));
    TEST_ASSERT_EQUAL_INT(MODE_GENERATE, opts.mode);
    TEST_ASSERT_EQUAL_STRING("Hello world", opts.prompt);
    TEST_ASSERT_EQUAL_INT(20, opts.sample_cfg.top_k);

    const char *ins[] = {"llm", "inspect", "m/gpt2.bin"};
    TEST_ASSERT_EQUAL_INT(0, cli_parse(3, ins, &opts));
    TEST_ASSERT_EQUAL_INT(MODE_INSPECT, opts.mode);

    const char *help1[] = {"llm"};
    const char *help2[] = {"llm", "--help"};
    const char *help3[] = {"llm", "train", "-h"};
    TEST_ASSERT_EQUAL_INT(1, cli_parse(1, help1, &opts));
    TEST_ASSERT_EQUAL_INT(1, cli_parse(2, help2, &opts));
    TEST_ASSERT_EQUAL_INT(1, cli_parse(3, help3, &opts));

    const char *err1[] = {"llm", "unknown_cmd"};
    const char *err2[] = {"llm", "inspect"};
    const char *err3[] = {"llm", "train", "--no-such-flag"};
    const char *err4[] = {"llm", "train", "--lr"};
    const char *err5[] = {"llm", "train", "--config"};
    const char *err6[] = {"llm", "train", "--config", "build/missing.conf"};
    const char *err7[] = {"llm", "train", "--lr", "abc"};

    TEST_ASSERT_EQUAL_INT(-1, cli_parse(2, err1, &opts));
    TEST_ASSERT_EQUAL_INT(-1, cli_parse(2, err2, &opts));
    TEST_ASSERT_EQUAL_INT(-1, cli_parse(3, err3, &opts));
    TEST_ASSERT_EQUAL_INT(-1, cli_parse(3, err4, &opts));
    TEST_ASSERT_EQUAL_INT(-1, cli_parse(3, err5, &opts));
    TEST_ASSERT_EQUAL_INT(-1, cli_parse(4, err6, &opts));
    TEST_ASSERT_EQUAL_INT(-1, cli_parse(4, err7, &opts));
    TEST_ASSERT_EQUAL_INT(-1, cli_parse(0, NULL, &opts));

    cli_set_defaults(NULL);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_cli_defaults_and_usage);
    RUN_TEST(test_cli_parse_all_train_flags);
    RUN_TEST(test_cli_config_file_loaded_and_overridden_by_flags);
    RUN_TEST(test_cli_parse_generate_inspect_help_and_errors);
    return UNITY_END();
}
