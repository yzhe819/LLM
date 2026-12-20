#include "unity.h"
#include "cli.h"
#include "utils.h"

#include <stdio.h>

/* Unit tests covering every function & flag in src/cli/cli.c */

static const char *TMP_CONF = "build/test_cli.conf";

void tearDown(void) {
    remove(TMP_CONF);
}

static void test_cli_defaults_and_usage(void) {
    CLIOptions opts;
    cli_set_defaults(&opts);

    TEST_ASSERT_EQUAL_INT(MODE_TRAIN, opts.mode);
    TEST_ASSERT_EQUAL_INT(LLM_DEFAULT_BATCH_SIZE, opts.train_cfg.batch_size);
    TEST_ASSERT_EQUAL_INT(LLM_DEFAULT_SEQ_LEN,    opts.train_cfg.seq_len);
    TEST_ASSERT_EQUAL_INT(LLM_DEFAULT_MAX_STEPS,  opts.train_cfg.max_steps);
    TEST_ASSERT_EQUAL_STRING(LLM_DEFAULT_CHECKPOINT_PATH, opts.paths.checkpoint_path);
    TEST_ASSERT_EQUAL_STRING(LLM_DEFAULT_STOP_FILE_PATH,  opts.paths.stop_file_path);

    cli_print_usage("llm");
}

static void test_cli_parse_all_train_flags(void) {
    const char *argv[] = {
        "llm", "train",
        "--init-scratch",
        "--layers", "6", "--heads", "6", "--channels", "192",
        "--vocab-size", "300", "--max-seq-len", "512",
        "--train-data", "d/train.bin", "--val-data", "d/val.bin",
        "--tokenizer", "d/tok.bin",
        "-B", "8", "-T", "128", "--grad-accum", "4",
        "--steps", "500", "--lr", "0.001", "--min-lr", "0.0001",
        "--warmup", "20", "--weight-decay", "0.05", "--grad-clip", "2.0",
        "--val-every", "10", "--sample-every", "50", "--sample-tokens", "32",
        "--save-every", "100", "--shuffle",
        "--checkpoint", "c/run.ckpt", "--export", "c/weights.bin",
        "--stop-file", "c/STOP", "--log-file", "c/metrics.csv", "--seed", "777"
    };
    int argc = (int)(sizeof(argv) / sizeof(argv[0]));

    CLIOptions opts;
    TEST_ASSERT_EQUAL_INT(0, cli_parse(argc, argv, &opts));

    TEST_ASSERT_EQUAL_INT(MODE_TRAIN, opts.mode);
    TEST_ASSERT_EQUAL_INT(1,   opts.init_scratch);
    TEST_ASSERT_EQUAL_INT(6,   opts.model_cfg.num_layers);
    TEST_ASSERT_EQUAL_INT(6,   opts.model_cfg.num_heads);
    TEST_ASSERT_EQUAL_INT(192, opts.model_cfg.channels);
    TEST_ASSERT_EQUAL_INT(300, opts.model_cfg.vocab_size);
    TEST_ASSERT_EQUAL_INT(320, opts.model_cfg.padded_vocab_size);
    TEST_ASSERT_EQUAL_INT(512, opts.model_cfg.max_seq_len);

    TEST_ASSERT_EQUAL_STRING("d/train.bin",   opts.paths.train_data_path);
    TEST_ASSERT_EQUAL_STRING("d/val.bin",     opts.paths.val_data_path);
    TEST_ASSERT_EQUAL_STRING("d/tok.bin",     opts.paths.tokenizer_path);
    TEST_ASSERT_EQUAL_STRING("c/run.ckpt",    opts.paths.checkpoint_path);
    TEST_ASSERT_EQUAL_STRING("c/weights.bin", opts.paths.export_path);
    TEST_ASSERT_EQUAL_STRING("c/STOP",        opts.paths.stop_file_path);
    TEST_ASSERT_EQUAL_STRING("c/metrics.csv", opts.paths.log_file_path);

    TEST_ASSERT_EQUAL_INT(8,   opts.train_cfg.batch_size);
    TEST_ASSERT_EQUAL_INT(128, opts.train_cfg.seq_len);
    TEST_ASSERT_EQUAL_INT(4,   opts.train_cfg.grad_accum_steps);
    TEST_ASSERT_EQUAL_INT(500, opts.train_cfg.max_steps);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.001f,  opts.train_cfg.learning_rate);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.0001f, opts.train_cfg.min_learning_rate);
    TEST_ASSERT_EQUAL_INT(20,  opts.train_cfg.warmup_steps);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.05f,   opts.train_cfg.weight_decay);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 2.0f,    opts.train_cfg.max_grad_norm);
    TEST_ASSERT_EQUAL_INT(10,  opts.train_cfg.val_every);
    TEST_ASSERT_EQUAL_INT(50,  opts.train_cfg.sample_every);
    TEST_ASSERT_EQUAL_INT(32,  opts.train_cfg.sample_tokens);
    TEST_ASSERT_EQUAL_INT(100, opts.train_cfg.save_every);
    TEST_ASSERT_EQUAL_INT(1,   opts.train_cfg.shuffle);
    TEST_ASSERT_EQUAL_UINT64(777ULL, opts.train_cfg.seed);
}

static void test_cli_config_file_loaded_and_overridden_by_flags(void) {
    FILE *fp = FOPEN_CHECK(TMP_CONF, "w");
    fprintf(fp, "layers = 8\nbatch_size = 16\nlr = 0.005\nshuffle = 1\ncheckpoint = from_conf.ckpt\n");
    fclose(fp);

    /* CLI flag --batch-size passed BEFORE --config still overrides config file! */
    const char *argv[] = {
        "llm", "train", "--batch-size", "2", "--no-shuffle", "--config", TMP_CONF, "--lr", "0.0002"
    };
    CLIOptions opts;
    TEST_ASSERT_EQUAL_INT(0, cli_parse((int)(sizeof(argv)/sizeof(argv[0])), argv, &opts));

    TEST_ASSERT_EQUAL_INT(8, opts.model_cfg.num_layers);          /* from config file */
    TEST_ASSERT_EQUAL_INT(2, opts.train_cfg.batch_size);          /* overridden by CLI */
    TEST_ASSERT_EQUAL_INT(0, opts.train_cfg.shuffle);             /* overridden by --no-shuffle */
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.0002f, opts.train_cfg.learning_rate); /* overridden by CLI */
    TEST_ASSERT_EQUAL_STRING("from_conf.ckpt", opts.paths.checkpoint_path);
}

static void test_cli_parse_generate_inspect_help_and_errors(void) {
    CLIOptions opts;

    const char *gen_argv[] = {
        "llm", "generate",
        "--model", "m/gpt2.bin", "--resume", "c/r.ckpt",
        "--prompt", "Hello world",
        "--max-tokens", "64", "--temperature", "0.7", "--top-k", "20", "--top-p", "0.9"
    };
    TEST_ASSERT_EQUAL_INT(0, cli_parse((int)(sizeof(gen_argv)/sizeof(gen_argv[0])), gen_argv, &opts));
    TEST_ASSERT_EQUAL_INT(MODE_GENERATE, opts.mode);
    TEST_ASSERT_EQUAL_STRING("m/gpt2.bin",  opts.paths.model_path);
    TEST_ASSERT_EQUAL_STRING("c/r.ckpt",    opts.paths.resume_path);
    TEST_ASSERT_EQUAL_STRING("Hello world", opts.prompt);
    TEST_ASSERT_EQUAL_INT(64, opts.sample_cfg.max_new_tokens);
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, 0.7f, opts.sample_cfg.temperature);
    TEST_ASSERT_EQUAL_INT(20, opts.sample_cfg.top_k);
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, 0.9f, opts.sample_cfg.top_p);

    const char *ins_argv[] = {"llm", "inspect", "m/gpt2.bin"};
    TEST_ASSERT_EQUAL_INT(0, cli_parse(3, ins_argv, &opts));
    TEST_ASSERT_EQUAL_INT(MODE_INSPECT, opts.mode);
    TEST_ASSERT_EQUAL_STRING("m/gpt2.bin", opts.paths.model_path);

    const char *no_argv[]  = {"llm"};
    const char *hlp_argv[] = {"llm", "--help"};
    const char *sub_hlp[]  = {"llm", "train", "-h"};
    TEST_ASSERT_EQUAL_INT(1, cli_parse(1, no_argv, &opts));
    TEST_ASSERT_EQUAL_INT(1, cli_parse(2, hlp_argv, &opts));
    TEST_ASSERT_EQUAL_INT(1, cli_parse(3, sub_hlp, &opts));

    const char *bad_cmd[]     = {"llm", "unknown_cmd"};
    const char *bad_ins[]     = {"llm", "inspect"};
    const char *bad_flag[]    = {"llm", "train", "--no-such-flag"};
    const char *missing_val[] = {"llm", "train", "--lr"};
    const char *missing_cfg[] = {"llm", "train", "--config"};
    const char *bad_cfg[]     = {"llm", "train", "--config", "build/missing.conf"};
    const char *bad_num[]     = {"llm", "train", "--lr", "abc"};
    TEST_ASSERT_EQUAL_INT(-1, cli_parse(2, bad_cmd, &opts));
    TEST_ASSERT_EQUAL_INT(-1, cli_parse(2, bad_ins, &opts));
    TEST_ASSERT_EQUAL_INT(-1, cli_parse(3, bad_flag, &opts));
    TEST_ASSERT_EQUAL_INT(-1, cli_parse(3, missing_val, &opts));
    TEST_ASSERT_EQUAL_INT(-1, cli_parse(3, missing_cfg, &opts));
    TEST_ASSERT_EQUAL_INT(-1, cli_parse(4, bad_cfg, &opts));
    TEST_ASSERT_EQUAL_INT(-1, cli_parse(4, bad_num, &opts));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_cli_defaults_and_usage);
    RUN_TEST(test_cli_parse_all_train_flags);
    RUN_TEST(test_cli_config_file_loaded_and_overridden_by_flags);
    RUN_TEST(test_cli_parse_generate_inspect_help_and_errors);
    return UNITY_END();
}
