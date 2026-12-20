#include "cli.h"
#include "utils.h"

#include <string.h>

/* CLI parser delegating shared option keys to config_set_kv() (single source of truth). */

void cli_set_defaults(CLIOptions *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(CLIOptions));
    opts->mode = MODE_TRAIN;
    config_init_defaults(&opts->model_cfg, &opts->train_cfg,
                         &opts->sample_cfg, &opts->paths);
}

void cli_print_usage(const char *prog) {
    printf(
        "Modular llm.c — Clean GPT-2 Training & Inference in C11\n\n"
        "Usage:\n"
        "  %s train    [options]   Train from scratch, fine-tune, or resume\n"
        "  %s generate [options]   Generate text from a .bin model or .ckpt checkpoint\n"
        "  %s inspect  <file>      Inspect metadata of a .bin or .ckpt file\n\n"
        "Config & Model Source:\n"
        "  --config <path>         Load key=value config (e.g. %s); CLI flags override\n"
        "  --model <path.bin>      Load karpathy/llm.c .bin weights\n"
        "  --resume <path.ckpt>    Resume full checkpoint (weights + AdamW + data cursor)\n"
        "  --init-scratch          Randomly initialize new GPT-2 (--layers %d --heads %d\n"
        "                          --channels %d --vocab-size %d --max-seq-len %d)\n\n"
        "Data, Training & Safe-Stop:\n"
        "  --train-data <glob>     Train shard(s) (.bin or wildcard)   --val-data <glob>\n"
        "  --shuffle / --no-shuffle Deterministic epoch shuffle        --log-file <csv>\n"
        "  --tokenizer <file>      llm.c tokenizer.bin                 --merges <file>\n"
        "  -B/--batch-size <%d> -T/--seq-len <%d> --grad-accum <%d> --steps <%d> (0=Ctrl+C)\n"
        "  --lr <%.0e> --min-lr <%.0e> --warmup <%d> --weight-decay <%.2f> --grad-clip <%.1f>\n"
        "  --val-every <%d> --sample-every <%d> --sample-tokens <%d> --save-every <%d>\n"
        "  --checkpoint <%s> --export <path.bin> --stop-file <%s> --seed <%llu>\n\n"
        "Generation:\n"
        "  --prompt <text> --max-tokens <%d> --temperature <%.1f> --top-k <%d> --top-p <%.2f>\n",
        prog, prog, prog, LLM_DEFAULT_CONFIG_PATH,
        LLM_DEFAULT_NUM_LAYERS, LLM_DEFAULT_NUM_HEADS, LLM_DEFAULT_CHANNELS,
        LLM_DEFAULT_VOCAB_SIZE, LLM_DEFAULT_MAX_SEQ_LEN,
        LLM_DEFAULT_BATCH_SIZE, LLM_DEFAULT_SEQ_LEN,
        LLM_DEFAULT_GRAD_ACCUM, LLM_DEFAULT_MAX_STEPS,
        LLM_DEFAULT_LEARNING_RATE, LLM_DEFAULT_MIN_LR, LLM_DEFAULT_WARMUP_STEPS,
        LLM_DEFAULT_WEIGHT_DECAY, LLM_DEFAULT_MAX_GRAD_NORM,
        LLM_DEFAULT_VAL_EVERY, LLM_DEFAULT_SAMPLE_EVERY, LLM_DEFAULT_SAMPLE_TOKENS,
        LLM_DEFAULT_SAVE_EVERY, LLM_DEFAULT_CHECKPOINT_PATH, LLM_DEFAULT_STOP_FILE_PATH,
        (unsigned long long)LLM_DEFAULT_TRAIN_SEED,
        LLM_DEFAULT_MAX_NEW_TOKENS, LLM_DEFAULT_TEMPERATURE,
        LLM_DEFAULT_TOP_K, LLM_DEFAULT_TOP_P);
}

/* Map CLI flag to canonical config key ("-B" -> "batch_size", "--top-k" -> "top_k"). */
static int flag_to_key(const char *arg, char key[LLM_MAX_CONFIG_KEY_LEN]) {
    if (strcmp(arg, "-B") == 0) {
        return llm_copy_str(key, LLM_MAX_CONFIG_KEY_LEN, "batch_size");
    }
    if (strcmp(arg, "-T") == 0) {
        return llm_copy_str(key, LLM_MAX_CONFIG_KEY_LEN, "seq_len");
    }
    if (arg[0] != '-' || arg[1] != '-' || !arg[2]) return -1;

    size_t len = strlen(arg + 2);
    if (len >= LLM_MAX_CONFIG_KEY_LEN) return -1;

    for (size_t i = 0; i < len; i++) {
        key[i] = (arg[2 + i] == '-') ? '_' : arg[2 + i];
    }
    key[len] = '\0';
    return 0;
}

/* Parse subcommand (train / generate / inspect). Returns 0 to parse flags, 1 if done, -1 on error. */
static int parse_subcommand(int argc, const char *const *argv,
                            CLIOptions *opts, int *out_start) {
    *out_start = 1;
    if (strcmp(argv[1], "train") == 0) {
        opts->mode = MODE_TRAIN;
        *out_start = 2;
        return 0;
    }
    if (strcmp(argv[1], "generate") == 0) {
        opts->mode = MODE_GENERATE;
        *out_start = 2;
        return 0;
    }
    if (strcmp(argv[1], "inspect") == 0) {
        opts->mode = MODE_INSPECT;
        if (argc < 3 ||
            llm_copy_str(opts->paths.model_path, sizeof(opts->paths.model_path), argv[2]) != 0) {
            fprintf(stderr, "[ERROR] Usage: %s inspect <model.bin | checkpoint.ckpt>\n", argv[0]);
            return -1;
        }
        return 1;
    }
    if (argv[1][0] != '-') {
        fprintf(stderr,
                "[ERROR] Unknown command '%s'. Expected train, generate, or inspect.\n",
                argv[1]);
        return -1;
    }
    return 0;
}

/* Pre-load --config files first so explicit CLI flags always override file values. */
static int preload_config_files(int argc, const char *const *argv, int start, CLIOptions *opts) {
    for (int i = start; i < argc; i++) {
        if (strcmp(argv[i], "--config") != 0) continue;

        if (i + 1 >= argc ||
            llm_copy_str(opts->config_path, sizeof(opts->config_path), argv[i + 1]) != 0) {
            fprintf(stderr, "[ERROR] Invalid or missing value after '--config'.\n");
            return -1;
        }
        i++;

        if (config_load_file(opts->config_path, &opts->model_cfg,
                             &opts->train_cfg, &opts->sample_cfg, &opts->paths) != 0) {
            return -1;
        }
    }
    return 0;
}

int cli_parse(int argc, const char *const *argv, CLIOptions *opts) {
    if (argc <= 0 || !argv || !opts) return -1;

    cli_set_defaults(opts);
    if (argc < 2 || strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0) {
        cli_print_usage(argv[0]);
        return 1;
    }

    int start  = 1;
    int cmd_rc = parse_subcommand(argc, argv, opts, &start);
    if (cmd_rc != 0) {
        return (cmd_rc > 0) ? 0 : -1;
    }
    if (preload_config_files(argc, argv, start, opts) != 0) {
        return -1;
    }

    for (int i = start; i < argc; i++) {
        const char *arg = argv[i];

        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            cli_print_usage(argv[0]);
            return 1;
        }
        if (strcmp(arg, "--init-scratch") == 0) { opts->init_scratch = 1; continue; }
        if (strcmp(arg, "--shuffle") == 0)      { opts->train_cfg.shuffle = 1; continue; }
        if (strcmp(arg, "--no-shuffle") == 0)   { opts->train_cfg.shuffle = 0; continue; }
        if (strcmp(arg, "--config") == 0)       { i++; continue; }
        if (strcmp(arg, "--prompt") == 0) {
            if (i + 1 >= argc ||
                llm_copy_str(opts->prompt, sizeof(opts->prompt), argv[i + 1]) != 0) {
                fprintf(stderr, "[ERROR] Invalid or missing value after '--prompt'.\n");
                return -1;
            }
            i++;
            continue;
        }

        char key[LLM_MAX_CONFIG_KEY_LEN];
        if (flag_to_key(arg, key) != 0 ||
            config_set_kv(key, NULL, &opts->model_cfg, &opts->train_cfg,
                          &opts->sample_cfg, &opts->paths) != 0) {
            fprintf(stderr, "[ERROR] Unknown option: '%s'\n", arg);
            return -1;
        }
        if (i + 1 >= argc) {
            fprintf(stderr, "[ERROR] Missing value after '%s'.\n", arg);
            return -1;
        }

        const char *val = argv[++i];
        if (config_set_kv(key, val, &opts->model_cfg, &opts->train_cfg,
                          &opts->sample_cfg, &opts->paths) != 0) {
            fprintf(stderr, "[ERROR] Invalid value '%s' for option '%s'.\n", val, arg);
            return -1;
        }
    }

    return 0;
}
