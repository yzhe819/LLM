#include "cli.h"
#include "utils.h"

#include <string.h>

/* CLI parser delegating shared option keys to config_set_kv() (single source of truth). */

typedef struct {
    const char *short_flag;
    const char *config_key;
} ShortFlagAlias;

typedef enum {
    SUBCOMMAND_PARSE_FLAGS = 0,
    SUBCOMMAND_DONE        = 1,
    SUBCOMMAND_HELP        = 2,
    SUBCOMMAND_ERROR       = -1
} SubcommandOutcome;

static const ShortFlagAlias SHORT_FLAG_ALIASES[] = {
    {"-B", "batch_size"},
    {"-T", "seq_len"}
};

void cli_set_defaults(CLIOptions *options) {
    if (!options) return;
    memset(options, 0, sizeof(CLIOptions));
    options->mode = LLM_MODE_TRAIN;
    config_init_defaults(&options->model_config, &options->train_config,
                         &options->sample_config, &options->paths);
}

void cli_print_usage(const char *program_name) {
    const char *prog = (program_name && program_name[0] != '\0') ? program_name : "./llm";
    printf(
        "Modular llm.c — Clean GPT-2 Training & Inference in C11\n"
        "%s\n"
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
        LLM_CLI_SEPARATOR_LINE, prog, prog, prog, LLM_DEFAULT_CONFIG_PATH,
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

static bool is_help_flag(const char *arg) {
    return arg != NULL && (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0);
}

static bool argv_requests_help(int argc, const char *const *argv, int start_index) {
    for (int index = start_index; index < argc; index++) {
        if (strcmp(argv[index], "--prompt") == 0 && index + 1 < argc) {
            index++;
            continue;
        }
        if (is_help_flag(argv[index])) return true;
    }
    return false;
}

/* Map CLI flag to canonical config key ("-B" -> "batch_size", "--top-k" -> "top_k"). */
static LlmStatus flag_to_config_key(const char *arg, char key[LLM_MAX_CONFIG_KEY_LEN]) {
    size_t alias_count = sizeof(SHORT_FLAG_ALIASES) / sizeof(SHORT_FLAG_ALIASES[0]);
    for (size_t index = 0; index < alias_count; index++) {
        if (strcmp(arg, SHORT_FLAG_ALIASES[index].short_flag) == 0) {
            return llm_copy_str(key, LLM_MAX_CONFIG_KEY_LEN,
                                SHORT_FLAG_ALIASES[index].config_key);
        }
    }

    if (strncmp(arg, "--", LLM_CLI_LONG_FLAG_PREFIX_LEN) != 0 ||
        arg[LLM_CLI_LONG_FLAG_PREFIX_LEN] == '\0') {
        return LLM_STATUS_ERROR;
    }

    const char *raw_name = arg + LLM_CLI_LONG_FLAG_PREFIX_LEN;
    size_t length = strlen(raw_name);
    if (length >= LLM_MAX_CONFIG_KEY_LEN) return LLM_STATUS_ERROR;

    for (size_t index = 0; index < length; index++) {
        key[index] = (raw_name[index] == '-') ? '_' : raw_name[index];
    }
    key[length] = '\0';
    return LLM_STATUS_OK;
}

static SubcommandOutcome parse_subcommand(int argc, const char *const *argv,
                                          CLIOptions *options, int *out_start_index) {
    *out_start_index = 1;
    if (strcmp(argv[1], "train") == 0) {
        options->mode    = LLM_MODE_TRAIN;
        *out_start_index = 2;
        return SUBCOMMAND_PARSE_FLAGS;
    }
    if (strcmp(argv[1], "generate") == 0) {
        options->mode    = LLM_MODE_GENERATE;
        *out_start_index = 2;
        return SUBCOMMAND_PARSE_FLAGS;
    }
    if (strcmp(argv[1], "inspect") == 0) {
        options->mode = LLM_MODE_INSPECT;
        for (int index = 2; index < argc; index++) {
            if (is_help_flag(argv[index])) return SUBCOMMAND_HELP;
        }
        if (argc != 3 ||
            llm_copy_str(options->paths.model_path, sizeof(options->paths.model_path),
                         argv[2]) != LLM_STATUS_OK) {
            fprintf(stderr,
                    "[ERROR] Usage: %s inspect <model.bin | checkpoint.ckpt>\n", argv[0]);
            return SUBCOMMAND_ERROR;
        }
        return SUBCOMMAND_DONE;
    }
    if (argv[1][0] != '-') {
        fprintf(stderr,
                "[ERROR] Unknown command '%s'. Expected train, generate, or inspect.\n",
                argv[1]);
        return SUBCOMMAND_ERROR;
    }
    return SUBCOMMAND_PARSE_FLAGS;
}

/* Pre-load --config files first so explicit CLI flags always override file values. */
static LlmStatus preload_config_files(int argc, const char *const *argv,
                                      int start_index, CLIOptions *options) {
    for (int index = start_index; index < argc; index++) {
        if (strcmp(argv[index], "--config") != 0) continue;

        if (index + 1 >= argc ||
            llm_copy_str(options->config_path, sizeof(options->config_path),
                         argv[index + 1]) != LLM_STATUS_OK) {
            fprintf(stderr, "[ERROR] Invalid or missing value after '--config'.\n");
            return LLM_STATUS_ERROR;
        }
        index++;

        if (config_load_file(options->config_path, &options->model_config,
                             &options->train_config, &options->sample_config,
                             &options->paths) != LLM_STATUS_OK) {
            return LLM_STATUS_ERROR;
        }
    }
    return LLM_STATUS_OK;
}

static LlmCliParseStatus parse_cli_flags(int argc, const char *const *argv,
                                         int start_index, CLIOptions *options) {
    for (int index = start_index; index < argc; index++) {
        const char *arg = argv[index];

        if (strcmp(arg, "--init-scratch") == 0) {
            options->init_from_scratch = true;
            continue;
        }
        if (strcmp(arg, "--shuffle") == 0) {
            options->train_config.shuffle = true;
            continue;
        }
        if (strcmp(arg, "--no-shuffle") == 0) {
            options->train_config.shuffle = false;
            continue;
        }
        if (strcmp(arg, "--config") == 0) {
            index++;
            continue;
        }
        if (strcmp(arg, "--prompt") == 0) {
            if (index + 1 >= argc ||
                llm_copy_str(options->prompt, sizeof(options->prompt),
                             argv[index + 1]) != LLM_STATUS_OK) {
                fprintf(stderr, "[ERROR] Invalid or missing value after '--prompt'.\n");
                return LLM_CLI_PARSE_ERROR;
            }
            index++;
            continue;
        }

        char key[LLM_MAX_CONFIG_KEY_LEN];
        if (flag_to_config_key(arg, key) != LLM_STATUS_OK || !config_has_key(key)) {
            fprintf(stderr, "[ERROR] Unknown option: '%s'\n", arg);
            return LLM_CLI_PARSE_ERROR;
        }
        if (index + 1 >= argc) {
            fprintf(stderr, "[ERROR] Missing value after '%s'.\n", arg);
            return LLM_CLI_PARSE_ERROR;
        }

        const char *value = argv[++index];
        if (config_set_kv(key, value, &options->model_config, &options->train_config,
                          &options->sample_config, &options->paths) != LLM_CONFIG_OK) {
            fprintf(stderr, "[ERROR] Invalid value '%s' for option '%s'.\n", value, arg);
            return LLM_CLI_PARSE_ERROR;
        }
    }
    return LLM_CLI_PARSE_OK;
}

LlmCliParseStatus cli_parse(int argc, const char *const *argv, CLIOptions *options) {
    if (argc <= 0 || !argv || !options) return LLM_CLI_PARSE_ERROR;

    cli_set_defaults(options);
    if (argc < 2 || is_help_flag(argv[1])) {
        cli_print_usage(argv[0]);
        return LLM_CLI_PARSE_HELP;
    }

    int start_index = 1;
    SubcommandOutcome subcommand = parse_subcommand(argc, argv, options, &start_index);
    if (subcommand == SUBCOMMAND_HELP) {
        cli_print_usage(argv[0]);
        return LLM_CLI_PARSE_HELP;
    }
    if (subcommand == SUBCOMMAND_DONE)  return LLM_CLI_PARSE_OK;
    if (subcommand == SUBCOMMAND_ERROR) return LLM_CLI_PARSE_ERROR;

    if (argv_requests_help(argc, argv, start_index)) {
        cli_print_usage(argv[0]);
        return LLM_CLI_PARSE_HELP;
    }
    if (preload_config_files(argc, argv, start_index, options) != LLM_STATUS_OK) {
        return LLM_CLI_PARSE_ERROR;
    }
    return parse_cli_flags(argc, argv, start_index, options);
}
