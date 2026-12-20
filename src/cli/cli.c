#include "cli.h"
#include "utils.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Table-Driven Command-Line Argument Parser
 *
 * Precedence order:
 *   1. Built-in defaults from include/constants.h (via config_init_defaults)
 *   2. Runtime config file if `--config <file>` is provided (e.g. configs/default.conf)
 *   3. Explicit command-line flags (highest priority)
 */

typedef enum { OPT_STR, OPT_INT, OPT_FLOAT, OPT_SEED } OptKind;

typedef struct {
    const char *long_flag;
    const char *short_flag;
    OptKind     kind;
    void       *dst;
    size_t      dst_size;
} OptSpec;

void cli_set_defaults(CLIOptions *opts) {
    memset(opts, 0, sizeof(CLIOptions));
    opts->mode = MODE_TRAIN;
    config_init_defaults(&opts->model_cfg, &opts->train_cfg, &opts->sample_cfg, &opts->paths);
}

void cli_print_usage(const char *prog_name) {
    printf(
        "Modular llm.c — Clean GPT-2 Training & Inference in C11\n\n"
        "Usage:\n"
        "  %s train    [options]   Train from scratch, fine-tune an imported model, or resume\n"
        "  %s generate [options]   Generate text from a .bin model or .ckpt checkpoint\n"
        "  %s inspect  <file>      Inspect metadata of a .bin model or .ckpt checkpoint\n\n"
        "Config File:\n"
        "  --config <path>         Load key=value settings from a config file (e.g. %s)\n"
        "                          CLI flags passed after/before override config file values\n\n"
        "Model Source Options (pick one):\n"
        "  --model <path.bin>      Import a local or online-downloaded llm.c .bin model\n"
        "  --resume <path.ckpt>    Resume training (restores weights, AdamW state & data cursor)\n"
        "  --init-scratch          Create a new randomly initialized GPT-2 model\n\n"
        "Scratch Model Architecture (with --init-scratch):\n"
        "  --layers <L>            Transformer blocks (default: %d)\n"
        "  --heads <NH>            Attention heads (default: %d)\n"
        "  --channels <C>          Hidden embedding dimension (default: %d)\n"
        "  --vocab-size <V>        Vocabulary size (default: %d, padded to mult of %d)\n"
        "  --max-seq-len <T>       Maximum context length (default: %d)\n\n"
        "Data & Tokenizer Options:\n"
        "  --train-data <glob>     Training token shard(s) (.bin or wildcard, e.g. data/*.bin)\n"
        "  --val-data <glob>       Optional validation token shard(s) (.bin)\n"
        "  --shuffle               Shuffle batches deterministically each epoch (--no-shuffle off)\n"
        "  --tokenizer <file>      Optional llm.c tokenizer.bin for decoded sampling\n"
        "  --merges <file>         Optional HuggingFace merges.txt for exact C BPE encoding\n\n"
        "Training & Safe-Stop Options:\n"
        "  -B, --batch-size <int>  Micro-batch size (default: %d)\n"
        "  -T, --seq-len <int>     Sequence length per step (default: %d)\n"
        "  --grad-accum <int>      Micro-batches accumulated per update (default: %d)\n"
        "  --steps <int>           Total steps; 0 = train until Ctrl+C (default: %d)\n"
        "  --lr <float>            Peak learning rate (default: %.0e)\n"
        "  --min-lr <float>        Minimum LR after cosine decay (default: %.0e)\n"
        "  --warmup <int>          Linear warmup steps (default: %d)\n"
        "  --weight-decay <float>  AdamW weight decay (default: %.2f)\n"
        "  --grad-clip <float>     Max global grad norm; 0 = off (default: %.1f)\n"
        "  --val-every <int>       Evaluate validation loss every N steps (default: %d)\n"
        "  --sample-every <int>    Print a text sample every N steps (default: %d = off)\n"
        "  --sample-tokens <int>   Tokens generated per training sample (default: %d)\n"
        "  --save-every <int>      Auto-save resumable checkpoint every N steps (default: %d)\n"
        "  --checkpoint <path>     Resumable checkpoint path (default: %s)\n"
        "  --export <path.bin>     Also export standalone llm.c .bin weights when done/stopped\n"
        "  --stop-file <path>      Touch this file to stop cleanly (default: %s)\n"
        "  --log-file <path.csv>   Optional CSV file for step/loss metrics logging\n"
        "  --seed <uint64>         Random seed (default: %llu)\n\n"
        "Generation Options (with `generate`):\n"
        "  --prompt <text>         Prompt text to continue\n"
        "  --max-tokens <int>      Tokens to generate (default: %d)\n"
        "  --temperature <float>   Sampling temperature; 0 = greedy (default: %.1f)\n"
        "  --top-k <int>           Top-K cutoff; 0 = off (default: %d)\n"
        "  --top-p <float>         Top-P nucleus cutoff; 1.0 = off (default: %.2f)\n\n"
        "Safe Stop at Any Time:\n"
        "  Press Ctrl+C once during training to finish the current step, save a full\n"
        "  resumable checkpoint atomically, and exit cleanly. Resume anytime with --resume.\n",
        prog_name, prog_name, prog_name,
        LLM_DEFAULT_CONFIG_PATH,
        LLM_DEFAULT_NUM_LAYERS, LLM_DEFAULT_NUM_HEADS, LLM_DEFAULT_CHANNELS,
        LLM_DEFAULT_VOCAB_SIZE, LLM_VOCAB_ALIGN_SCRATCH, LLM_DEFAULT_MAX_SEQ_LEN,
        LLM_DEFAULT_BATCH_SIZE, LLM_DEFAULT_SEQ_LEN, LLM_DEFAULT_GRAD_ACCUM, LLM_DEFAULT_MAX_STEPS,
        LLM_DEFAULT_LEARNING_RATE, LLM_DEFAULT_MIN_LR, LLM_DEFAULT_WARMUP_STEPS,
        LLM_DEFAULT_WEIGHT_DECAY, LLM_DEFAULT_MAX_GRAD_NORM,
        LLM_DEFAULT_VAL_EVERY, LLM_DEFAULT_SAMPLE_EVERY, LLM_DEFAULT_SAMPLE_TOKENS,
        LLM_DEFAULT_SAVE_EVERY, LLM_DEFAULT_CHECKPOINT_PATH, LLM_DEFAULT_STOP_FILE_PATH,
        (unsigned long long)LLM_DEFAULT_TRAIN_SEED,
        LLM_DEFAULT_MAX_NEW_TOKENS, LLM_DEFAULT_TEMPERATURE,
        LLM_DEFAULT_TOP_K, LLM_DEFAULT_TOP_P);
}

static int flag_matches(const char *arg, const OptSpec *spec) {
    return (strcmp(arg, spec->long_flag) == 0)
        || (spec->short_flag && strcmp(arg, spec->short_flag) == 0);
}

int cli_parse(int argc, const char *const *argv, CLIOptions *opts) {
    cli_set_defaults(opts);

    if (argc < 2 || strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0) {
        cli_print_usage(argv[0]);
        return 1;
    }

    int start_idx = 1;
    if (strcmp(argv[1], "train") == 0) {
        opts->mode = MODE_TRAIN;
        start_idx = 2;
    } else if (strcmp(argv[1], "generate") == 0) {
        opts->mode = MODE_GENERATE;
        start_idx = 2;
    } else if (strcmp(argv[1], "inspect") == 0) {
        opts->mode = MODE_INSPECT;
        if (argc < 3) {
            fprintf(stderr, "[ERROR] Usage: %s inspect <model.bin | checkpoint.ckpt>\n", argv[0]);
            return -1;
        }
        if (llm_copy_str(opts->paths.model_path, sizeof(opts->paths.model_path), argv[2]) != 0) {
            fprintf(stderr, "[ERROR] Path too long: '%s'\n", argv[2]);
            return -1;
        }
        return 0;
    } else if (argv[1][0] != '-') {
        fprintf(stderr, "[ERROR] Unknown command '%s'. Expected train, generate, or inspect.\n", argv[1]);
        return -1;
    }

    /* Pre-pass: load --config <file> first so CLI flags always override it */
    for (int i = start_idx; i < argc; i++) {
        if (strcmp(argv[i], "--config") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[ERROR] Missing value after '--config'.\n");
                return -1;
            }
            if (llm_copy_str(opts->config_path, sizeof(opts->config_path), argv[++i]) != 0) {
                fprintf(stderr, "[ERROR] Config path too long.\n");
                return -1;
            }
            if (config_load_file(opts->config_path, &opts->model_cfg,
                                 &opts->train_cfg, &opts->sample_cfg, &opts->paths) != 0) {
                return -1;
            }
        }
    }

    const OptSpec specs[] = {
        {"--config",        NULL, OPT_STR,   opts->config_path,                  sizeof(opts->config_path)},
        {"--model",         NULL, OPT_STR,   opts->paths.model_path,             sizeof(opts->paths.model_path)},
        {"--resume",        NULL, OPT_STR,   opts->paths.resume_path,            sizeof(opts->paths.resume_path)},
        {"--train-data",    NULL, OPT_STR,   opts->paths.train_data_path,        sizeof(opts->paths.train_data_path)},
        {"--val-data",      NULL, OPT_STR,   opts->paths.val_data_path,          sizeof(opts->paths.val_data_path)},
        {"--tokenizer",     NULL, OPT_STR,   opts->paths.tokenizer_path,         sizeof(opts->paths.tokenizer_path)},
        {"--merges",        NULL, OPT_STR,   opts->paths.merges_path,            sizeof(opts->paths.merges_path)},
        {"--checkpoint",    NULL, OPT_STR,   opts->paths.checkpoint_path,        sizeof(opts->paths.checkpoint_path)},
        {"--export",        NULL, OPT_STR,   opts->paths.export_path,            sizeof(opts->paths.export_path)},
        {"--stop-file",     NULL, OPT_STR,   opts->paths.stop_file_path,         sizeof(opts->paths.stop_file_path)},
        {"--log-file",      NULL, OPT_STR,   opts->paths.log_file_path,          sizeof(opts->paths.log_file_path)},
        {"--prompt",        NULL, OPT_STR,   opts->prompt,                       sizeof(opts->prompt)},
        {"--layers",        NULL, OPT_INT,   &opts->model_cfg.num_layers,        0},
        {"--heads",         NULL, OPT_INT,   &opts->model_cfg.num_heads,         0},
        {"--channels",      NULL, OPT_INT,   &opts->model_cfg.channels,          0},
        {"--vocab-size",    NULL, OPT_INT,   &opts->model_cfg.vocab_size,        0},
        {"--max-seq-len",   NULL, OPT_INT,   &opts->model_cfg.max_seq_len,       0},
        {"--batch-size",    "-B", OPT_INT,   &opts->train_cfg.batch_size,        0},
        {"--seq-len",       "-T", OPT_INT,   &opts->train_cfg.seq_len,           0},
        {"--grad-accum",    NULL, OPT_INT,   &opts->train_cfg.grad_accum_steps,  0},
        {"--steps",         NULL, OPT_INT,   &opts->train_cfg.max_steps,         0},
        {"--warmup",        NULL, OPT_INT,   &opts->train_cfg.warmup_steps,      0},
        {"--val-every",     NULL, OPT_INT,   &opts->train_cfg.val_every,         0},
        {"--sample-every",  NULL, OPT_INT,   &opts->train_cfg.sample_every,      0},
        {"--sample-tokens", NULL, OPT_INT,   &opts->train_cfg.sample_tokens,     0},
        {"--save-every",    NULL, OPT_INT,   &opts->train_cfg.save_every,        0},
        {"--max-tokens",    NULL, OPT_INT,   &opts->sample_cfg.max_new_tokens,   0},
        {"--top-k",         NULL, OPT_INT,   &opts->sample_cfg.top_k,            0},
        {"--lr",            NULL, OPT_FLOAT, &opts->train_cfg.learning_rate,     0},
        {"--min-lr",        NULL, OPT_FLOAT, &opts->train_cfg.min_learning_rate, 0},
        {"--weight-decay",  NULL, OPT_FLOAT, &opts->train_cfg.weight_decay,      0},
        {"--grad-clip",     NULL, OPT_FLOAT, &opts->train_cfg.max_grad_norm,     0},
        {"--temperature",   NULL, OPT_FLOAT, &opts->sample_cfg.temperature,      0},
        {"--top-p",         NULL, OPT_FLOAT, &opts->sample_cfg.top_p,            0},
        {"--seed",          NULL, OPT_SEED,  opts,                               0}
    };
    const int num_specs = (int)(sizeof(specs) / sizeof(specs[0]));

    int vocab_explicit = 0;
    for (int i = start_idx; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            cli_print_usage(argv[0]);
            return 1;
        }
        if (strcmp(arg, "--init-scratch") == 0) {
            opts->init_scratch = 1;
            continue;
        }
        if (strcmp(arg, "--shuffle") == 0) {
            opts->train_cfg.shuffle = 1;
            continue;
        }
        if (strcmp(arg, "--no-shuffle") == 0) {
            opts->train_cfg.shuffle = 0;
            continue;
        }

        int matched = 0;
        for (int s = 0; s < num_specs; s++) {
            if (!flag_matches(arg, &specs[s])) continue;
            if (i + 1 >= argc) {
                fprintf(stderr, "[ERROR] Missing value after '%s'.\n", arg);
                return -1;
            }
            const char *val = argv[++i];
            int rc = 0;
            switch (specs[s].kind) {
                case OPT_STR:   rc = llm_copy_str((char *)specs[s].dst, specs[s].dst_size, val); break;
                case OPT_INT:   rc = llm_parse_int(val, (int *)specs[s].dst); break;
                case OPT_FLOAT: rc = llm_parse_float(val, (float *)specs[s].dst); break;
                case OPT_SEED: {
                    uint64_t seed = 0;
                    rc = llm_parse_u64(val, &seed);
                    if (rc == 0) {
                        opts->train_cfg.seed  = seed;
                        opts->sample_cfg.seed = seed;
                    }
                    break;
                }
            }
            if (rc != 0) {
                fprintf(stderr, "[ERROR] Invalid value '%s' for option '%s'.\n", val, arg);
                return -1;
            }
            if (strcmp(arg, "--vocab-size") == 0) vocab_explicit = 1;
            matched = 1;
            break;
        }
        if (!matched) {
            fprintf(stderr, "[ERROR] Unknown option: '%s'\n", arg);
            return -1;
        }
    }

    if (vocab_explicit) {
        opts->model_cfg.padded_vocab_size =
            llm_pad_vocab_size(opts->model_cfg.vocab_size, LLM_VOCAB_ALIGN_SCRATCH);
    }
    return 0;
}
