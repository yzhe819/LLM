#include "cli.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Command-Line Argument Parser
 *
 * Keeps CLI parsing completely isolated from training/inference logic.
 */

void cli_set_defaults(CLIOptions *opts) {
    memset(opts, 0, sizeof(CLIOptions));
    opts->mode = MODE_TRAIN;
    opts->init_scratch = 0;

    /* Default small scratch architecture (fast on CPU for experimentation) */
    opts->model_cfg.max_seq_len       = 256;
    opts->model_cfg.vocab_size        = 256;
    opts->model_cfg.padded_vocab_size = 256;
    opts->model_cfg.num_layers        = 4;
    opts->model_cfg.num_heads         = 4;
    opts->model_cfg.channels          = 128;

    snprintf(opts->checkpoint_path, sizeof(opts->checkpoint_path), "checkpoints/latest.ckpt");
    snprintf(opts->stop_file_path,  sizeof(opts->stop_file_path),  "checkpoints/STOP");

    /* Default training hyperparameters */
    opts->train_cfg.batch_size        = 4;
    opts->train_cfg.seq_len           = 64;
    opts->train_cfg.max_steps         = 100;
    opts->train_cfg.learning_rate     = 3e-4f;
    opts->train_cfg.min_learning_rate = 3e-5f;
    opts->train_cfg.warmup_steps      = 10;
    opts->train_cfg.beta1             = 0.9f;
    opts->train_cfg.beta2             = 0.999f;
    opts->train_cfg.eps               = 1e-8f;
    opts->train_cfg.weight_decay      = 0.01f;
    opts->train_cfg.max_grad_norm     = 1.0f;
    opts->train_cfg.val_every         = 20;
    opts->train_cfg.val_batches       = 4;
    opts->train_cfg.sample_every      = 0;
    opts->train_cfg.sample_tokens     = 64;
    opts->train_cfg.save_every        = 25;
    opts->train_cfg.seed              = 1337ULL;

    /* Default generation hyperparameters */
    opts->sample_cfg.max_new_tokens   = 128;
    opts->sample_cfg.temperature      = 0.8f;
    opts->sample_cfg.top_k            = 40;
    opts->sample_cfg.top_p            = 0.95f;
    opts->sample_cfg.seed             = 42ULL;
}

void cli_print_usage(const char *prog_name) {
    printf("Modular llm.c — Clean GPT-2 Training & Inference in C11\n\n");
    printf("Usage:\n");
    printf("  %s train    [options]   Train from scratch, fine-tune an imported model, or resume\n", prog_name);
    printf("  %s generate [options]   Generate text from a .bin model or .ckpt checkpoint\n", prog_name);
    printf("  %s inspect  <file>      Inspect metadata of a .bin model or .ckpt checkpoint\n\n", prog_name);

    printf("Model Source Options (pick one):\n");
    printf("  --model <path.bin>      Import a local or online-downloaded llm.c .bin model\n");
    printf("  --resume <path.ckpt>    Resume training (restores weights, AdamW state & data cursor)\n");
    printf("  --init-scratch          Create a new randomly initialized GPT-2 model\n\n");

    printf("Scratch Model Architecture (with --init-scratch):\n");
    printf("  --layers <L>            Number of transformer blocks (default: 4)\n");
    printf("  --heads <NH>            Number of attention heads (default: 4)\n");
    printf("  --channels <C>          Hidden embedding dimension (default: 128)\n");
    printf("  --vocab-size <V>        Vocabulary size (default: 256, auto-padded to multiple of 64)\n");
    printf("  --max-seq-len <T>       Maximum context length (default: 256)\n\n");

    printf("Data & Tokenizer Options:\n");
    printf("  --train-data <file>     Training token shard (.bin)\n");
    printf("  --val-data <file>       Optional validation token shard (.bin)\n");
    printf("  --tokenizer <file>      Optional llm.c tokenizer.bin for decoded sampling\n\n");

    printf("Training & Safe-Stop Options:\n");
    printf("  -B, --batch-size <int>  Batch size (default: 4)\n");
    printf("  -T, --seq-len <int>     Sequence length per step (default: 64)\n");
    printf("  --steps <int>           Total training steps; 0 = train until Ctrl+C (default: 100)\n");
    printf("  --lr <float>            Peak learning rate (default: 3e-4)\n");
    printf("  --min-lr <float>        Minimum LR after cosine decay (default: 3e-5)\n");
    printf("  --warmup <int>          Linear warmup steps (default: 10)\n");
    printf("  --weight-decay <float>  AdamW weight decay (default: 0.01)\n");
    printf("  --grad-clip <float>     Max global grad norm; 0 = off (default: 1.0)\n");
    printf("  --val-every <int>       Evaluate validation loss every N steps (default: 20)\n");
    printf("  --sample-every <int>    Print a text sample every N steps (default: 0 = off)\n");
    printf("  --save-every <int>      Auto-save resumable checkpoint every N steps (default: 25)\n");
    printf("  --checkpoint <path>     Resumable checkpoint output path (default: checkpoints/latest.ckpt)\n");
    printf("  --export <path.bin>     Also export standalone llm.c .bin weights when finished/stopped\n");
    printf("  --stop-file <path>      Touch this file to stop cleanly (default: checkpoints/STOP)\n");
    printf("  --seed <uint64>         Random seed (default: 1337)\n\n");

    printf("Generation Options (with `generate`):\n");
    printf("  --prompt <text>         Prompt text to continue\n");
    printf("  --max-tokens <int>      Tokens to generate (default: 128)\n");
    printf("  --temperature <float>   Sampling temperature; 0 = greedy (default: 0.8)\n");
    printf("  --top-k <int>           Top-K sampling cutoff; 0 = off (default: 40)\n");
    printf("  --top-p <float>         Top-P nucleus cutoff; 1.0 = off (default: 0.95)\n\n");

    printf("Safe Stop at Any Time:\n");
    printf("  Press Ctrl+C once during training to finish the current step, save a full\n");
    printf("  resumable checkpoint atomically, and exit cleanly. Resume anytime with --resume.\n");
}

static int require_arg(int i, int argc, const char *flag) {
    if (i + 1 >= argc) {
        fprintf(stderr, "[ERROR] Missing value after '%s'.\n", flag);
        return -1;
    }
    return 0;
}

int cli_parse(int argc, char **argv, CLIOptions *opts) {
    cli_set_defaults(opts);

    if (argc < 2) {
        cli_print_usage(argv[0]);
        return 1;
    }

    int start_idx = 1;
    if (strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0) {
        cli_print_usage(argv[0]);
        return 1;
    } else if (strcmp(argv[1], "train") == 0) {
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
        snprintf(opts->model_path, sizeof(opts->model_path), "%s", argv[2]);
        return 0;
    } else if (argv[1][0] != '-') {
        fprintf(stderr, "[ERROR] Unknown command '%s'. Expected train, generate, or inspect.\n", argv[1]);
        return -1;
    }

    int vocab_explicit = 0;

    for (int i = start_idx; i < argc; i++) {
        const char *arg = argv[i];

        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            cli_print_usage(argv[0]);
            return 1;
        } else if (strcmp(arg, "--model") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            snprintf(opts->model_path, sizeof(opts->model_path), "%s", argv[++i]);
        } else if (strcmp(arg, "--resume") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            snprintf(opts->resume_path, sizeof(opts->resume_path), "%s", argv[++i]);
        } else if (strcmp(arg, "--init-scratch") == 0) {
            opts->init_scratch = 1;
        } else if (strcmp(arg, "--layers") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            opts->model_cfg.num_layers = atoi(argv[++i]);
        } else if (strcmp(arg, "--heads") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            opts->model_cfg.num_heads = atoi(argv[++i]);
        } else if (strcmp(arg, "--channels") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            opts->model_cfg.channels = atoi(argv[++i]);
        } else if (strcmp(arg, "--vocab-size") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            opts->model_cfg.vocab_size = atoi(argv[++i]);
            vocab_explicit = 1;
        } else if (strcmp(arg, "--max-seq-len") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            opts->model_cfg.max_seq_len = atoi(argv[++i]);
        } else if (strcmp(arg, "--train-data") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            snprintf(opts->train_data_path, sizeof(opts->train_data_path), "%s", argv[++i]);
        } else if (strcmp(arg, "--val-data") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            snprintf(opts->val_data_path, sizeof(opts->val_data_path), "%s", argv[++i]);
        } else if (strcmp(arg, "--tokenizer") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            snprintf(opts->tokenizer_path, sizeof(opts->tokenizer_path), "%s", argv[++i]);
        } else if (strcmp(arg, "-B") == 0 || strcmp(arg, "--batch-size") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            opts->train_cfg.batch_size = atoi(argv[++i]);
        } else if (strcmp(arg, "-T") == 0 || strcmp(arg, "--seq-len") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            opts->train_cfg.seq_len = atoi(argv[++i]);
        } else if (strcmp(arg, "--steps") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            opts->train_cfg.max_steps = atoi(argv[++i]);
        } else if (strcmp(arg, "--lr") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            opts->train_cfg.learning_rate = (float)atof(argv[++i]);
        } else if (strcmp(arg, "--min-lr") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            opts->train_cfg.min_learning_rate = (float)atof(argv[++i]);
        } else if (strcmp(arg, "--warmup") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            opts->train_cfg.warmup_steps = atoi(argv[++i]);
        } else if (strcmp(arg, "--weight-decay") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            opts->train_cfg.weight_decay = (float)atof(argv[++i]);
        } else if (strcmp(arg, "--grad-clip") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            opts->train_cfg.max_grad_norm = (float)atof(argv[++i]);
        } else if (strcmp(arg, "--val-every") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            opts->train_cfg.val_every = atoi(argv[++i]);
        } else if (strcmp(arg, "--sample-every") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            opts->train_cfg.sample_every = atoi(argv[++i]);
        } else if (strcmp(arg, "--sample-tokens") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            opts->train_cfg.sample_tokens = atoi(argv[++i]);
        } else if (strcmp(arg, "--save-every") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            opts->train_cfg.save_every = atoi(argv[++i]);
        } else if (strcmp(arg, "--checkpoint") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            snprintf(opts->checkpoint_path, sizeof(opts->checkpoint_path), "%s", argv[++i]);
        } else if (strcmp(arg, "--export") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            snprintf(opts->export_path, sizeof(opts->export_path), "%s", argv[++i]);
        } else if (strcmp(arg, "--stop-file") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            snprintf(opts->stop_file_path, sizeof(opts->stop_file_path), "%s", argv[++i]);
        } else if (strcmp(arg, "--seed") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            uint64_t s = (uint64_t)strtoull(argv[++i], NULL, 10);
            opts->train_cfg.seed  = s;
            opts->sample_cfg.seed = s;
        } else if (strcmp(arg, "--prompt") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            snprintf(opts->prompt, sizeof(opts->prompt), "%s", argv[++i]);
        } else if (strcmp(arg, "--max-tokens") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            opts->sample_cfg.max_new_tokens = atoi(argv[++i]);
        } else if (strcmp(arg, "--temperature") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            opts->sample_cfg.temperature = (float)atof(argv[++i]);
        } else if (strcmp(arg, "--top-k") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            opts->sample_cfg.top_k = atoi(argv[++i]);
        } else if (strcmp(arg, "--top-p") == 0) {
            if (require_arg(i, argc, arg) != 0) return -1;
            opts->sample_cfg.top_p = (float)atof(argv[++i]);
        } else {
            fprintf(stderr, "[ERROR] Unknown option: '%s'\n", arg);
            return -1;
        }
    }

    if (vocab_explicit) {
        opts->model_cfg.padded_vocab_size = llm_pad_vocab_size(opts->model_cfg.vocab_size, 64);
    }

    return 0;
}
