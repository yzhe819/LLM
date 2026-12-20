#include "checkpoint.h"
#include "cli.h"
#include "dataloader.h"
#include "model.h"
#include "optimizer.h"
#include "sampler.h"
#include "signal_handler.h"
#include "tokenizer.h"
#include "utils.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * High-Level Entry Point
 *
 * Orchestrates three clean workflows:
 *   1. `inspect`  : Inspect metadata of any .bin model or .ckpt checkpoint.
 *   2. `generate` : Load any .bin model or .ckpt checkpoint and sample text.
 *   3. `train`    : Train from scratch, fine-tune an imported/online .bin model,
 *                   or resume a stopped .ckpt run — with safe Ctrl+C stop at any time.
 */

static float evaluate_validation(GPT2 *model, DataLoader *val_loader, int val_batches) {
    dataloader_reset(val_loader);
    int batches = val_batches;
    if ((size_t)batches > val_loader->num_batches) {
        batches = (int)val_loader->num_batches;
    }
    if (batches <= 0) batches = 1;

    float loss_sum = 0.0f;
    for (int i = 0; i < batches; i++) {
        dataloader_next_batch(val_loader);
        gpt2_forward(model, val_loader->inputs, val_loader->targets,
                     val_loader->batch_size, val_loader->seq_len);
        loss_sum += model->mean_loss;
    }
    return loss_sum / (float)batches;
}

static int run_generate_mode(const CLIOptions *opts) {
    const char *load_path = (opts->model_path[0] != '\0') ? opts->model_path : opts->resume_path;
    if (load_path[0] == '\0') {
        fprintf(stderr, "[ERROR] generate requires --model <path.bin> or --resume <path.ckpt>.\n");
        return EXIT_FAILURE;
    }

    GPT2 model;
    TrainingState ignored_state;
    CheckpointFormat fmt = CHECKPOINT_FORMAT_UNKNOWN;
    if (checkpoint_load_auto(&model, &ignored_state, load_path, &fmt) != 0) {
        return EXIT_FAILURE;
    }

    gpt2_print_summary(&model);

    Tokenizer tok;
    memset(&tok, 0, sizeof(tok));
    if (opts->tokenizer_path[0] != '\0') {
        if (tokenizer_init(&tok, opts->tokenizer_path) != 0) {
            fprintf(stderr, "[WARN] Proceeding without tokenizer (will print raw token IDs).\n");
        }
    }

    signal_handler_install(NULL);

    int prompt_tokens[1024];
    int prompt_len = 0;
    if (opts->prompt[0] != '\0') {
        if (tok.init_ok) {
            prompt_len = tokenizer_encode_greedy(&tok, opts->prompt, prompt_tokens, 1024);
        } else {
            fprintf(stderr, "[WARN] --prompt provided without --tokenizer; ignoring prompt text.\n");
        }
    }

    printf("\n--- Generated Output ---\n");
    sampler_generate(&model, tok.init_ok ? &tok : NULL,
                     prompt_tokens, prompt_len, &opts->sample_cfg);
    printf("--- End Output ---\n");

    tokenizer_free(&tok);
    gpt2_free(&model);
    return EXIT_SUCCESS;
}

static int run_train_mode(const CLIOptions *opts) {
    if (opts->train_data_path[0] == '\0') {
        fprintf(stderr, "[ERROR] train requires --train-data <train.bin>.\n");
        return EXIT_FAILURE;
    }

    /* 1. Initialize or import model */
    GPT2 model;
    TrainingState state;
    memset(&state, 0, sizeof(state));
    state.rng_state = opts->train_cfg.seed;
    state.last_loss = -1.0f;

    if (opts->resume_path[0] != '\0') {
        printf("[INIT] Resuming training from checkpoint: %s\n", opts->resume_path);
        CheckpointFormat fmt = CHECKPOINT_FORMAT_UNKNOWN;
        if (checkpoint_load_auto(&model, &state, opts->resume_path, &fmt) != 0) {
            return EXIT_FAILURE;
        }
        if (fmt == CHECKPOINT_FORMAT_LLMC_WEIGHTS) {
            printf("[INFO] Loaded weights-only file (.bin); starting fresh optimizer state.\n");
            state.rng_state = opts->train_cfg.seed;
        } else {
            printf("[INIT] Restored step=%d, last_loss=%.6f, dataset_cursor=%llu\n",
                   state.step, state.last_loss, (unsigned long long)state.data_pos);
        }
    } else if (opts->model_path[0] != '\0') {
        printf("[INIT] Importing model weights for fine-tuning: %s\n", opts->model_path);
        if (checkpoint_load_weights(&model, opts->model_path) != 0) {
            return EXIT_FAILURE;
        }
    } else if (opts->init_scratch) {
        printf("[INIT] Initializing fresh GPT-2 model from scratch (seed=%llu)\n",
               (unsigned long long)state.rng_state);
        gpt2_init_random(&model, opts->model_cfg, &state.rng_state);
    } else {
        fprintf(stderr, "[ERROR] Specify a model source: --init-scratch, --model <file.bin>, or --resume <file.ckpt>.\n");
        return EXIT_FAILURE;
    }

    gpt2_print_summary(&model);

    /* 2. Open training (and optional validation) dataloaders */
    int B = opts->train_cfg.batch_size;
    int T = opts->train_cfg.seq_len;
    if (T > model.config.max_seq_len) {
        fprintf(stderr, "[ERROR] seq_len (%d) exceeds model max_seq_len (%d).\n",
                T, model.config.max_seq_len);
        gpt2_free(&model);
        return EXIT_FAILURE;
    }

    DataLoader train_loader;
    if (dataloader_init(&train_loader, opts->train_data_path, B, T) != 0) {
        gpt2_free(&model);
        return EXIT_FAILURE;
    }
    if (state.data_pos > 0) {
        dataloader_seek(&train_loader, (size_t)state.data_pos);
    }
    printf("Training Data     : %s (%zu tokens, %zu batches/epoch)\n",
           train_loader.filepath, train_loader.num_tokens, train_loader.num_batches);

    DataLoader val_loader;
    int has_val = 0;
    if (opts->val_data_path[0] != '\0') {
        if (dataloader_init(&val_loader, opts->val_data_path, B, T) == 0) {
            has_val = 1;
            printf("Validation Data   : %s (%zu tokens)\n",
                   val_loader.filepath, val_loader.num_tokens);
        }
    }

    Tokenizer tok;
    memset(&tok, 0, sizeof(tok));
    if (opts->tokenizer_path[0] != '\0') {
        tokenizer_init(&tok, opts->tokenizer_path);
    }

    /* 3. Arm graceful interrupt controller (Ctrl+C, SIGTERM, or stop-file) */
    signal_handler_install(opts->stop_file_path);

    printf("Checkpoint Path   : %s (auto-save every %d steps & on stop)\n",
           opts->checkpoint_path, opts->train_cfg.save_every);
    if (opts->stop_file_path[0] != '\0') {
        printf("Safe Stop         : Press Ctrl+C anytime, or `touch %s`\n", opts->stop_file_path);
    } else {
        printf("Safe Stop         : Press Ctrl+C anytime to stop and save\n");
    }
    printf("------------------------------------------------------------------------\n");

    /* 4. Main Training Loop */
    int max_steps = opts->train_cfg.max_steps;
    int stopped_early = 0;

    while (max_steps == 0 || state.step < max_steps) {
        if (signal_stop_requested()) {
            stopped_early = 1;
            break;
        }

        double t0 = llm_time_sec();
        int next_step = state.step + 1;

        /* Optional periodic validation */
        if (has_val && opts->train_cfg.val_every > 0 &&
            (state.step == 0 || (state.step % opts->train_cfg.val_every == 0))) {
            float val_loss = evaluate_validation(&model, &val_loader, opts->train_cfg.val_batches);
            printf("[VAL]  step %5d | val_loss %.6f\n", state.step, val_loss);
            fflush(stdout);
        }

        /* Optional periodic text sample */
        if (opts->train_cfg.sample_every > 0 && state.step > 0 &&
            (state.step % opts->train_cfg.sample_every == 0)) {
            SampleConfig sc = opts->sample_cfg;
            sc.max_new_tokens = opts->train_cfg.sample_tokens;
            sc.seed = state.rng_state;
            printf("[SAMPLE step %d] ", state.step);
            sampler_generate(&model, tok.init_ok ? &tok : NULL, NULL, 0, &sc);
        }

        /* Forward -> Zero Grad -> Backward -> Clip -> AdamW */
        dataloader_next_batch(&train_loader);
        gpt2_forward(&model, train_loader.inputs, train_loader.targets, B, T);
        gpt2_zero_grad(&model);
        gpt2_backward(&model);

        float grad_norm = optimizer_clip_grad_norm(&model, opts->train_cfg.max_grad_norm);
        float lr = optimizer_get_lr(&opts->train_cfg, next_step);
        optimizer_adamw_step(&model, lr,
                             opts->train_cfg.beta1,
                             opts->train_cfg.beta2,
                             opts->train_cfg.eps,
                             opts->train_cfg.weight_decay,
                             next_step);

        /* Advance state cleanly after step completes */
        state.step      = next_step;
        state.last_loss = model.mean_loss;
        state.data_pos  = (uint64_t)train_loader.current_pos;

        double dt_ms = (llm_time_sec() - t0) * 1000.0;
        double tok_per_sec = (double)(B * T) / (dt_ms * 1e-3);

        printf("step %5d | loss %.6f | lr %.2e | grad_norm %.3f | %.1f ms (%.0f tok/s)\n",
               state.step, state.last_loss, lr, grad_norm, dt_ms, tok_per_sec);
        fflush(stdout);

        /* Periodic auto-save checkpoint */
        if (opts->train_cfg.save_every > 0 && (state.step % opts->train_cfg.save_every == 0)) {
            if (checkpoint_save_training(&model, &state, opts->checkpoint_path) == 0) {
                printf("[SAVE] Auto-saved checkpoint at step %d -> %s\n",
                       state.step, opts->checkpoint_path);
                fflush(stdout);
            }
        }

        /* Check if user requested stop during this step */
        if (signal_stop_requested()) {
            stopped_early = 1;
            break;
        }
    }

    /* 5. Always save final/interrupted resumable checkpoint atomically */
    printf("------------------------------------------------------------------------\n");
    if (stopped_early) {
        printf("[STOP] Gracefully stopped at step %d (reason: %s).\n",
               state.step, signal_stop_reason());
    } else {
        printf("[DONE] Completed training at step %d (final loss: %.6f).\n",
               state.step, state.last_loss);
    }

    if (checkpoint_save_training(&model, &state, opts->checkpoint_path) == 0) {
        printf("[SAVE] Resumable checkpoint saved cleanly -> %s\n", opts->checkpoint_path);
        if (stopped_early) {
            printf("[TIP]  Resume anytime with:\n");
            printf("       ./llm train --resume %s --train-data %s --steps %d\n",
                   opts->checkpoint_path, opts->train_data_path,
                   (max_steps > state.step) ? max_steps : (state.step + 100));
        }
    } else {
        fprintf(stderr, "[ERROR] Failed to save checkpoint to '%s'!\n", opts->checkpoint_path);
    }

    if (opts->export_path[0] != '\0') {
        if (checkpoint_save_weights(&model, opts->export_path) == 0) {
            printf("[SAVE] Exported llm.c .bin weights -> %s\n", opts->export_path);
        }
    }

    signal_cleanup_stop_file();

    tokenizer_free(&tok);
    if (has_val) dataloader_free(&val_loader);
    dataloader_free(&train_loader);
    gpt2_free(&model);
    return EXIT_SUCCESS;
}

int llm_run(int argc, char **argv) {
    CLIOptions opts;
    int parse_rc = cli_parse(argc, argv, &opts);
    if (parse_rc > 0) return EXIT_SUCCESS;
    if (parse_rc < 0) return EXIT_FAILURE;

    switch (opts.mode) {
        case MODE_INSPECT:
            return (checkpoint_inspect(opts.model_path) == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
        case MODE_GENERATE:
            return run_generate_mode(&opts);
        case MODE_TRAIN:
            return run_train_mode(&opts);
    }
    return EXIT_FAILURE;
}

#ifndef LLM_NO_MAIN
int main(int argc, char **argv) {
    return llm_run(argc, argv);
}
#endif
