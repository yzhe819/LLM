#include "bpe.h"
#include "checkpoint.h"
#include "cli.h"
#include "constants.h"
#include "dataloader.h"
#include "logger.h"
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
 * High-Level Entry Point: dispatches `inspect`, `generate`, and `train`.
 */

static float evaluate_validation(GPT2 *model, DataLoader *val_loader, int val_batches) {
    dataloader_reset(val_loader);
    int batches = ((size_t)val_batches > val_loader->num_batches)
                ? (int)val_loader->num_batches : val_batches;
    if (batches <= 0) batches = 1;

    float sum = 0.0f;
    for (int i = 0; i < batches; i++) {
        dataloader_next_batch(val_loader);
        if (gpt2_forward(model, val_loader->inputs, val_loader->targets,
                         val_loader->batch_size, val_loader->seq_len) != 0) {
            return LLM_LOSS_NONE;
        }
        sum += model->mean_loss;
    }
    return sum / (float)batches;
}

static int load_model_for_training(const CLIOptions *opts, GPT2 *model, TrainingState *state) {
    memset(state, 0, sizeof(TrainingState));
    state->rng_state = opts->train_cfg.seed;
    state->last_loss = LLM_LOSS_NONE;

    if (opts->paths.resume_path[0] != '\0') {
        printf("[INIT] Resuming training from: %s\n", opts->paths.resume_path);
        CheckpointFormat fmt = CHECKPOINT_FORMAT_UNKNOWN;
        if (checkpoint_load_auto(model, state, opts->paths.resume_path, &fmt) != 0) return -1;
        if (fmt == CHECKPOINT_FORMAT_LLMC_WEIGHTS) {
            printf("[INFO] Loaded weights-only .bin; starting fresh optimizer state.\n");
            state->rng_state = opts->train_cfg.seed;
        } else {
            printf("[INIT] Restored step=%d, last_loss=%.6f, dataset_cursor=%llu\n",
                   state->step, state->last_loss, (unsigned long long)state->data_pos);
        }
        return 0;
    }
    if (opts->paths.model_path[0] != '\0') {
        printf("[INIT] Importing model weights for fine-tuning: %s\n", opts->paths.model_path);
        return checkpoint_load_weights(model, opts->paths.model_path);
    }
    if (opts->init_scratch) {
        printf("[INIT] Initializing fresh GPT-2 from scratch (seed=%llu)\n",
               (unsigned long long)state->rng_state);
        gpt2_init_random(model, opts->model_cfg, &state->rng_state);
        return 0;
    }

    fprintf(stderr, "[ERROR] Specify a model source: --init-scratch, --model, or --resume.\n");
    return -1;
}

static void save_final_outputs(const CLIOptions *opts, const GPT2 *model,
                               const TrainingState *state, int stopped_early,
                               int last_saved_step) {
    printf("------------------------------------------------------------------------\n");
    if (stopped_early) {
        printf("[STOP] Gracefully stopped at step %d (reason: %s).\n",
               state->step, signal_stop_reason());
    } else {
        printf("[DONE] Completed training at step %d (final loss: %.6f).\n",
               state->step, state->last_loss);
    }

    int ckpt_ok = 1;
    if (state->step != last_saved_step) {
        ckpt_ok = (checkpoint_save_training(model, state, opts->paths.checkpoint_path) == 0);
        if (ckpt_ok) {
            printf("[SAVE] Resumable checkpoint saved cleanly -> %s\n", opts->paths.checkpoint_path);
        } else {
            fprintf(stderr, "[ERROR] Failed to save checkpoint to '%s'!\n", opts->paths.checkpoint_path);
        }
    }
    if (ckpt_ok && stopped_early) {
        int next_target = (opts->train_cfg.max_steps > state->step)
                        ? opts->train_cfg.max_steps
                        : (state->step + LLM_RESUME_HINT_EXTRA_STEPS);
        printf("[TIP]  Resume anytime with:\n"
               "       ./llm train --resume %s --train-data %s --steps %d\n",
               opts->paths.checkpoint_path, opts->paths.train_data_path, next_target);
    }

    if (opts->paths.export_path[0] != '\0' &&
        checkpoint_save_weights(model, opts->paths.export_path) == 0) {
        printf("[SAVE] Exported llm.c .bin weights -> %s\n", opts->paths.export_path);
    }
}

static int run_generate_mode(const CLIOptions *opts) {
    const char *load_path = opts->paths.model_path[0]
                          ? opts->paths.model_path : opts->paths.resume_path;
    if (load_path[0] == '\0') {
        fprintf(stderr, "[ERROR] generate requires --model <path.bin> or --resume <path.ckpt>.\n");
        return EXIT_FAILURE;
    }

    GPT2 model;
    TrainingState ignored;
    if (checkpoint_load_auto(&model, &ignored, load_path, NULL) != 0) return EXIT_FAILURE;
    gpt2_print_summary(&model);

    Tokenizer tok = {0};
    if (opts->paths.tokenizer_path[0] && tokenizer_init(&tok, opts->paths.tokenizer_path) != 0) {
        fprintf(stderr, "[WARN] Proceeding without tokenizer (printing raw token IDs).\n");
    }

    signal_handler_install(NULL);

    int prompt_tokens[LLM_MAX_PROMPT_TOKENS];
    int prompt_len = 0;
    if (opts->prompt[0]) {
        if (tok.init_ok) {
            const char *merges = opts->paths.merges_path[0] ? opts->paths.merges_path : NULL;
            BPEEncoder bpe;
            if (bpe_init(&bpe, &tok, merges) == 0) {
                prompt_len = bpe_encode(&bpe, opts->prompt, prompt_tokens, LLM_MAX_PROMPT_TOKENS);
                bpe_free(&bpe);
            } else {
                prompt_len = tokenizer_encode_greedy(&tok, opts->prompt, prompt_tokens,
                                                     LLM_MAX_PROMPT_TOKENS);
            }
        } else {
            fprintf(stderr, "[WARN] --prompt provided without --tokenizer; ignoring prompt.\n");
        }
    }

    printf("\n--- Generated Output ---\n");
    sampler_generate(&model, tok.init_ok ? &tok : NULL, prompt_tokens, prompt_len, &opts->sample_cfg);
    printf("--- End Output ---\n");

    tokenizer_free(&tok);
    gpt2_free(&model);
    return EXIT_SUCCESS;
}

static int run_train_mode(const CLIOptions *opts) {
    if (opts->paths.train_data_path[0] == '\0') {
        fprintf(stderr, "[ERROR] train requires --train-data <train.bin>.\n");
        return EXIT_FAILURE;
    }

    GPT2 model;
    TrainingState state;
    if (load_model_for_training(opts, &model, &state) != 0) return EXIT_FAILURE;
    gpt2_print_summary(&model);

    int B = opts->train_cfg.batch_size;
    int T = opts->train_cfg.seq_len;
    int grad_accum = opts->train_cfg.grad_accum_steps;
    if (grad_accum <= 0) {
        fprintf(stderr, "[ERROR] grad_accum (%d) must be >= 1.\n", grad_accum);
        gpt2_free(&model);
        return EXIT_FAILURE;
    }
    if (T > model.config.max_seq_len) {
        fprintf(stderr, "[ERROR] seq_len (%d) exceeds model max_seq_len (%d).\n",
                T, model.config.max_seq_len);
        gpt2_free(&model);
        return EXIT_FAILURE;
    }

    DataLoader train_loader, val_loader;
    if (dataloader_init(&train_loader, opts->paths.train_data_path, B, T) != 0) {
        gpt2_free(&model);
        return EXIT_FAILURE;
    }
    if (opts->train_cfg.shuffle) {
        dataloader_set_shuffle(&train_loader, 1, opts->train_cfg.seed);
    }
    if (state.data_pos > 0) dataloader_seek(&train_loader, (size_t)state.data_pos);
    printf("Training Data     : %s (%zu shard%s, %zu tokens, %zu batches/epoch%s)\n",
           train_loader.filepath, train_loader.num_shards,
           train_loader.num_shards == 1 ? "" : "s",
           train_loader.num_tokens, train_loader.num_batches,
           train_loader.shuffle ? ", shuffled" : "");

    int has_val = opts->paths.val_data_path[0]
               && (dataloader_init(&val_loader, opts->paths.val_data_path, B, T) == 0);
    if (has_val) {
        printf("Validation Data   : %s (%zu tokens)\n", val_loader.filepath, val_loader.num_tokens);
    }

    Tokenizer tok = {0};
    if (opts->paths.tokenizer_path[0]) tokenizer_init(&tok, opts->paths.tokenizer_path);

    TrainLogger logger;
    if (logger_init(&logger, opts->paths.log_file_path, state.step > 0) != 0) {
        tokenizer_free(&tok);
        if (has_val) dataloader_free(&val_loader);
        dataloader_free(&train_loader);
        gpt2_free(&model);
        return EXIT_FAILURE;
    }

    signal_handler_install(opts->paths.stop_file_path);
    printf("Checkpoint Path   : %s (auto-save every %d steps & on stop)\n",
           opts->paths.checkpoint_path, opts->train_cfg.save_every);
    if (opts->paths.stop_file_path[0]) {
        printf("Safe Stop         : Press Ctrl+C anytime, or `touch %s`\n",
               opts->paths.stop_file_path);
    } else {
        printf("Safe Stop         : Press Ctrl+C anytime\n");
    }
    printf("------------------------------------------------------------------------\n");

    const TrainConfig *tc = &opts->train_cfg;
    int stopped_early = 0;
    int last_saved_step = -1;
    int exit_code = EXIT_SUCCESS;

    while (tc->max_steps == 0 || state.step < tc->max_steps) {
        if (signal_stop_requested()) {
            stopped_early = 1;
            break;
        }

        double t0 = llm_time_sec();
        int next_step = state.step + 1;
        float step_val_loss = LLM_LOSS_NONE;

        if (has_val && tc->val_every > 0 && (state.step == 0 || state.step % tc->val_every == 0)) {
            float vloss = evaluate_validation(&model, &val_loader, tc->val_batches);
            if (vloss < 0.0f) {
                exit_code = EXIT_FAILURE;
                break;
            }
            step_val_loss = vloss;
            printf("[VAL]  step %5d | val_loss %.6f\n", state.step, vloss);
            fflush(stdout);
        }

        if (tc->sample_every > 0 && state.step > 0 && state.step % tc->sample_every == 0) {
            SampleConfig sc = opts->sample_cfg;
            sc.max_new_tokens = tc->sample_tokens;
            /* Advance state.rng_state so each periodic sample uses a fresh seed */
            (void)llm_rand_u32(&state.rng_state);
            sc.seed = state.rng_state;
            printf("[SAMPLE step %d] ", state.step);
            sampler_generate(&model, tok.init_ok ? &tok : NULL, NULL, 0, &sc);
        }

        gpt2_zero_grad(&model);
        float accum_loss = 0.0f;
        for (int micro = 0; micro < grad_accum; micro++) {
            dataloader_next_batch(&train_loader);
            if (gpt2_forward(&model, train_loader.inputs, train_loader.targets, B, T) != 0 ||
                gpt2_backward(&model) != 0) {
                exit_code = EXIT_FAILURE;
                break;
            }
            accum_loss += model.mean_loss;
        }
        if (exit_code != EXIT_SUCCESS) break;
        if (grad_accum > 1) {
            optimizer_scale_grads(&model, 1.0f / (float)grad_accum);
        }

        float grad_norm = optimizer_clip_grad_norm(&model, tc->max_grad_norm);
        float lr = optimizer_get_lr(tc, next_step);
        optimizer_adamw_step(&model, lr, tc->beta1, tc->beta2, tc->eps, tc->weight_decay, next_step);

        state.step      = next_step;
        state.last_loss = accum_loss / (float)grad_accum;
        state.data_pos  = (uint64_t)train_loader.current_pos;

        double dt_s = llm_time_sec() - t0;
        double tok_s = (dt_s > 0.0)
                     ? ((double)((size_t)B * (size_t)T * (size_t)grad_accum) / dt_s) : 0.0;
        logger_log_step(&logger, state.step, state.last_loss, step_val_loss,
                        lr, grad_norm, dt_s * LLM_MS_PER_SEC, tok_s);
        printf("step %5d | loss %.6f | lr %.2e | grad_norm %.3f | %.1f ms (%.0f tok/s)\n",
               state.step, state.last_loss, lr, grad_norm, dt_s * LLM_MS_PER_SEC, tok_s);
        fflush(stdout);

        if (tc->save_every > 0 && state.step % tc->save_every == 0) {
            if (checkpoint_save_training(&model, &state, opts->paths.checkpoint_path) == 0) {
                last_saved_step = state.step;
                printf("[SAVE] Auto-saved checkpoint at step %d -> %s\n",
                       state.step, opts->paths.checkpoint_path);
                fflush(stdout);
            }
        }

        if (signal_stop_requested()) {
            stopped_early = 1;
            break;
        }
    }

    if (exit_code == EXIT_SUCCESS) {
        save_final_outputs(opts, &model, &state, stopped_early, last_saved_step);
    }
    signal_cleanup_stop_file();

    logger_close(&logger);
    tokenizer_free(&tok);
    if (has_val) dataloader_free(&val_loader);
    dataloader_free(&train_loader);
    gpt2_free(&model);
    return exit_code;
}

int llm_run(int argc, const char *const *argv) {
    CLIOptions opts;
    int parse_rc = cli_parse(argc, argv, &opts);
    if (parse_rc > 0) return EXIT_SUCCESS;
    if (parse_rc < 0) return EXIT_FAILURE;

    switch (opts.mode) {
        case MODE_INSPECT:  return (checkpoint_inspect(opts.paths.model_path) == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
        case MODE_GENERATE: return run_generate_mode(&opts);
        case MODE_TRAIN:    return run_train_mode(&opts);
    }
    return EXIT_FAILURE;
}

#ifndef LLM_NO_MAIN
int main(int argc, char **argv) {
    return llm_run(argc, (const char *const *)argv);
}
#endif
