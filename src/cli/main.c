#include "bpe.h"
#include "checkpoint.h"
#include "cli.h"
#include "dataloader.h"
#include "logger.h"
#include "model.h"
#include "optimizer.h"
#include "sampler.h"
#include "signal_handler.h"
#include "tokenizer.h"
#include "utils.h"

#include <stdlib.h>
#include <string.h>

/* Top-level CLI dispatcher for `inspect`, `generate`, and `train`. */

static int validate_train_hparams(const TrainConfig *tc) {
    if (tc->grad_accum_steps <= 0 || tc->max_steps < 0 || tc->learning_rate < 0.0f ||
        tc->beta1 <= 0.0f || tc->beta1 >= 1.0f ||
        tc->beta2 <= 0.0f || tc->beta2 >= 1.0f ||
        tc->eps <= 0.0f) {
        fprintf(stderr, "[ERROR] Invalid training hyperparameters.\n");
        return -1;
    }
    return 0;
}

static float evaluate_validation(GPT2 *model, DataLoader *val_dl, int val_batches) {
    dataloader_reset(val_dl);

    int batches = val_batches;
    if ((size_t)batches > val_dl->num_batches) {
        batches = (int)val_dl->num_batches;
    }
    if (batches <= 0) {
        batches = 1;
    }

    float loss_sum = 0.0f;
    for (int i = 0; i < batches; i++) {
        dataloader_next_batch(val_dl);
        if (gpt2_forward(model, val_dl->inputs, val_dl->targets,
                         val_dl->batch_size, val_dl->seq_len) != 0) {
            return LLM_LOSS_NONE;
        }
        loss_sum += model->mean_loss;
    }
    return loss_sum / (float)batches;
}

static int maybe_eval_and_sample(GPT2 *model, DataLoader *val_dl, int has_val,
                                 const Tokenizer *tok, const CLIOptions *opts,
                                 TrainingState *state, float *out_val_loss) {
    const TrainConfig *tc = &opts->train_cfg;
    *out_val_loss = LLM_LOSS_NONE;

    if (has_val && tc->val_every > 0 &&
        (state->step == 0 || state->step % tc->val_every == 0)) {
        float val_loss = evaluate_validation(model, val_dl, tc->val_batches);
        if (val_loss < 0.0f) return -1;
        *out_val_loss = val_loss;
        printf("[VAL]  step %5d | val_loss %.6f\n", state->step, val_loss);
        fflush(stdout);
    }

    if (tc->sample_every > 0 && state->step > 0 && state->step % tc->sample_every == 0) {
        SampleConfig sample_cfg = opts->sample_cfg;
        sample_cfg.max_new_tokens = tc->sample_tokens;
        (void)llm_rand_u32(&state->rng_state);
        sample_cfg.seed = state->rng_state;
        printf("[SAMPLE step %d] ", state->step);
        sampler_generate(model, tok->init_ok ? tok : NULL, NULL, 0, &sample_cfg);
    }
    return 0;
}

static int run_train_step(GPT2 *model, DataLoader *train_dl, const TrainConfig *tc,
                          TrainingState *state, float *out_grad_norm, float *out_lr) {
    int B          = tc->batch_size;
    int T          = tc->seq_len;
    int grad_accum = tc->grad_accum_steps;
    int next_step  = state->step + 1;

    gpt2_zero_grad(model);
    float accum_loss = 0.0f;
    for (int micro = 0; micro < grad_accum; micro++) {
        dataloader_next_batch(train_dl);
        if (gpt2_forward(model, train_dl->inputs, train_dl->targets, B, T) != 0 ||
            gpt2_backward(model) != 0) {
            return -1;
        }
        accum_loss += model->mean_loss;
    }

    if (grad_accum > 1) {
        optimizer_scale_grads(model, 1.0f / (float)grad_accum);
    }

    float grad_norm = optimizer_clip_grad_norm(model, tc->max_grad_norm);
    float lr        = optimizer_get_lr(tc, next_step);
    optimizer_adamw_step(model, lr, tc->beta1, tc->beta2,
                         tc->eps, tc->weight_decay, next_step);

    state->step      = next_step;
    state->last_loss = accum_loss / (float)grad_accum;
    state->data_pos  = (uint64_t)train_dl->current_pos;
    *out_grad_norm   = grad_norm;
    *out_lr          = lr;
    return 0;
}

static int load_model_for_training(const CLIOptions *opts, GPT2 *model, TrainingState *state) {
    state->step      = 0;
    state->last_loss = LLM_LOSS_NONE;
    state->rng_state = opts->train_cfg.seed;
    state->data_pos  = 0;

    if (opts->paths.resume_path[0]) {
        CheckpointFormat fmt = CHECKPOINT_FORMAT_UNKNOWN;
        if (checkpoint_load_auto(model, state, opts->paths.resume_path, &fmt) != 0) {
            return -1;
        }
        if (fmt == CHECKPOINT_FORMAT_LLMC_WEIGHTS) {
            printf("[INFO] Loaded weights-only .bin; starting fresh optimizer state.\n");
            state->rng_state = opts->train_cfg.seed;
        } else {
            printf("[INIT] Restored step=%d, last_loss=%.6f, dataset_cursor=%llu\n",
                   state->step, state->last_loss, (unsigned long long)state->data_pos);
        }
        return 0;
    }

    if (opts->paths.model_path[0]) {
        return checkpoint_load_weights(model, opts->paths.model_path);
    }

    if (opts->init_scratch) {
        gpt2_init_random(model, opts->model_cfg, &state->rng_state);
        return 0;
    }

    fprintf(stderr, "[ERROR] Specify a model source: --init-scratch, --model, or --resume.\n");
    return -1;
}

static void save_final_outputs(const CLIOptions *opts, const GPT2 *model,
                               const TrainingState *state,
                               int stopped_early, int last_saved_step) {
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
            printf("[SAVE] Resumable checkpoint saved -> %s\n", opts->paths.checkpoint_path);
        } else {
            fprintf(stderr, "[ERROR] Failed to save checkpoint -> %s\n",
                    opts->paths.checkpoint_path);
        }
    }

    if (ckpt_ok && stopped_early) {
        int next_steps = (opts->train_cfg.max_steps > state->step)
                       ? opts->train_cfg.max_steps
                       : (state->step + LLM_RESUME_HINT_EXTRA_STEPS);
        printf("[TIP]  Resume: ./llm train --resume %s --train-data %s --steps %d\n",
               opts->paths.checkpoint_path, opts->paths.train_data_path, next_steps);
    }

    if (opts->paths.export_path[0] &&
        checkpoint_save_weights(model, opts->paths.export_path) == 0) {
        printf("[SAVE] Exported llm.c .bin weights -> %s\n", opts->paths.export_path);
    }
}

static int run_generate_mode(const CLIOptions *opts) {
    const char *load_path = opts->paths.model_path[0]
                          ? opts->paths.model_path
                          : opts->paths.resume_path;
    if (!load_path[0]) {
        fprintf(stderr, "[ERROR] generate requires --model <path.bin> or --resume <path.ckpt>.\n");
        return EXIT_FAILURE;
    }

    GPT2 model;
    if (checkpoint_load_auto(&model, NULL, load_path, NULL) != 0) {
        return EXIT_FAILURE;
    }
    gpt2_print_summary(&model);

    Tokenizer tok = {0};
    if (opts->paths.tokenizer_path[0] &&
        tokenizer_init(&tok, opts->paths.tokenizer_path) != 0) {
        fprintf(stderr, "[WARN] Proceeding without tokenizer (printing raw token IDs).\n");
    }
    signal_handler_install(NULL);

    int prompt_tokens[LLM_MAX_PROMPT_TOKENS];
    int prompt_len = 0;
    if (opts->prompt[0] && tok.init_ok) {
        const char *merges = opts->paths.merges_path[0] ? opts->paths.merges_path : NULL;
        BPEEncoder bpe;
        if (bpe_init(&bpe, &tok, merges) == 0) {
            prompt_len = bpe_encode(&bpe, opts->prompt, prompt_tokens, LLM_MAX_PROMPT_TOKENS);
            bpe_free(&bpe);
        } else {
            prompt_len = tokenizer_encode_greedy(&tok, opts->prompt,
                                                 prompt_tokens, LLM_MAX_PROMPT_TOKENS);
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
    if (!opts->paths.train_data_path[0]) {
        fprintf(stderr, "[ERROR] train requires --train-data <train.bin>.\n");
        return EXIT_FAILURE;
    }
    if (validate_train_hparams(&opts->train_cfg) != 0) {
        return EXIT_FAILURE;
    }

    const TrainConfig *tc         = &opts->train_cfg;
    GPT2               model      = {0};
    TrainingState      state      = {0};
    DataLoader         train_dl   = {0};
    DataLoader         val_dl     = {0};
    Tokenizer          tok        = {0};
    TrainLogger        logger     = {0};
    int                has_val    = 0;
    int                stopped    = 0;
    int                last_saved = -1;
    int                exit_code  = EXIT_FAILURE;

    if (load_model_for_training(opts, &model, &state) != 0) goto cleanup;
    gpt2_print_summary(&model);

    if (tc->seq_len > model.config.max_seq_len) {
        fprintf(stderr, "[ERROR] seq_len (%d) exceeds model max_seq_len (%d).\n",
                tc->seq_len, model.config.max_seq_len);
        goto cleanup;
    }

    if (dataloader_init(&train_dl, opts->paths.train_data_path,
                        tc->batch_size, tc->seq_len) != 0) {
        goto cleanup;
    }
    if (tc->shuffle) dataloader_set_shuffle(&train_dl, 1, tc->seed);
    if (state.data_pos > 0) dataloader_seek(&train_dl, (size_t)state.data_pos);

    printf("Training Data : %s (%zu shard%s, %zu tokens, %zu batches/epoch%s)\n",
           train_dl.filepath,
           train_dl.num_shards, train_dl.num_shards == 1 ? "" : "s",
           train_dl.num_tokens, train_dl.num_batches,
           train_dl.shuffle ? ", shuffled" : "");

    if (opts->paths.val_data_path[0] &&
        dataloader_init(&val_dl, opts->paths.val_data_path,
                        tc->batch_size, tc->seq_len) == 0) {
        has_val = 1;
    }
    if (opts->paths.tokenizer_path[0]) tokenizer_init(&tok, opts->paths.tokenizer_path);
    if (logger_init(&logger, opts->paths.log_file_path, state.step > 0) != 0) goto cleanup;

    signal_handler_install(opts->paths.stop_file_path);
    printf("Checkpoint    : %s (save every %d steps; Ctrl+C%s%s to stop)\n"
           "------------------------------------------------------------------------\n",
           opts->paths.checkpoint_path, tc->save_every,
           opts->paths.stop_file_path[0] ? " or touch " : "",
           opts->paths.stop_file_path);

    double tokens_per_step = (double)((size_t)tc->batch_size * (size_t)tc->seq_len
                                      * (size_t)tc->grad_accum_steps);
    exit_code = EXIT_SUCCESS;
    while (tc->max_steps == 0 || state.step < tc->max_steps) {
        if (signal_stop_requested()) {
            stopped = 1;
            break;
        }

        double step_start    = llm_time_sec();
        float  step_val_loss = LLM_LOSS_NONE;
        float  grad_norm     = 0.0f;
        float  lr            = 0.0f;

        if (maybe_eval_and_sample(&model, &val_dl, has_val, &tok, opts,
                                  &state, &step_val_loss) != 0 ||
            run_train_step(&model, &train_dl, tc, &state, &grad_norm, &lr) != 0) {
            exit_code = EXIT_FAILURE;
            break;
        }

        double elapsed_sec = llm_time_sec() - step_start;
        double tok_per_sec = (elapsed_sec > 0.0) ? (tokens_per_step / elapsed_sec) : 0.0;
        double step_ms     = elapsed_sec * LLM_MS_PER_SEC;

        logger_log_step(&logger, state.step, state.last_loss, step_val_loss,
                        lr, grad_norm, step_ms, tok_per_sec);
        printf("step %5d | loss %.6f | lr %.2e | grad_norm %.3f | %.1f ms (%.0f tok/s)\n",
               state.step, state.last_loss, lr, grad_norm, step_ms, tok_per_sec);
        fflush(stdout);

        if (tc->save_every > 0 && state.step % tc->save_every == 0 &&
            checkpoint_save_training(&model, &state, opts->paths.checkpoint_path) == 0) {
            last_saved = state.step;
            printf("[SAVE] Auto-saved checkpoint at step %d -> %s\n",
                   state.step, opts->paths.checkpoint_path);
            fflush(stdout);
        }

        if (signal_stop_requested()) {
            stopped = 1;
            break;
        }
    }

    if (exit_code == EXIT_SUCCESS) {
        save_final_outputs(opts, &model, &state, stopped, last_saved);
    }
    signal_cleanup_stop_file();

cleanup:
    logger_close(&logger);
    tokenizer_free(&tok);
    if (has_val) dataloader_free(&val_dl);
    dataloader_free(&train_dl);
    gpt2_free(&model);
    return exit_code;
}

int llm_run(int argc, const char *const *argv) {
    CLIOptions opts;
    int rc = cli_parse(argc, argv, &opts);
    if (rc != 0) {
        return (rc > 0) ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    switch (opts.mode) {
        case MODE_INSPECT:
            return (checkpoint_inspect(opts.paths.model_path) == 0)
                 ? EXIT_SUCCESS : EXIT_FAILURE;
        case MODE_GENERATE:
            return run_generate_mode(&opts);
        case MODE_TRAIN:
            return run_train_mode(&opts);
    }
    return EXIT_FAILURE;
}

#ifndef LLM_NO_MAIN
int main(int argc, char **argv) {
    return llm_run(argc, (const char *const *)argv);
}
#endif
