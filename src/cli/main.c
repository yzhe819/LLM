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

enum {
    NO_SAVED_STEP = -1
};

typedef struct {
    float grad_norm;
    float learning_rate;
} TrainStepMetrics;

typedef struct {
    GPT2          model;
    TrainingState state;
    DataLoader    train_loader;
    DataLoader    val_loader;
    Tokenizer     tokenizer;
    TrainLogger   logger;
    bool          has_val_loader;
} TrainerContext;

static LlmStatus validate_train_hyperparameters(const TrainConfig *config) {
    if (config->batch_size <= 0 || config->seq_len <= 0 ||
        config->grad_accum_steps <= 0 || config->max_steps < 0 ||
        config->learning_rate < 0.0f || config->min_learning_rate < 0.0f ||
        config->warmup_steps < 0 ||
        config->beta1 <= 0.0f || config->beta1 >= 1.0f ||
        config->beta2 <= 0.0f || config->beta2 >= 1.0f ||
        config->epsilon <= 0.0f ||
        config->weight_decay < 0.0f || config->max_grad_norm < 0.0f ||
        config->val_every < 0 || config->sample_every < 0 || config->save_every < 0) {
        fprintf(stderr, "[ERROR] Invalid training hyperparameters.\n");
        return LLM_STATUS_ERROR;
    }
    return LLM_STATUS_OK;
}

static float evaluate_validation_loss(GPT2 *model, DataLoader *val_loader,
                                      int requested_batches) {
    dataloader_reset(val_loader);

    int num_batches = requested_batches;
    if (num_batches <= 0) {
        num_batches = 1;
    }
    if ((size_t)num_batches > val_loader->num_batches) {
        num_batches = (int)val_loader->num_batches;
    }

    float loss_sum = 0.0f;
    for (int batch_idx = 0; batch_idx < num_batches; batch_idx++) {
        dataloader_next_batch(val_loader);
        if (gpt2_forward(model, val_loader->inputs, val_loader->targets,
                         val_loader->batch_size, val_loader->seq_len) != LLM_STATUS_OK) {
            return LLM_LOSS_NONE;
        }
        loss_sum += model->mean_loss;
    }
    return loss_sum / (float)num_batches;
}

static LlmStatus maybe_run_validation(TrainerContext *trainer, const TrainConfig *config,
                                      float *out_val_loss) {
    *out_val_loss = LLM_LOSS_NONE;
    if (!trainer->has_val_loader || config->val_every <= 0 ||
        trainer->state.step % config->val_every != 0) {
        return LLM_STATUS_OK;
    }

    float val_loss = evaluate_validation_loss(&trainer->model, &trainer->val_loader,
                                              config->val_batches);
    if (!llm_loss_is_valid(val_loss)) return LLM_STATUS_ERROR;

    *out_val_loss = val_loss;
    printf("[VAL]  step %5d | val_loss %.6f\n", trainer->state.step, val_loss);
    fflush(stdout);
    return LLM_STATUS_OK;
}

static void maybe_generate_sample(TrainerContext *trainer, const CLIOptions *options) {
    const TrainConfig *config = &options->train_config;
    if (config->sample_every <= 0 || trainer->state.step <= 0 ||
        trainer->state.step % config->sample_every != 0) {
        return;
    }

    SampleConfig sample_config   = options->sample_config;
    sample_config.max_new_tokens = config->sample_tokens;
    (void)llm_rand_u32(&trainer->state.rng_state);
    sample_config.seed = trainer->state.rng_state;

    const Tokenizer *active_tokenizer =
        trainer->tokenizer.is_initialized ? &trainer->tokenizer : NULL;
    printf("[SAMPLE step %d] ", trainer->state.step);
    sampler_generate(&trainer->model, active_tokenizer, NULL, 0, &sample_config);
}

static LlmStatus run_train_step(TrainerContext *trainer, const TrainConfig *config,
                                TrainStepMetrics *out_metrics) {
    int batch_size       = config->batch_size;
    int seq_len          = config->seq_len;
    int grad_accum_steps = config->grad_accum_steps;
    int next_step        = trainer->state.step + 1;

    gpt2_zero_grad(&trainer->model);
    float accumulated_loss = 0.0f;
    for (int micro_step = 0; micro_step < grad_accum_steps; micro_step++) {
        dataloader_next_batch(&trainer->train_loader);
        if (gpt2_forward(&trainer->model, trainer->train_loader.inputs,
                         trainer->train_loader.targets,
                         batch_size, seq_len) != LLM_STATUS_OK ||
            gpt2_backward(&trainer->model) != LLM_STATUS_OK) {
            return LLM_STATUS_ERROR;
        }
        accumulated_loss += trainer->model.mean_loss;
    }

    if (grad_accum_steps > 1) {
        optimizer_scale_grads(&trainer->model, 1.0f / (float)grad_accum_steps);
    }

    float grad_norm     = optimizer_clip_grad_norm(&trainer->model, config->max_grad_norm);
    float learning_rate = optimizer_schedule_lr(config, next_step);
    optimizer_adamw_step(&trainer->model, learning_rate, config->beta1, config->beta2,
                         config->epsilon, config->weight_decay, next_step);

    trainer->state.step           = next_step;
    trainer->state.last_loss      = accumulated_loss / (float)grad_accum_steps;
    trainer->state.dataset_cursor = (uint64_t)trainer->train_loader.current_pos;
    out_metrics->grad_norm        = grad_norm;
    out_metrics->learning_rate    = learning_rate;
    return LLM_STATUS_OK;
}

static LlmStatus load_training_model(const CLIOptions *options,
                                     GPT2 *model, TrainingState *state) {
    state->step           = 0;
    state->last_loss      = LLM_LOSS_NONE;
    state->rng_state      = options->train_config.seed;
    state->dataset_cursor = 0;

    if (options->paths.resume_path[0] != '\0') {
        CheckpointFormat format = CHECKPOINT_FORMAT_UNKNOWN;
        if (checkpoint_load_auto(model, state, options->paths.resume_path,
                                 &format) != LLM_STATUS_OK) {
            return LLM_STATUS_ERROR;
        }
        if (format == CHECKPOINT_FORMAT_LLMC_WEIGHTS) {
            printf("[INFO] Loaded weights-only .bin; starting fresh optimizer state.\n");
            state->rng_state = options->train_config.seed;
        } else {
            printf("[INIT] Restored step=%d, last_loss=%.6f, dataset_cursor=%llu\n",
                   state->step, state->last_loss,
                   (unsigned long long)state->dataset_cursor);
        }
        return LLM_STATUS_OK;
    }

    if (options->paths.model_path[0] != '\0') {
        return checkpoint_load_weights(model, options->paths.model_path);
    }
    if (options->init_from_scratch) {
        return gpt2_init_random(model, options->model_config, &state->rng_state);
    }

    fprintf(stderr,
            "[ERROR] Specify a model source: --init-scratch, --model, or --resume.\n");
    return LLM_STATUS_ERROR;
}

static void print_resume_tip(const char *program_name, const CLIOptions *options,
                             int current_step) {
    const char        *prog  = (program_name && program_name[0] != '\0')
                             ? program_name
                             : "./llm";
    const PathConfig  *paths = &options->paths;
    const TrainConfig *train = &options->train_config;
    int next_steps = (train->max_steps > current_step)
                   ? train->max_steps
                   : (current_step + LLM_RESUME_HINT_EXTRA_STEPS);

    printf("[TIP]  Resume: %s train --resume %s --train-data %s --steps %d",
           prog, paths->checkpoint_path, paths->train_data_path, next_steps);
    if (options->config_path[0] != '\0') {
        printf(" --config %s", options->config_path);
    }
    if (strcmp(paths->checkpoint_path, LLM_DEFAULT_CHECKPOINT_PATH) != 0) {
        printf(" --checkpoint %s", paths->checkpoint_path);
    }
    if (paths->stop_file_path[0] != '\0' &&
        strcmp(paths->stop_file_path, LLM_DEFAULT_STOP_FILE_PATH) != 0) {
        printf(" --stop-file %s", paths->stop_file_path);
    }
    if (paths->val_data_path[0] != '\0')  printf(" --val-data %s", paths->val_data_path);
    if (paths->tokenizer_path[0] != '\0') printf(" --tokenizer %s", paths->tokenizer_path);
    if (paths->merges_path[0] != '\0')    printf(" --merges %s", paths->merges_path);
    if (paths->log_file_path[0] != '\0')  printf(" --log-file %s", paths->log_file_path);
    if (paths->export_path[0] != '\0')    printf(" --export %s", paths->export_path);
    if (train->batch_size != LLM_DEFAULT_BATCH_SIZE) {
        printf(" -B %d", train->batch_size);
    }
    if (train->seq_len != LLM_DEFAULT_SEQ_LEN) {
        printf(" -T %d", train->seq_len);
    }
    if (train->grad_accum_steps != LLM_DEFAULT_GRAD_ACCUM) {
        printf(" --grad-accum %d", train->grad_accum_steps);
    }
    if (train->shuffle) printf(" --shuffle");
    printf("\n");
}

static LlmStatus save_final_outputs(const char *program_name, const CLIOptions *options,
                                    const GPT2 *model, const TrainingState *state,
                                    bool stopped_early, int last_saved_step) {
    printf("%s\n", LLM_CLI_SEPARATOR_LINE);
    if (stopped_early) {
        printf("[STOP] Gracefully stopped at step %d (reason: %s).\n",
               state->step, signal_stop_reason());
    } else {
        printf("[DONE] Completed training at step %d (final loss: %.6f).\n",
               state->step, state->last_loss);
    }

    LlmStatus overall_status = LLM_STATUS_OK;
    bool checkpoint_ready    = true;
    if (state->step != last_saved_step && options->paths.checkpoint_path[0] != '\0') {
        checkpoint_ready = (checkpoint_save_training(model, state,
                                                     options->paths.checkpoint_path) ==
                            LLM_STATUS_OK);
        if (checkpoint_ready) {
            printf("[SAVE] Resumable checkpoint saved -> %s\n",
                   options->paths.checkpoint_path);
        } else {
            fprintf(stderr, "[ERROR] Failed to save checkpoint -> %s\n",
                    options->paths.checkpoint_path);
            overall_status = LLM_STATUS_ERROR;
        }
    }

    if (checkpoint_ready && stopped_early) {
        print_resume_tip(program_name, options, state->step);
    }

    if (options->paths.export_path[0] != '\0') {
        if (checkpoint_save_weights(model, options->paths.export_path) == LLM_STATUS_OK) {
            printf("[SAVE] Exported llm.c .bin weights -> %s\n",
                   options->paths.export_path);
        } else {
            fprintf(stderr, "[ERROR] Failed to export weights -> %s\n",
                    options->paths.export_path);
            overall_status = LLM_STATUS_ERROR;
        }
    }
    return overall_status;
}

static LlmStatus encode_generation_prompt(const CLIOptions *options,
                                          const Tokenizer *tokenizer,
                                          int prompt_tokens[LLM_MAX_PROMPT_TOKENS],
                                          int *out_prompt_len) {
    *out_prompt_len = 0;
    if (options->prompt[0] == '\0') return LLM_STATUS_OK;
    if (!tokenizer->is_initialized) {
        fprintf(stderr, "[ERROR] --prompt requires --tokenizer <tokenizer.bin>.\n");
        return LLM_STATUS_ERROR;
    }

    const char *merges_path = (options->paths.merges_path[0] != '\0')
                            ? options->paths.merges_path
                            : NULL;
    BPEEncoder encoder;
    if (bpe_init(&encoder, tokenizer, merges_path) == LLM_STATUS_OK) {
        *out_prompt_len = bpe_encode(&encoder, options->prompt,
                                     prompt_tokens, LLM_MAX_PROMPT_TOKENS);
        bpe_free(&encoder);
        return LLM_STATUS_OK;
    }
    if (merges_path != NULL) {
        fprintf(stderr, "[ERROR] Could not load BPE merges file '%s'.\n", merges_path);
        return LLM_STATUS_ERROR;
    }

    *out_prompt_len = tokenizer_encode_greedy(tokenizer, options->prompt,
                                              prompt_tokens, LLM_MAX_PROMPT_TOKENS);
    return LLM_STATUS_OK;
}

static int run_generate_mode(const CLIOptions *options) {
    const char *load_path = (options->paths.model_path[0] != '\0')
                          ? options->paths.model_path
                          : options->paths.resume_path;
    if (load_path[0] == '\0') {
        fprintf(stderr,
                "[ERROR] generate requires --model <path.bin> or --resume <path.ckpt>.\n");
        return EXIT_FAILURE;
    }
    if (options->prompt[0] != '\0' && options->paths.tokenizer_path[0] == '\0') {
        fprintf(stderr, "[ERROR] --prompt requires --tokenizer <tokenizer.bin>.\n");
        return EXIT_FAILURE;
    }

    GPT2      model     = {0};
    Tokenizer tokenizer = {0};
    if (options->paths.tokenizer_path[0] != '\0' &&
        tokenizer_init(&tokenizer, options->paths.tokenizer_path) != LLM_STATUS_OK) {
        return EXIT_FAILURE;
    }
    if (checkpoint_load_auto(&model, NULL, load_path, NULL) != LLM_STATUS_OK) {
        tokenizer_free(&tokenizer);
        return EXIT_FAILURE;
    }
    gpt2_print_summary(&model);

    int prompt_tokens[LLM_MAX_PROMPT_TOKENS];
    int prompt_len = 0;
    if (encode_generation_prompt(options, &tokenizer,
                                 prompt_tokens, &prompt_len) != LLM_STATUS_OK) {
        tokenizer_free(&tokenizer);
        gpt2_free(&model);
        return EXIT_FAILURE;
    }

    signal_handler_install(NULL);
    printf("\n--- Generated Output ---\n");
    sampler_generate(&model, tokenizer.is_initialized ? &tokenizer : NULL,
                     prompt_tokens, prompt_len, &options->sample_config);
    printf("--- End Output ---\n");

    tokenizer_free(&tokenizer);
    gpt2_free(&model);
    return EXIT_SUCCESS;
}

static LlmStatus trainer_init(TrainerContext *trainer, const CLIOptions *options) {
    const TrainConfig *config = &options->train_config;
    if (options->paths.train_data_path[0] == '\0') {
        fprintf(stderr, "[ERROR] train requires --train-data <train.bin>.\n");
        return LLM_STATUS_ERROR;
    }
    if (validate_train_hyperparameters(config) != LLM_STATUS_OK) {
        return LLM_STATUS_ERROR;
    }
    if (options->paths.export_path[0] != '\0' &&
        llm_ensure_parent_dir(options->paths.export_path) != LLM_STATUS_OK) {
        fprintf(stderr, "[ERROR] Invalid export destination '%s'.\n",
                options->paths.export_path);
        return LLM_STATUS_ERROR;
    }
    if (load_training_model(options, &trainer->model, &trainer->state) != LLM_STATUS_OK) {
        return LLM_STATUS_ERROR;
    }
    gpt2_print_summary(&trainer->model);

    if (config->seq_len > trainer->model.config.max_seq_len) {
        fprintf(stderr, "[ERROR] seq_len (%d) exceeds model max_seq_len (%d).\n",
                config->seq_len, trainer->model.config.max_seq_len);
        return LLM_STATUS_ERROR;
    }
    if (dataloader_init(&trainer->train_loader, options->paths.train_data_path,
                        config->batch_size, config->seq_len) != LLM_STATUS_OK) {
        return LLM_STATUS_ERROR;
    }
    if (config->shuffle) {
        dataloader_set_shuffle(&trainer->train_loader, true, config->seed);
    }
    if (trainer->state.dataset_cursor > 0) {
        dataloader_seek(&trainer->train_loader, (size_t)trainer->state.dataset_cursor);
    }

    printf("Training Data : %s (%zu shard%s, %zu tokens, %zu batches/epoch%s)\n",
           trainer->train_loader.filepath, trainer->train_loader.num_shards,
           trainer->train_loader.num_shards == 1 ? "" : "s",
           trainer->train_loader.num_tokens, trainer->train_loader.num_batches,
           trainer->train_loader.shuffle ? ", shuffled" : "");

    if (options->paths.val_data_path[0] != '\0') {
        if (dataloader_init(&trainer->val_loader, options->paths.val_data_path,
                            config->batch_size, config->seq_len) != LLM_STATUS_OK) {
            return LLM_STATUS_ERROR;
        }
        trainer->has_val_loader = true;
    }
    if (options->paths.tokenizer_path[0] != '\0' &&
        tokenizer_init(&trainer->tokenizer, options->paths.tokenizer_path) !=
            LLM_STATUS_OK) {
        return LLM_STATUS_ERROR;
    }
    return logger_init(&trainer->logger, options->paths.log_file_path,
                       trainer->state.step > 0);
}

static LlmStatus trainer_run_loop(TrainerContext *trainer, const CLIOptions *options,
                                  bool *out_stopped_early, int *out_last_saved_step) {
    const TrainConfig *config = &options->train_config;
    *out_stopped_early   = false;
    *out_last_saved_step = NO_SAVED_STEP;

    signal_handler_install(options->paths.stop_file_path);
    printf("Checkpoint    : %s (save every %d steps; Ctrl+C%s%s to stop)\n%s\n",
           options->paths.checkpoint_path, config->save_every,
           options->paths.stop_file_path[0] != '\0' ? " or touch " : "",
           options->paths.stop_file_path, LLM_CLI_SEPARATOR_LINE);

    double tokens_per_step = (double)((size_t)config->batch_size *
                                      (size_t)config->seq_len *
                                      (size_t)config->grad_accum_steps);

    while (config->max_steps == 0 || trainer->state.step < config->max_steps) {
        if (signal_stop_requested()) {
            *out_stopped_early = true;
            break;
        }

        double step_start_sec = llm_time_sec();
        TrainStepMetrics metrics = {0};
        if (run_train_step(trainer, config, &metrics) != LLM_STATUS_OK) {
            return LLM_STATUS_ERROR;
        }
        double elapsed_sec    = llm_time_sec() - step_start_sec;
        double tokens_per_sec = (elapsed_sec > 0.0) ? (tokens_per_step / elapsed_sec) : 0.0;
        double step_ms        = elapsed_sec * LLM_MS_PER_SEC;

        float val_loss = LLM_LOSS_NONE;
        if (maybe_run_validation(trainer, config, &val_loss) != LLM_STATUS_OK) {
            return LLM_STATUS_ERROR;
        }

        logger_log_step(&trainer->logger, trainer->state.step, trainer->state.last_loss,
                        val_loss, metrics.learning_rate, metrics.grad_norm,
                        step_ms, tokens_per_sec);
        printf("step %5d | loss %.6f | lr %.2e | grad_norm %.3f | %.1f ms (%.0f tok/s)\n",
               trainer->state.step, trainer->state.last_loss, metrics.learning_rate,
               metrics.grad_norm, step_ms, tokens_per_sec);
        fflush(stdout);

        maybe_generate_sample(trainer, options);

        if (config->save_every > 0 && trainer->state.step % config->save_every == 0) {
            if (checkpoint_save_training(&trainer->model, &trainer->state,
                                         options->paths.checkpoint_path) != LLM_STATUS_OK) {
                fprintf(stderr, "[ERROR] Failed to auto-save checkpoint -> %s\n",
                        options->paths.checkpoint_path);
                return LLM_STATUS_ERROR;
            }
            *out_last_saved_step = trainer->state.step;
            printf("[SAVE] Auto-saved checkpoint at step %d -> %s\n",
                   trainer->state.step, options->paths.checkpoint_path);
            fflush(stdout);
        }

        if (signal_stop_requested()) {
            *out_stopped_early = true;
            break;
        }
    }
    return LLM_STATUS_OK;
}

static void trainer_destroy(TrainerContext *trainer) {
    logger_close(&trainer->logger);
    tokenizer_free(&trainer->tokenizer);
    if (trainer->has_val_loader) dataloader_free(&trainer->val_loader);
    dataloader_free(&trainer->train_loader);
    gpt2_free(&trainer->model);
}

static int run_train_mode(const char *program_name, const CLIOptions *options) {
    TrainerContext trainer      = {0};
    bool           stopped      = false;
    int            last_saved   = NO_SAVED_STEP;
    int            exit_code    = EXIT_FAILURE;

    if (trainer_init(&trainer, options) == LLM_STATUS_OK &&
        trainer_run_loop(&trainer, options, &stopped, &last_saved) == LLM_STATUS_OK &&
        save_final_outputs(program_name, options, &trainer.model, &trainer.state,
                           stopped, last_saved) == LLM_STATUS_OK) {
        exit_code = EXIT_SUCCESS;
    }

    signal_cleanup_stop_file();
    trainer_destroy(&trainer);
    return exit_code;
}

int llm_run(int argc, const char *const *argv) {
    CLIOptions options;
    LlmCliParseStatus parse_status = cli_parse(argc, argv, &options);
    if (parse_status == LLM_CLI_PARSE_HELP) return EXIT_SUCCESS;
    if (parse_status != LLM_CLI_PARSE_OK)   return EXIT_FAILURE;

    switch (options.mode) {
        case LLM_MODE_INSPECT:
            return (checkpoint_inspect(options.paths.model_path) == LLM_STATUS_OK)
                 ? EXIT_SUCCESS
                 : EXIT_FAILURE;
        case LLM_MODE_GENERATE:
            return run_generate_mode(&options);
        case LLM_MODE_TRAIN:
            return run_train_mode(argv[0], &options);
    }
    return EXIT_FAILURE;
}

#ifndef LLM_NO_MAIN
int main(int argc, char **argv) {
    return llm_run(argc, (const char *const *)argv);
}
#endif
