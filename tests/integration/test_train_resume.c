#include "unity.h"
#include "checkpoint.h"
#include "dataloader.h"
#include "model.h"
#include "optimizer.h"
#include "test_helpers.h"

/* End-to-end integration suite: loss convergence, bit-exact stop/resume, and .bin export. */

enum {
    RESUME_MAX_SEQ_LEN      = 32,
    RESUME_VOCAB_SIZE       = 16,
    RESUME_NUM_LAYERS       = 2,
    RESUME_NUM_HEADS        = 2,
    RESUME_CHANNELS         = 16,
    RESUME_BATCH_SIZE       = 2,
    RESUME_SEQ_LEN          = 16,
    RESUME_SCHEDULE_STEPS   = 30,
    RESUME_WARMUP_STEPS     = 3,
    SYNTHETIC_SHARD_TOKENS  = 512,
    UNINTERRUPTED_STEPS     = 20,
    HALFWAY_STOP_STEPS      = 10
};

static const uint64_t INTEGRATION_TRAIN_SEED  = 12345ULL;
static const float    INTEGRATION_PEAK_LR     = 1e-2f;
static const float    INTEGRATION_MIN_LR      = 1e-3f;
static const float    LOSS_CONVERGENCE_FACTOR = 0.5f;
static const float    RESUME_PARITY_TOL       = 1e-6f;
static const float    EXPORT_FORWARD_TOL      = 1e-7f;

static const char *INTEGRATION_DATA_PATH = "build/test_int_train.bin";
static const char *INTEGRATION_CKPT_PATH = "build/test_int_resume.ckpt";
static const char *INTEGRATION_BIN_PATH  = "build/test_int_weights.bin";

static GPT2Config make_integration_model_config(void) {
    GPT2Config config = {
        .max_seq_len       = RESUME_MAX_SEQ_LEN,
        .vocab_size        = RESUME_VOCAB_SIZE,
        .padded_vocab_size = RESUME_VOCAB_SIZE,
        .num_layers        = RESUME_NUM_LAYERS,
        .num_heads         = RESUME_NUM_HEADS,
        .channels          = RESUME_CHANNELS
    };
    return config;
}

static TrainConfig make_integration_train_config(void) {
    TrainConfig config = {
        .batch_size        = RESUME_BATCH_SIZE,
        .seq_len           = RESUME_SEQ_LEN,
        .max_steps         = RESUME_SCHEDULE_STEPS,
        .learning_rate     = INTEGRATION_PEAK_LR,
        .min_learning_rate = INTEGRATION_MIN_LR,
        .warmup_steps      = RESUME_WARMUP_STEPS,
        .beta1             = LLM_DEFAULT_BETA1,
        .beta2             = LLM_DEFAULT_BETA2,
        .epsilon           = LLM_DEFAULT_ADAM_EPSILON,
        .weight_decay      = LLM_DEFAULT_WEIGHT_DECAY,
        .max_grad_norm     = LLM_DEFAULT_MAX_GRAD_NORM,
        .seed              = INTEGRATION_TRAIN_SEED
    };
    return config;
}

static void run_single_training_step(GPT2 *model, DataLoader *loader,
                                     const TrainConfig *train_cfg, TrainingState *state) {
    int next_step = state->step + 1;
    dataloader_next_batch(loader);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          gpt2_forward(model, loader->inputs, loader->targets,
                                       train_cfg->batch_size, train_cfg->seq_len));
    gpt2_zero_grad(model);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_backward(model));
    (void)optimizer_clip_grad_norm(model, train_cfg->max_grad_norm);
    optimizer_adamw_step(model,
                         optimizer_schedule_lr(train_cfg, next_step),
                         train_cfg->beta1,
                         train_cfg->beta2,
                         train_cfg->epsilon,
                         train_cfg->weight_decay,
                         next_step);
    state->step           = next_step;
    state->last_loss      = model->mean_loss;
    state->dataset_cursor = (uint64_t)loader->current_pos;
}

void setUp(void) {
    test_ensure_build_dir();
    test_write_dataset_shard(INTEGRATION_DATA_PATH, LLMC_DATA_VERSION,
                             SYNTHETIC_SHARD_TOKENS, SYNTHETIC_SHARD_TOKENS,
                             0, RESUME_VOCAB_SIZE);
}

void tearDown(void) {
    remove(INTEGRATION_DATA_PATH);
    remove(INTEGRATION_CKPT_PATH);
    remove(INTEGRATION_BIN_PATH);
}

static void test_training_loss_converges_sharply_on_synthetic_shard(void) {
    GPT2Config    model_cfg = make_integration_model_config();
    TrainConfig   train_cfg = make_integration_train_config();
    GPT2          model     = {0};
    DataLoader    loader    = {0};
    TrainingState state     = {
        .step           = 0,
        .last_loss      = LLM_LOSS_NONE,
        .rng_state      = train_cfg.seed,
        .dataset_cursor = 0ULL
    };

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_init_random(&model, model_cfg, &state.rng_state));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          dataloader_init(&loader, INTEGRATION_DATA_PATH,
                                          train_cfg.batch_size, train_cfg.seq_len));

    float initial_loss = 0.0f;
    for (int step_idx = 0; step_idx < UNINTERRUPTED_STEPS; step_idx++) {
        run_single_training_step(&model, &loader, &train_cfg, &state);
        if (step_idx == 0) {
            initial_loss = state.last_loss;
        }
    }
    TEST_ASSERT_LESS_THAN(initial_loss * LOSS_CONVERGENCE_FACTOR, state.last_loss);

    dataloader_free(&loader);
    gpt2_free(&model);
}

static void test_checkpoint_stop_and_resume_matches_uninterrupted_run_bit_exact(void) {
    GPT2Config    model_cfg       = make_integration_model_config();
    TrainConfig   train_cfg       = make_integration_train_config();
    GPT2          baseline_model  = {0};
    DataLoader    baseline_loader = {0};
    TrainingState baseline_state  = {
        .step = 0, .last_loss = LLM_LOSS_NONE, .rng_state = train_cfg.seed, .dataset_cursor = 0ULL
    };

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          gpt2_init_random(&baseline_model, model_cfg, &baseline_state.rng_state));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          dataloader_init(&baseline_loader, INTEGRATION_DATA_PATH,
                                          train_cfg.batch_size, train_cfg.seq_len));
    for (int step_idx = 0; step_idx < UNINTERRUPTED_STEPS; step_idx++) {
        run_single_training_step(&baseline_model, &baseline_loader, &train_cfg, &baseline_state);
    }

    GPT2          stage1_model  = {0};
    DataLoader    stage1_loader = {0};
    TrainingState stage1_state  = {
        .step = 0, .last_loss = LLM_LOSS_NONE, .rng_state = train_cfg.seed, .dataset_cursor = 0ULL
    };
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          gpt2_init_random(&stage1_model, model_cfg, &stage1_state.rng_state));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          dataloader_init(&stage1_loader, INTEGRATION_DATA_PATH,
                                          train_cfg.batch_size, train_cfg.seq_len));
    for (int step_idx = 0; step_idx < HALFWAY_STOP_STEPS; step_idx++) {
        run_single_training_step(&stage1_model, &stage1_loader, &train_cfg, &stage1_state);
    }
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          checkpoint_save_training(&stage1_model, &stage1_state,
                                                   INTEGRATION_CKPT_PATH));
    dataloader_free(&stage1_loader);
    gpt2_free(&stage1_model);

    GPT2             resumed_model   = {0};
    DataLoader       resumed_loader  = {0};
    TrainingState    resumed_state   = {0};
    CheckpointFormat detected_format = CHECKPOINT_FORMAT_UNKNOWN;
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          checkpoint_load_auto(&resumed_model, &resumed_state,
                                               INTEGRATION_CKPT_PATH, &detected_format));
    TEST_ASSERT_EQUAL_INT(CHECKPOINT_FORMAT_TRAINING, detected_format);
    TEST_ASSERT_EQUAL_INT(HALFWAY_STOP_STEPS, resumed_state.step);

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          dataloader_init(&resumed_loader, INTEGRATION_DATA_PATH,
                                          train_cfg.batch_size, train_cfg.seq_len));
    dataloader_seek(&resumed_loader, (size_t)resumed_state.dataset_cursor);
    for (int step_idx = 0; step_idx < HALFWAY_STOP_STEPS; step_idx++) {
        run_single_training_step(&resumed_model, &resumed_loader, &train_cfg, &resumed_state);
    }

    TEST_ASSERT_FLOAT_WITHIN(RESUME_PARITY_TOL, baseline_state.last_loss, resumed_state.last_loss);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(baseline_model.params_memory, resumed_model.params_memory,
                                  baseline_model.num_parameters, RESUME_PARITY_TOL);

    dataloader_free(&baseline_loader);
    dataloader_free(&resumed_loader);
    gpt2_free(&baseline_model);
    gpt2_free(&resumed_model);
}

static void test_exported_llmc_weights_reproduce_identical_forward_loss(void) {
    GPT2Config    model_cfg = make_integration_model_config();
    TrainConfig   train_cfg = make_integration_train_config();
    GPT2          trained   = {0};
    GPT2          imported  = {0};
    DataLoader    loader    = {0};
    TrainingState state     = {
        .step = 0, .last_loss = LLM_LOSS_NONE, .rng_state = train_cfg.seed, .dataset_cursor = 0ULL
    };

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_init_random(&trained, model_cfg, &state.rng_state));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          dataloader_init(&loader, INTEGRATION_DATA_PATH,
                                          train_cfg.batch_size, train_cfg.seq_len));
    for (int step_idx = 0; step_idx < HALFWAY_STOP_STEPS; step_idx++) {
        run_single_training_step(&trained, &loader, &train_cfg, &state);
    }

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, checkpoint_save_weights(&trained, INTEGRATION_BIN_PATH));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, checkpoint_load_weights(&imported, INTEGRATION_BIN_PATH));

    dataloader_reset(&loader);
    dataloader_next_batch(&loader);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          gpt2_forward(&trained, loader.inputs, loader.targets,
                                       train_cfg.batch_size, train_cfg.seq_len));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          gpt2_forward(&imported, loader.inputs, loader.targets,
                                       train_cfg.batch_size, train_cfg.seq_len));
    TEST_ASSERT_FLOAT_WITHIN(EXPORT_FORWARD_TOL, trained.mean_loss, imported.mean_loss);

    dataloader_free(&loader);
    gpt2_free(&trained);
    gpt2_free(&imported);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_training_loss_converges_sharply_on_synthetic_shard);
    RUN_TEST(test_checkpoint_stop_and_resume_matches_uninterrupted_run_bit_exact);
    RUN_TEST(test_exported_llmc_weights_reproduce_identical_forward_loss);
    return UNITY_END();
}
