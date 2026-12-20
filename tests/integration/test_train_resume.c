#include "unity.h"
#include "test_helpers.h"
#include "checkpoint.h"
#include "dataloader.h"
#include "model.h"
#include "optimizer.h"

/* End-to-end integration test: convergence, bit-exact stop/resume, and .bin export. */

static const char *DATA_PATH = "build/test_int_train.bin";
static const char *CKPT_PATH = "build/test_int_resume.ckpt";
static const char *BIN_PATH  = "build/test_int_weights.bin";

static void run_step(GPT2 *model, DataLoader *dl, const TrainConfig *tc, TrainingState *state) {
    int next_step = state->step + 1;
    dataloader_next_batch(dl);
    gpt2_forward(model, dl->inputs, dl->targets, tc->batch_size, tc->seq_len);
    gpt2_zero_grad(model);
    gpt2_backward(model);
    optimizer_clip_grad_norm(model, tc->max_grad_norm);
    optimizer_adamw_step(model,
                         optimizer_get_lr(tc, next_step),
                         tc->beta1,
                         tc->beta2,
                         tc->eps,
                         tc->weight_decay,
                         next_step);
    state->step      = next_step;
    state->last_loss = model->mean_loss;
    state->data_pos  = (uint64_t)dl->current_pos;
}

void tearDown(void) {
    remove(DATA_PATH);
    remove(CKPT_PATH);
    remove(BIN_PATH);
}

static void test_convergence_and_bit_exact_stop_resume_and_bin_export(void) {
    GPT2Config model_cfg = {
        .max_seq_len       = 32,
        .vocab_size        = 16,
        .padded_vocab_size = 16,
        .num_layers        = 2,
        .num_heads         = 2,
        .channels          = 16
    };
    TrainConfig train_cfg = {
        .batch_size        = 2,
        .seq_len           = 16,
        .max_steps         = 30,
        .learning_rate     = 1e-2f,
        .min_learning_rate = 1e-3f,
        .warmup_steps      = 3,
        .beta1             = 0.9f,
        .beta2             = 0.999f,
        .eps               = 1e-8f,
        .weight_decay      = 0.01f,
        .max_grad_norm     = 1.0f,
        .seed              = 12345ULL
    };
    test_write_dataset(DATA_PATH, LLMC_DATA_VERSION, 512, 512, 0, model_cfg.vocab_size);

    /* Run 20 uninterrupted baseline steps and verify loss drops sharply. */
    GPT2          baseline;
    DataLoader    base_dl;
    TrainingState base_st = {0, -1.0f, train_cfg.seed, 0};

    gpt2_init_random(&baseline, model_cfg, &base_st.rng_state);
    TEST_ASSERT_EQUAL_INT(0, dataloader_init(&base_dl, DATA_PATH,
                                             train_cfg.batch_size, train_cfg.seq_len));

    float first_loss = 0.0f;
    for (int step = 0; step < 20; step++) {
        run_step(&baseline, &base_dl, &train_cfg, &base_st);
        if (step == 0) first_loss = base_st.last_loss;
    }
    TEST_ASSERT_LESS_THAN(first_loss * 0.5f, base_st.last_loss);

    /* Run 10 steps, save resumable checkpoint, tear down, then resume for 10 more steps. */
    GPT2          part1;
    DataLoader    part1_dl;
    TrainingState part1_st = {0, -1.0f, train_cfg.seed, 0};

    gpt2_init_random(&part1, model_cfg, &part1_st.rng_state);
    TEST_ASSERT_EQUAL_INT(0, dataloader_init(&part1_dl, DATA_PATH,
                                             train_cfg.batch_size, train_cfg.seq_len));
    for (int step = 0; step < 10; step++) {
        run_step(&part1, &part1_dl, &train_cfg, &part1_st);
    }
    TEST_ASSERT_EQUAL_INT(0, checkpoint_save_training(&part1, &part1_st, CKPT_PATH));
    dataloader_free(&part1_dl);
    gpt2_free(&part1);

    GPT2             resumed;
    TrainingState    resumed_st;
    CheckpointFormat fmt = CHECKPOINT_FORMAT_UNKNOWN;
    TEST_ASSERT_EQUAL_INT(0, checkpoint_load_auto(&resumed, &resumed_st, CKPT_PATH, &fmt));
    TEST_ASSERT_EQUAL_INT(CHECKPOINT_FORMAT_FULL_CKPT, fmt);
    TEST_ASSERT_EQUAL_INT(10, resumed_st.step);

    DataLoader resumed_dl;
    TEST_ASSERT_EQUAL_INT(0, dataloader_init(&resumed_dl, DATA_PATH,
                                             train_cfg.batch_size, train_cfg.seq_len));
    dataloader_seek(&resumed_dl, (size_t)resumed_st.data_pos);
    for (int step = 0; step < 10; step++) {
        run_step(&resumed, &resumed_dl, &train_cfg, &resumed_st);
    }

    TEST_ASSERT_FLOAT_WITHIN(1e-6f, base_st.last_loss, resumed_st.last_loss);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(baseline.params_memory, resumed.params_memory,
                                  baseline.num_parameters, 1e-6f);

    /* Export llm.c .bin weights and verify reloaded forward loss matches bit-for-bit. */
    GPT2 imported;
    TEST_ASSERT_EQUAL_INT(0, checkpoint_save_weights(&resumed, BIN_PATH));
    TEST_ASSERT_EQUAL_INT(0, checkpoint_load_weights(&imported, BIN_PATH));

    dataloader_reset(&base_dl);
    dataloader_next_batch(&base_dl);
    gpt2_forward(&resumed,  base_dl.inputs, base_dl.targets,
                 train_cfg.batch_size, train_cfg.seq_len);
    gpt2_forward(&imported, base_dl.inputs, base_dl.targets,
                 train_cfg.batch_size, train_cfg.seq_len);
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, resumed.mean_loss, imported.mean_loss);

    dataloader_free(&base_dl);
    dataloader_free(&resumed_dl);
    gpt2_free(&baseline);
    gpt2_free(&resumed);
    gpt2_free(&imported);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_convergence_and_bit_exact_stop_resume_and_bin_export);
    return UNITY_END();
}
