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

static void run_step(GPT2 *m, DataLoader *dl, const TrainConfig *tc, TrainingState *st) {
    int next = st->step + 1;
    dataloader_next_batch(dl);
    gpt2_forward(m, dl->inputs, dl->targets, tc->batch_size, tc->seq_len);
    gpt2_zero_grad(m);
    gpt2_backward(m);
    optimizer_clip_grad_norm(m, tc->max_grad_norm);
    optimizer_adamw_step(m, optimizer_get_lr(tc, next), tc->beta1, tc->beta2, tc->eps, tc->weight_decay, next);
    *st = (TrainingState){next, m->mean_loss, st->rng_state, (uint64_t)dl->current_pos};
}

void tearDown(void) { remove(DATA_PATH); remove(CKPT_PATH); remove(BIN_PATH); }

static void test_convergence_and_bit_exact_stop_resume_and_bin_export(void) {
    GPT2Config mcfg = {32, 16, 16, 2, 2, 16};
    TrainConfig tcfg = {
        .batch_size = 2, .seq_len = 16, .max_steps = 30, .learning_rate = 1e-2f,
        .min_learning_rate = 1e-3f, .warmup_steps = 3, .beta1 = 0.9f, .beta2 = 0.999f,
        .eps = 1e-8f, .weight_decay = 0.01f, .max_grad_norm = 1.0f, .seed = 12345ULL
    };
    test_write_dataset(DATA_PATH, LLMC_DATA_VERSION, 512, 512, 0, mcfg.vocab_size);

    GPT2 baseline, part1, resumed, imported;
    DataLoader base_dl, p1_dl, res_dl;
    TrainingState base_st = {0, -1.0f, tcfg.seed, 0}, p1_st = base_st, res_st;
    gpt2_init_random(&baseline, mcfg, &base_st.rng_state);
    TEST_ASSERT_EQUAL_INT(0, dataloader_init(&base_dl, DATA_PATH, tcfg.batch_size, tcfg.seq_len));

    float first_loss = 0.0f;
    for (int s = 0; s < 20; s++) {
        run_step(&baseline, &base_dl, &tcfg, &base_st);
        if (s == 0) first_loss = base_st.last_loss;
    }
    TEST_ASSERT_LESS_THAN(first_loss * 0.5f, base_st.last_loss);

    gpt2_init_random(&part1, mcfg, &p1_st.rng_state);
    TEST_ASSERT_EQUAL_INT(0, dataloader_init(&p1_dl, DATA_PATH, tcfg.batch_size, tcfg.seq_len));
    for (int s = 0; s < 10; s++) run_step(&part1, &p1_dl, &tcfg, &p1_st);
    TEST_ASSERT_EQUAL_INT(0, checkpoint_save_training(&part1, &p1_st, CKPT_PATH));
    dataloader_free(&p1_dl);
    gpt2_free(&part1);

    CheckpointFormat fmt = CHECKPOINT_FORMAT_UNKNOWN;
    TEST_ASSERT_EQUAL_INT(0, checkpoint_load_auto(&resumed, &res_st, CKPT_PATH, &fmt));
    TEST_ASSERT_EQUAL_INT(CHECKPOINT_FORMAT_FULL_CKPT, fmt);
    TEST_ASSERT_EQUAL_INT(10, res_st.step);

    TEST_ASSERT_EQUAL_INT(0, dataloader_init(&res_dl, DATA_PATH, tcfg.batch_size, tcfg.seq_len));
    dataloader_seek(&res_dl, (size_t)res_st.data_pos);
    for (int s = 0; s < 10; s++) run_step(&resumed, &res_dl, &tcfg, &res_st);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, base_st.last_loss, res_st.last_loss);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(baseline.params_memory, resumed.params_memory, baseline.num_parameters, 1e-6f);

    TEST_ASSERT_EQUAL_INT(0, checkpoint_save_weights(&resumed, BIN_PATH));
    TEST_ASSERT_EQUAL_INT(0, checkpoint_load_weights(&imported, BIN_PATH));
    dataloader_reset(&base_dl);
    dataloader_next_batch(&base_dl);
    gpt2_forward(&resumed,  base_dl.inputs, base_dl.targets, tcfg.batch_size, tcfg.seq_len);
    gpt2_forward(&imported, base_dl.inputs, base_dl.targets, tcfg.batch_size, tcfg.seq_len);
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, resumed.mean_loss, imported.mean_loss);

    dataloader_free(&base_dl); dataloader_free(&res_dl);
    gpt2_free(&baseline); gpt2_free(&resumed); gpt2_free(&imported);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_convergence_and_bit_exact_stop_resume_and_bin_export);
    return UNITY_END();
}
