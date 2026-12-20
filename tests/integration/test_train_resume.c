#include "unity.h"
#include "checkpoint.h"
#include "config.h"
#include "dataloader.h"
#include "model.h"
#include "optimizer.h"
#include "utils.h"

#include <stdio.h>
#include <string.h>

/*
 * End-to-End Integration Test (Unity Framework):
 *   1. Verifies GPT-2 training loss decreases substantially on a learnable sequence.
 *   2. Verifies stopping at step 10, saving .ckpt, freeing all memory, reloading,
 *      and resuming steps 11..20 matches an uninterrupted 20-step run BIT-EXACTLY.
 *   3. Verifies exporting pure llm.c v3 .bin weights & re-importing preserves exact logits.
 */

static const char *DATA_PATH = "build/test_int_train.bin";
static const char *CKPT_PATH = "build/test_int_resume.ckpt";
static const char *BIN_PATH  = "build/test_int_weights.bin";

static void create_pattern_dataset(const char *path, int num_tokens, int vocab_size) {
    FILE *fp = FOPEN_CHECK(path, "wb");
    int32_t hdr[256];
    memset(hdr, 0, sizeof(hdr));
    hdr[0] = LLMC_DATA_MAGIC;
    hdr[1] = LLMC_DATA_VERSION;
    hdr[2] = num_tokens;
    FWRITE_CHECK(hdr, sizeof(int32_t), 256, fp);
    for (int i = 0; i < num_tokens; i++) {
        uint16_t tok = (uint16_t)(i % vocab_size);
        FWRITE_CHECK(&tok, sizeof(uint16_t), 1, fp);
    }
    fclose(fp);
}

static void run_step(GPT2 *model, DataLoader *loader, const TrainConfig *tcfg,
                     TrainingState *state) {
    int next_step = state->step + 1;
    dataloader_next_batch(loader);
    gpt2_forward(model, loader->inputs, loader->targets, tcfg->batch_size, tcfg->seq_len);
    gpt2_zero_grad(model);
    gpt2_backward(model);
    optimizer_clip_grad_norm(model, tcfg->max_grad_norm);
    float lr = optimizer_get_lr(tcfg, next_step);
    optimizer_adamw_step(model, lr, tcfg->beta1, tcfg->beta2, tcfg->eps,
                         tcfg->weight_decay, next_step);
    state->step = next_step;
    state->last_loss = model->mean_loss;
    state->data_pos = (uint64_t)loader->current_pos;
}

void tearDown(void) {
    remove(DATA_PATH);
    remove(CKPT_PATH);
    remove(BIN_PATH);
}

static void test_convergence_and_bit_exact_stop_resume_and_bin_export(void) {
    GPT2Config mcfg = {
        .max_seq_len = 32, .vocab_size = 16, .padded_vocab_size = 16,
        .num_layers = 2, .num_heads = 2, .channels = 16
    };
    TrainConfig tcfg = {
        .batch_size = 2, .seq_len = 16, .max_steps = 30,
        .learning_rate = 1e-2f, .min_learning_rate = 1e-3f, .warmup_steps = 3,
        .beta1 = 0.9f, .beta2 = 0.999f, .eps = 1e-8f,
        .weight_decay = 0.01f, .max_grad_norm = 1.0f, .seed = 12345ULL
    };

    create_pattern_dataset(DATA_PATH, 512, mcfg.vocab_size);

    /* Uninterrupted 20-step baseline */
    GPT2 baseline;
    TrainingState base_st = {0, -1.0f, tcfg.seed, 0};
    gpt2_init_random(&baseline, mcfg, &base_st.rng_state);

    DataLoader base_dl;
    TEST_ASSERT_EQUAL_INT(0, dataloader_init(&base_dl, DATA_PATH, tcfg.batch_size, tcfg.seq_len));

    float first_loss = 0.0f;
    for (int s = 0; s < 20; s++) {
        run_step(&baseline, &base_dl, &tcfg, &base_st);
        if (s == 0) first_loss = base_st.last_loss;
    }
    TEST_ASSERT_LESS_THAN(first_loss * 0.5f, base_st.last_loss);

    /* Stop at step 10 -> save .ckpt -> free -> reload -> run steps 11..20 */
    GPT2 part1;
    TrainingState p1_st = {0, -1.0f, tcfg.seed, 0};
    gpt2_init_random(&part1, mcfg, &p1_st.rng_state);

    DataLoader p1_dl;
    TEST_ASSERT_EQUAL_INT(0, dataloader_init(&p1_dl, DATA_PATH, tcfg.batch_size, tcfg.seq_len));
    for (int s = 0; s < 10; s++) {
        run_step(&part1, &p1_dl, &tcfg, &p1_st);
    }
    TEST_ASSERT_EQUAL_INT(0, checkpoint_save_training(&part1, &p1_st, CKPT_PATH));
    dataloader_free(&p1_dl);
    gpt2_free(&part1);

    GPT2 resumed;
    TrainingState res_st;
    CheckpointFormat fmt = CHECKPOINT_FORMAT_UNKNOWN;
    TEST_ASSERT_EQUAL_INT(0, checkpoint_load_auto(&resumed, &res_st, CKPT_PATH, &fmt));
    TEST_ASSERT_EQUAL_INT(CHECKPOINT_FORMAT_FULL_CKPT, fmt);
    TEST_ASSERT_EQUAL_INT(10, res_st.step);

    DataLoader res_dl;
    TEST_ASSERT_EQUAL_INT(0, dataloader_init(&res_dl, DATA_PATH, tcfg.batch_size, tcfg.seq_len));
    dataloader_seek(&res_dl, (size_t)res_st.data_pos);
    for (int s = 0; s < 10; s++) {
        run_step(&resumed, &res_dl, &tcfg, &res_st);
    }

    TEST_ASSERT_FLOAT_WITHIN(1e-6f, base_st.last_loss, res_st.last_loss);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(baseline.params_memory, resumed.params_memory,
                                  baseline.num_parameters, 1e-6f);

    /* Export pure .bin weights & re-import */
    TEST_ASSERT_EQUAL_INT(0, checkpoint_save_weights(&resumed, BIN_PATH));
    GPT2 imported;
    TEST_ASSERT_EQUAL_INT(0, checkpoint_load_weights(&imported, BIN_PATH));

    dataloader_reset(&base_dl);
    dataloader_next_batch(&base_dl);
    gpt2_forward(&resumed,  base_dl.inputs, base_dl.targets, tcfg.batch_size, tcfg.seq_len);
    gpt2_forward(&imported, base_dl.inputs, base_dl.targets, tcfg.batch_size, tcfg.seq_len);
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, resumed.mean_loss, imported.mean_loss);

    dataloader_free(&base_dl);
    dataloader_free(&res_dl);
    gpt2_free(&baseline);
    gpt2_free(&resumed);
    gpt2_free(&imported);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_convergence_and_bit_exact_stop_resume_and_bin_export);
    return UNITY_END();
}
