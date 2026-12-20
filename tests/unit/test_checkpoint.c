#include "unity.h"
#include "checkpoint.h"
#include "model.h"
#include "utils.h"

#include <stdio.h>
#include <string.h>

/* Unit tests covering every function in src/train/checkpoint.c */

static const char *WEIGHTS_V3 = "build/test_ckpt_v3.bin";
static const char *WEIGHTS_V1 = "build/test_ckpt_v1.bin";
static const char *FULL_CKPT  = "build/test_ckpt_full.ckpt";
static const char *NOOPT_CKPT = "build/test_ckpt_noopt.ckpt";
static const char *BAD_FILE   = "build/test_ckpt_bad.bin";

void tearDown(void) {
    remove(WEIGHTS_V3);
    remove(WEIGHTS_V1);
    remove(FULL_CKPT);
    remove(NOOPT_CKPT);
    remove(BAD_FILE);
}

static GPT2Config sample_cfg(void) {
    GPT2Config cfg = {
        .max_seq_len = 8, .vocab_size = 10, .padded_vocab_size = 16,
        .num_layers = 1, .num_heads = 2, .channels = 8
    };
    return cfg;
}

static void test_save_load_and_inspect_weights_v3_and_v1(void) {
    GPT2 orig;
    uint64_t rng = 1234ULL;
    gpt2_init_random(&orig, sample_cfg(), &rng);

    /* Save and detect llm.c v3 .bin weights */
    TEST_ASSERT_EQUAL_INT(0, checkpoint_save_weights(&orig, WEIGHTS_V3));
    TEST_ASSERT_EQUAL_INT(CHECKPOINT_FORMAT_LLMC_WEIGHTS, checkpoint_detect_format(WEIGHTS_V3));
    TEST_ASSERT_EQUAL_INT(0, checkpoint_inspect(WEIGHTS_V3));

    /* Load via explicit loader and verify bit-exact weights */
    GPT2 loaded;
    TEST_ASSERT_EQUAL_INT(0, checkpoint_load_weights(&loaded, WEIGHTS_V3));
    TEST_ASSERT_EQUAL_SIZE_T(orig.num_parameters, loaded.num_parameters);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(orig.params_memory, loaded.params_memory, orig.num_parameters, 0.0f);
    gpt2_free(&loaded);

    /* Load via smart auto-detector */
    TrainingState st;
    CheckpointFormat fmt = CHECKPOINT_FORMAT_UNKNOWN;
    TEST_ASSERT_EQUAL_INT(0, checkpoint_load_auto(&loaded, &st, WEIGHTS_V3, &fmt));
    TEST_ASSERT_EQUAL_INT(CHECKPOINT_FORMAT_LLMC_WEIGHTS, fmt);
    TEST_ASSERT_EQUAL_INT(0, st.step);
    gpt2_free(&loaded);

    /* Legacy llm.c v1 model file (no padded vocab slot -> Vp == V) */
    GPT2Config v1_cfg = {8, 10, 10, 1, 2, 8};
    GPT2 v1_orig;
    gpt2_init_random(&v1_orig, v1_cfg, &rng);
    FILE *fp = FOPEN_CHECK(WEIGHTS_V1, "wb");
    int32_t hdr[256];
    memset(hdr, 0, sizeof(hdr));
    hdr[0] = LLMC_MODEL_MAGIC;
    hdr[1] = 1; /* version 1 */
    hdr[2] = v1_cfg.max_seq_len;
    hdr[3] = v1_cfg.vocab_size;
    hdr[4] = v1_cfg.num_layers;
    hdr[5] = v1_cfg.num_heads;
    hdr[6] = v1_cfg.channels;
    FWRITE_CHECK(hdr, sizeof(int32_t), 256, fp);
    FWRITE_CHECK(v1_orig.params_memory, sizeof(float), v1_orig.num_parameters, fp);
    fclose(fp);

    GPT2 v1_loaded;
    TEST_ASSERT_EQUAL_INT(0, checkpoint_load_weights(&v1_loaded, WEIGHTS_V1));
    TEST_ASSERT_EQUAL_INT(10, v1_loaded.config.padded_vocab_size);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(v1_orig.params_memory, v1_loaded.params_memory,
                                  v1_orig.num_parameters, 0.0f);
    TEST_ASSERT_EQUAL_INT(0, checkpoint_inspect(WEIGHTS_V1));

    gpt2_free(&v1_orig);
    gpt2_free(&v1_loaded);
    gpt2_free(&orig);
}

static void test_save_load_training_with_and_without_optimizer_state(void) {
    GPT2 orig;
    uint64_t rng = 888ULL;
    gpt2_init_random(&orig, sample_cfg(), &rng);

    TrainingState st_out = {
        .step = 42, .last_loss = 1.2345f, .rng_state = 999999ULL, .data_pos = 2048ULL
    };

    /* 1. Save WITHOUT optimizer buffers */
    TEST_ASSERT_EQUAL_INT(0, checkpoint_save_training(&orig, &st_out, NOOPT_CKPT));
    TEST_ASSERT_EQUAL_INT(CHECKPOINT_FORMAT_FULL_CKPT, checkpoint_detect_format(NOOPT_CKPT));
    TEST_ASSERT_EQUAL_INT(0, checkpoint_inspect(NOOPT_CKPT));

    GPT2 loaded;
    TrainingState st_in;
    TEST_ASSERT_EQUAL_INT(0, checkpoint_load_training(&loaded, &st_in, NOOPT_CKPT));
    TEST_ASSERT_NULL(loaded.m_memory);
    TEST_ASSERT_NULL(loaded.v_memory);
    TEST_ASSERT_EQUAL_INT(42, st_in.step);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 1.2345f, st_in.last_loss);
    TEST_ASSERT_EQUAL_UINT64(999999ULL, st_in.rng_state);
    TEST_ASSERT_EQUAL_UINT64(2048ULL, st_in.data_pos);
    gpt2_free(&loaded);

    /* 2. Save WITH AdamW m & v buffers */
    gpt2_ensure_optimizer_state(&orig);
    for (size_t i = 0; i < orig.num_parameters; i++) {
        orig.m_memory[i] = (float)i * 0.001f;
        orig.v_memory[i] = (float)i * 0.0001f;
    }

    TEST_ASSERT_EQUAL_INT(0, checkpoint_save_training(&orig, &st_out, FULL_CKPT));
    TEST_ASSERT_EQUAL_INT(0, checkpoint_inspect(FULL_CKPT));

    CheckpointFormat fmt = CHECKPOINT_FORMAT_UNKNOWN;
    TEST_ASSERT_EQUAL_INT(0, checkpoint_load_auto(&loaded, &st_in, FULL_CKPT, &fmt));
    TEST_ASSERT_EQUAL_INT(CHECKPOINT_FORMAT_FULL_CKPT, fmt);
    TEST_ASSERT_NOT_NULL(loaded.m_memory);
    TEST_ASSERT_NOT_NULL(loaded.v_memory);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(orig.params_memory, loaded.params_memory, orig.num_parameters, 0.0f);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(orig.m_memory, loaded.m_memory, orig.num_parameters, 0.0f);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(orig.v_memory, loaded.v_memory, orig.num_parameters, 0.0f);

    gpt2_free(&loaded);
    gpt2_free(&orig);
}

static void test_checkpoint_error_handling(void) {
    GPT2 model;
    TrainingState st;
    CheckpointFormat fmt;

    /* Missing / unknown files */
    TEST_ASSERT_EQUAL_INT(CHECKPOINT_FORMAT_UNKNOWN, checkpoint_detect_format("build/no_file.bin"));
    TEST_ASSERT_EQUAL_INT(-1, checkpoint_load_weights(&model, "build/no_file.bin"));
    TEST_ASSERT_EQUAL_INT(-1, checkpoint_load_training(&model, &st, "build/no_file.ckpt"));
    TEST_ASSERT_EQUAL_INT(-1, checkpoint_load_auto(&model, &st, "build/no_file.bin", &fmt));
    TEST_ASSERT_EQUAL_INT(-1, checkpoint_inspect("build/no_file.bin"));

    /* NULL/empty arguments on save */
    TEST_ASSERT_EQUAL_INT(-1, checkpoint_save_weights(NULL, WEIGHTS_V3));
    TEST_ASSERT_EQUAL_INT(-1, checkpoint_save_training(NULL, &st, FULL_CKPT));

    /* Garbage magic file */
    FILE *fp = FOPEN_CHECK(BAD_FILE, "wb");
    int32_t bad_hdr[256];
    memset(bad_hdr, 0, sizeof(bad_hdr));
    bad_hdr[0] = 11111111;
    FWRITE_CHECK(bad_hdr, sizeof(int32_t), 256, fp);
    fclose(fp);
    TEST_ASSERT_EQUAL_INT(CHECKPOINT_FORMAT_UNKNOWN, checkpoint_detect_format(BAD_FILE));
    TEST_ASSERT_EQUAL_INT(-1, checkpoint_load_weights(&model, BAD_FILE));
    TEST_ASSERT_EQUAL_INT(-1, checkpoint_load_training(&model, &st, BAD_FILE));

    /* Valid magic, unsupported version */
    fp = FOPEN_CHECK(BAD_FILE, "wb");
    bad_hdr[0] = LLMC_MODEL_MAGIC;
    bad_hdr[1] = 99;
    FWRITE_CHECK(bad_hdr, sizeof(int32_t), 256, fp);
    fclose(fp);
    TEST_ASSERT_EQUAL_INT(-1, checkpoint_load_weights(&model, BAD_FILE));

    /* Valid v3 magic & config, but truncated weights */
    fp = FOPEN_CHECK(BAD_FILE, "wb");
    bad_hdr[0] = LLMC_MODEL_MAGIC;
    bad_hdr[1] = 3;
    bad_hdr[2] = 8; bad_hdr[3] = 10; bad_hdr[4] = 1; bad_hdr[5] = 2; bad_hdr[6] = 8; bad_hdr[7] = 16;
    FWRITE_CHECK(bad_hdr, sizeof(int32_t), 256, fp);
    fclose(fp);
    TEST_ASSERT_EQUAL_INT(-1, checkpoint_load_weights(&model, BAD_FILE));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_save_load_and_inspect_weights_v3_and_v1);
    RUN_TEST(test_save_load_training_with_and_without_optimizer_state);
    RUN_TEST(test_checkpoint_error_handling);
    return UNITY_END();
}
