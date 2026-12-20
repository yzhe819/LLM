#include "unity.h"
#include "test_helpers.h"
#include "checkpoint.h"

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

static void test_save_load_and_inspect_weights_v3_and_v1(void) {
    GPT2     orig;
    GPT2     loaded;
    GPT2     v1_orig;
    GPT2     v1_loaded;
    uint64_t rng = 1234ULL;

    gpt2_init_random(&orig, test_tiny_cfg(), &rng);

    TEST_ASSERT_EQUAL_INT(0, checkpoint_save_weights(&orig, WEIGHTS_V3));
    TEST_ASSERT_EQUAL_INT(CHECKPOINT_FORMAT_LLMC_WEIGHTS, checkpoint_detect_format(WEIGHTS_V3));
    TEST_ASSERT_EQUAL_INT(0, checkpoint_inspect(WEIGHTS_V3));

    TEST_ASSERT_EQUAL_INT(0, checkpoint_load_weights(&loaded, WEIGHTS_V3));
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(orig.params_memory, loaded.params_memory,
                                  orig.num_parameters, 0.0f);
    gpt2_free(&loaded);

    TrainingState    st;
    CheckpointFormat fmt = CHECKPOINT_FORMAT_UNKNOWN;
    TEST_ASSERT_EQUAL_INT(0, checkpoint_load_auto(&loaded, &st, WEIGHTS_V3, &fmt));
    TEST_ASSERT_EQUAL_INT(CHECKPOINT_FORMAT_LLMC_WEIGHTS, fmt);
    TEST_ASSERT_EQUAL_INT(0, st.step);
    gpt2_free(&loaded);

    GPT2Config v1_cfg = {8, 10, 10, 1, 2, 8};
    gpt2_init_random(&v1_orig, v1_cfg, &rng);

    FILE *fp = FOPEN_CHECK(WEIGHTS_V1, "wb");
    int32_t hdr[LLM_HEADER_INTS] = {LLMC_MODEL_MAGIC, 1, 8, 10, 1, 2, 8};
    FWRITE_CHECK(hdr, sizeof(int32_t), LLM_HEADER_INTS, fp);
    FWRITE_CHECK(v1_orig.params_memory, sizeof(float), v1_orig.num_parameters, fp);
    fclose(fp);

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
    GPT2     orig;
    GPT2     loaded;
    uint64_t rng = 888ULL;
    gpt2_init_random(&orig, test_tiny_cfg(), &rng);

    TrainingState st_out = {42, 1.2345f, 999999ULL, 2048ULL};
    TrainingState st_in;

    TEST_ASSERT_EQUAL_INT(0, checkpoint_save_training(&orig, &st_out, NOOPT_CKPT));
    TEST_ASSERT_EQUAL_INT(CHECKPOINT_FORMAT_FULL_CKPT, checkpoint_detect_format(NOOPT_CKPT));
    TEST_ASSERT_EQUAL_INT(0, checkpoint_inspect(NOOPT_CKPT));
    TEST_ASSERT_EQUAL_INT(0, checkpoint_load_training(&loaded, &st_in, NOOPT_CKPT));
    TEST_ASSERT_NULL(loaded.m_memory);
    TEST_ASSERT_EQUAL_INT(42, st_in.step);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 1.2345f, st_in.last_loss);
    TEST_ASSERT_EQUAL_UINT64(999999ULL, st_in.rng_state);
    TEST_ASSERT_EQUAL_UINT64(2048ULL, st_in.data_pos);
    gpt2_free(&loaded);

    gpt2_ensure_optimizer_state(&orig);
    for (size_t i = 0; i < orig.num_parameters; i++) {
        orig.m_memory[i] = (float)i * 1e-3f;
        orig.v_memory[i] = (float)i * 1e-4f;
    }

    TEST_ASSERT_EQUAL_INT(0, checkpoint_save_training(&orig, &st_out, FULL_CKPT));
    TEST_ASSERT_EQUAL_INT(0, checkpoint_inspect(FULL_CKPT));

    CheckpointFormat fmt = CHECKPOINT_FORMAT_UNKNOWN;
    TEST_ASSERT_EQUAL_INT(0, checkpoint_load_auto(&loaded, &st_in, FULL_CKPT, &fmt));
    TEST_ASSERT_EQUAL_INT(CHECKPOINT_FORMAT_FULL_CKPT, fmt);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(orig.m_memory, loaded.m_memory, orig.num_parameters, 0.0f);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(orig.v_memory, loaded.v_memory, orig.num_parameters, 0.0f);

    gpt2_free(&loaded);
    gpt2_free(&orig);
}

static void test_checkpoint_error_and_security_handling(void) {
    GPT2             model;
    TrainingState    st;
    CheckpointFormat fmt;

    TEST_ASSERT_EQUAL_INT(CHECKPOINT_FORMAT_UNKNOWN, checkpoint_detect_format(NULL));
    TEST_ASSERT_EQUAL_INT(CHECKPOINT_FORMAT_UNKNOWN, checkpoint_detect_format("build/no_file.bin"));
    TEST_ASSERT_EQUAL_INT(-1, checkpoint_load_weights(&model, "build/no_file.bin"));
    TEST_ASSERT_EQUAL_INT(-1, checkpoint_load_training(&model, &st, "build/no_file.ckpt"));
    TEST_ASSERT_EQUAL_INT(-1, checkpoint_load_auto(&model, &st, "build/no_file.bin", &fmt));
    TEST_ASSERT_EQUAL_INT(-1, checkpoint_inspect("build/no_file.bin"));
    TEST_ASSERT_EQUAL_INT(-1, checkpoint_save_weights(NULL, WEIGHTS_V3));
    TEST_ASSERT_EQUAL_INT(-1, checkpoint_save_training(NULL, &st, FULL_CKPT));

    /* Corrupt config in checkpoint_inspect & negative step in load_training must be rejected. */
    int32_t bad_cfg[LLM_HEADER_INTS] = {LLMC_MODEL_MAGIC, 3, 8, 10, 1, 0, -4, 16};
    FILE *fp = FOPEN_CHECK(BAD_FILE, "wb");
    FWRITE_CHECK(bad_cfg, sizeof(int32_t), LLM_HEADER_INTS, fp);
    fclose(fp);
    TEST_ASSERT_EQUAL_INT(-1, checkpoint_inspect(BAD_FILE));
    TEST_ASSERT_EQUAL_INT(-1, checkpoint_load_weights(&model, BAD_FILE));

    int32_t neg_step[LLM_HEADER_INTS] = {LLM_CKPT_MAGIC, 1, 8, 10, 1, 2, 8, 16, -5, 0};
    fp = FOPEN_CHECK(BAD_FILE, "wb");
    FWRITE_CHECK(neg_step, sizeof(int32_t), LLM_HEADER_INTS, fp);
    fclose(fp);
    TEST_ASSERT_EQUAL_INT(-1, checkpoint_load_training(&model, &st, BAD_FILE));

    /* Truncated valid v3 weights must fail cleanly. */
    int32_t trunc[LLM_HEADER_INTS] = {LLMC_MODEL_MAGIC, 3, 8, 10, 1, 2, 8, 16};
    fp = FOPEN_CHECK(BAD_FILE, "wb");
    FWRITE_CHECK(trunc, sizeof(int32_t), LLM_HEADER_INTS, fp);
    fclose(fp);
    TEST_ASSERT_EQUAL_INT(-1, checkpoint_load_weights(&model, BAD_FILE));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_save_load_and_inspect_weights_v3_and_v1);
    RUN_TEST(test_save_load_training_with_and_without_optimizer_state);
    RUN_TEST(test_checkpoint_error_and_security_handling);
    return UNITY_END();
}
