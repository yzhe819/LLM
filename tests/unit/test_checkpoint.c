#include "unity.h"
#include "checkpoint.h"
#include "test_helpers.h"

enum {
    V1_LEGACY_MAX_SEQ   = 8,
    V1_LEGACY_VOCAB     = 10,
    V1_LEGACY_LAYERS    = 1,
    V1_LEGACY_HEADS     = 2,
    V1_LEGACY_CHANNELS  = 8,
    SAVED_TRAIN_STEP    = 42,
    NEGATIVE_TRAIN_STEP = -5,
    CORRUPT_CHANNELS    = -4
};

static const uint64_t WEIGHTS_RNG_SEED     = 1234ULL;
static const uint64_t CKPT_RNG_SEED        = 888ULL;
static const uint64_t SAVED_PRNG_STATE     = 999999ULL;
static const uint64_t SAVED_DATASET_CURSOR = 2048ULL;
static const float    SAVED_TRAIN_LOSS     = 1.2345f;
static const float    FIRST_MOMENT_SCALE   = 1e-3f;
static const float    SECOND_MOMENT_SCALE  = 1e-4f;
static const float    EXACT_LOSS_TOL       = 1e-6f;

static const char *WEIGHTS_V3_PATH = "build/test_ckpt_v3.bin";
static const char *WEIGHTS_V1_PATH = "build/test_ckpt_v1.bin";
static const char *FULL_CKPT_PATH  = "build/test_ckpt_full.ckpt";
static const char *NOOPT_CKPT_PATH = "build/test_ckpt_noopt.ckpt";
static const char *CORRUPT_PATH    = "build/test_ckpt_bad.bin";

void setUp(void) {
    test_ensure_build_dir();
}

void tearDown(void) {
    remove(WEIGHTS_V3_PATH);
    remove(WEIGHTS_V1_PATH);
    remove(FULL_CKPT_PATH);
    remove(NOOPT_CKPT_PATH);
    remove(CORRUPT_PATH);
}

static void test_weights_v3_and_legacy_v1_roundtrip_and_inspection(void) {
    GPT2     source_model = {0};
    GPT2     loaded_model = {0};
    GPT2     v1_source    = {0};
    GPT2     v1_loaded    = {0};
    uint64_t rng          = WEIGHTS_RNG_SEED;

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          gpt2_init_random(&source_model, test_make_tiny_gpt2_config(), &rng));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, checkpoint_save_weights(&source_model, WEIGHTS_V3_PATH));
    TEST_ASSERT_EQUAL_INT(CHECKPOINT_FORMAT_LLMC_WEIGHTS,
                          checkpoint_detect_format(WEIGHTS_V3_PATH));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, checkpoint_inspect(WEIGHTS_V3_PATH));

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, checkpoint_load_weights(&loaded_model, WEIGHTS_V3_PATH));
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(source_model.params_memory, loaded_model.params_memory,
                                  source_model.num_parameters, 0.0f);

    /* Reloading into an already-allocated GPT2 must release old buffers without leaking. */
    TrainingState    restored_state  = {0};
    CheckpointFormat detected_format = CHECKPOINT_FORMAT_UNKNOWN;
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          checkpoint_load_auto(&loaded_model, &restored_state,
                                               WEIGHTS_V3_PATH, &detected_format));
    TEST_ASSERT_EQUAL_INT(CHECKPOINT_FORMAT_LLMC_WEIGHTS, detected_format);
    TEST_ASSERT_EQUAL_INT(0, restored_state.step);
    gpt2_free(&loaded_model);

    GPT2Config v1_cfg = {
        .max_seq_len       = V1_LEGACY_MAX_SEQ,
        .vocab_size        = V1_LEGACY_VOCAB,
        .padded_vocab_size = V1_LEGACY_VOCAB,
        .num_layers        = V1_LEGACY_LAYERS,
        .num_heads         = V1_LEGACY_HEADS,
        .channels          = V1_LEGACY_CHANNELS
    };
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_init_random(&v1_source, v1_cfg, &rng));

    FILE *v1_file = FOPEN_CHECK(WEIGHTS_V1_PATH, "wb");
    int32_t header[LLM_HEADER_INTS] = {0};
    header[LLM_MODEL_HDR_MAGIC]       = LLMC_MODEL_MAGIC;
    header[LLM_MODEL_HDR_VERSION]     = LLMC_MODEL_VERSION_V1;
    header[LLM_MODEL_HDR_MAX_SEQ_LEN] = V1_LEGACY_MAX_SEQ;
    header[LLM_MODEL_HDR_VOCAB_SIZE]  = V1_LEGACY_VOCAB;
    header[LLM_MODEL_HDR_NUM_LAYERS]  = V1_LEGACY_LAYERS;
    header[LLM_MODEL_HDR_NUM_HEADS]   = V1_LEGACY_HEADS;
    header[LLM_MODEL_HDR_CHANNELS]    = V1_LEGACY_CHANNELS;
    FWRITE_CHECK(header, sizeof(int32_t), LLM_HEADER_INTS, v1_file);
    FWRITE_CHECK(v1_source.params_memory, sizeof(float), v1_source.num_parameters, v1_file);
    fclose(v1_file);

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, checkpoint_load_weights(&v1_loaded, WEIGHTS_V1_PATH));
    TEST_ASSERT_EQUAL_INT(V1_LEGACY_VOCAB, v1_loaded.config.padded_vocab_size);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(v1_source.params_memory, v1_loaded.params_memory,
                                  v1_source.num_parameters, 0.0f);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, checkpoint_inspect(WEIGHTS_V1_PATH));

    gpt2_free(&v1_source);
    gpt2_free(&v1_loaded);
    gpt2_free(&source_model);
}

static void test_training_checkpoint_roundtrip_with_and_without_adamw_moments(void) {
    GPT2     source_model = {0};
    GPT2     loaded_model = {0};
    uint64_t rng          = CKPT_RNG_SEED;
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          gpt2_init_random(&source_model, test_make_tiny_gpt2_config(), &rng));

    TrainingState saved_state = {
        .step           = SAVED_TRAIN_STEP,
        .last_loss      = SAVED_TRAIN_LOSS,
        .rng_state      = SAVED_PRNG_STATE,
        .dataset_cursor = SAVED_DATASET_CURSOR
    };
    TrainingState loaded_state = {0};

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          checkpoint_save_training(&source_model, &saved_state, NOOPT_CKPT_PATH));
    TEST_ASSERT_EQUAL_INT(CHECKPOINT_FORMAT_TRAINING, checkpoint_detect_format(NOOPT_CKPT_PATH));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, checkpoint_inspect(NOOPT_CKPT_PATH));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          checkpoint_load_training(&loaded_model, &loaded_state, NOOPT_CKPT_PATH));
    TEST_ASSERT_NULL(loaded_model.first_moments);
    TEST_ASSERT_EQUAL_INT(SAVED_TRAIN_STEP, loaded_state.step);
    TEST_ASSERT_FLOAT_WITHIN(EXACT_LOSS_TOL, SAVED_TRAIN_LOSS, loaded_state.last_loss);
    TEST_ASSERT_EQUAL_UINT64(SAVED_PRNG_STATE, loaded_state.rng_state);
    TEST_ASSERT_EQUAL_UINT64(SAVED_DATASET_CURSOR, loaded_state.dataset_cursor);

    gpt2_ensure_optimizer_state(&source_model);
    for (size_t idx = 0; idx < source_model.num_parameters; idx++) {
        source_model.first_moments[idx]  = (float)idx * FIRST_MOMENT_SCALE;
        source_model.second_moments[idx] = (float)idx * SECOND_MOMENT_SCALE;
    }

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          checkpoint_save_training(&source_model, &saved_state, FULL_CKPT_PATH));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, checkpoint_inspect(FULL_CKPT_PATH));

    CheckpointFormat detected_format = CHECKPOINT_FORMAT_UNKNOWN;
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          checkpoint_load_auto(&loaded_model, &loaded_state,
                                               FULL_CKPT_PATH, &detected_format));
    TEST_ASSERT_EQUAL_INT(CHECKPOINT_FORMAT_TRAINING, detected_format);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(source_model.first_moments, loaded_model.first_moments,
                                  source_model.num_parameters, 0.0f);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(source_model.second_moments, loaded_model.second_moments,
                                  source_model.num_parameters, 0.0f);

    gpt2_free(&loaded_model);
    gpt2_free(&source_model);
}

static void test_checkpoint_rejects_missing_corrupt_and_truncated_files(void) {
    GPT2             model           = {0};
    TrainingState    state           = {0};
    CheckpointFormat detected_format = CHECKPOINT_FORMAT_UNKNOWN;

    TEST_ASSERT_EQUAL_INT(CHECKPOINT_FORMAT_UNKNOWN, checkpoint_detect_format(NULL));
    TEST_ASSERT_EQUAL_INT(CHECKPOINT_FORMAT_UNKNOWN,
                          checkpoint_detect_format("build/no_file.bin"));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, checkpoint_load_weights(&model, "build/no_file.bin"));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR,
                          checkpoint_load_training(&model, &state, "build/no_file.ckpt"));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR,
                          checkpoint_load_auto(&model, &state,
                                               "build/no_file.bin", &detected_format));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, checkpoint_inspect("build/no_file.bin"));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, checkpoint_save_weights(NULL, WEIGHTS_V3_PATH));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR,
                          checkpoint_save_training(NULL, &state, FULL_CKPT_PATH));

    int32_t bad_cfg_header[LLM_HEADER_INTS] = {0};
    bad_cfg_header[LLM_MODEL_HDR_MAGIC]        = LLMC_MODEL_MAGIC;
    bad_cfg_header[LLM_MODEL_HDR_VERSION]      = LLMC_MODEL_VERSION;
    bad_cfg_header[LLM_MODEL_HDR_MAX_SEQ_LEN]  = TEST_TINY_MAX_SEQ_LEN;
    bad_cfg_header[LLM_MODEL_HDR_VOCAB_SIZE]   = TEST_TINY_VOCAB_SIZE;
    bad_cfg_header[LLM_MODEL_HDR_NUM_LAYERS]   = TEST_TINY_NUM_LAYERS;
    bad_cfg_header[LLM_MODEL_HDR_NUM_HEADS]    = 0;
    bad_cfg_header[LLM_MODEL_HDR_CHANNELS]     = CORRUPT_CHANNELS;
    bad_cfg_header[LLM_MODEL_HDR_PADDED_VOCAB] = TEST_TINY_PADDED_VOCAB;
    FILE *corrupt_file = FOPEN_CHECK(CORRUPT_PATH, "wb");
    FWRITE_CHECK(bad_cfg_header, sizeof(int32_t), LLM_HEADER_INTS, corrupt_file);
    fclose(corrupt_file);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, checkpoint_inspect(CORRUPT_PATH));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, checkpoint_load_weights(&model, CORRUPT_PATH));

    int32_t neg_step_header[LLM_HEADER_INTS] = {0};
    neg_step_header[LLM_CKPT_HDR_MAGIC]        = LLM_CKPT_MAGIC;
    neg_step_header[LLM_CKPT_HDR_VERSION]      = LLM_CKPT_VERSION;
    neg_step_header[LLM_CKPT_HDR_MAX_SEQ_LEN]  = TEST_TINY_MAX_SEQ_LEN;
    neg_step_header[LLM_CKPT_HDR_VOCAB_SIZE]   = TEST_TINY_VOCAB_SIZE;
    neg_step_header[LLM_CKPT_HDR_NUM_LAYERS]   = TEST_TINY_NUM_LAYERS;
    neg_step_header[LLM_CKPT_HDR_NUM_HEADS]    = TEST_TINY_NUM_HEADS;
    neg_step_header[LLM_CKPT_HDR_CHANNELS]     = TEST_TINY_CHANNELS;
    neg_step_header[LLM_CKPT_HDR_PADDED_VOCAB] = TEST_TINY_PADDED_VOCAB;
    neg_step_header[LLM_CKPT_HDR_STEP]         = NEGATIVE_TRAIN_STEP;
    corrupt_file = FOPEN_CHECK(CORRUPT_PATH, "wb");
    FWRITE_CHECK(neg_step_header, sizeof(int32_t), LLM_HEADER_INTS, corrupt_file);
    fclose(corrupt_file);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR,
                          checkpoint_load_training(&model, &state, CORRUPT_PATH));

    int32_t truncated_header[LLM_HEADER_INTS] = {0};
    truncated_header[LLM_MODEL_HDR_MAGIC]        = LLMC_MODEL_MAGIC;
    truncated_header[LLM_MODEL_HDR_VERSION]      = LLMC_MODEL_VERSION;
    truncated_header[LLM_MODEL_HDR_MAX_SEQ_LEN]  = TEST_TINY_MAX_SEQ_LEN;
    truncated_header[LLM_MODEL_HDR_VOCAB_SIZE]   = TEST_TINY_VOCAB_SIZE;
    truncated_header[LLM_MODEL_HDR_NUM_LAYERS]   = TEST_TINY_NUM_LAYERS;
    truncated_header[LLM_MODEL_HDR_NUM_HEADS]    = TEST_TINY_NUM_HEADS;
    truncated_header[LLM_MODEL_HDR_CHANNELS]     = TEST_TINY_CHANNELS;
    truncated_header[LLM_MODEL_HDR_PADDED_VOCAB] = TEST_TINY_PADDED_VOCAB;
    corrupt_file = FOPEN_CHECK(CORRUPT_PATH, "wb");
    FWRITE_CHECK(truncated_header, sizeof(int32_t), LLM_HEADER_INTS, corrupt_file);
    fclose(corrupt_file);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, checkpoint_load_weights(&model, CORRUPT_PATH));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_weights_v3_and_legacy_v1_roundtrip_and_inspection);
    RUN_TEST(test_training_checkpoint_roundtrip_with_and_without_adamw_moments);
    RUN_TEST(test_checkpoint_rejects_missing_corrupt_and_truncated_files);
    return UNITY_END();
}
