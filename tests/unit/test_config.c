#include "unity.h"
#include "config.h"
#include "test_helpers.h"
#include "utils.h"

enum {
    GPT2_BASE_MAX_SEQ_LEN  = 1024,
    GPT2_BASE_VOCAB_SIZE   = 50257,
    GPT2_BASE_PADDED_VOCAB = 50304,
    GPT2_BASE_NUM_LAYERS   = 12,
    GPT2_BASE_NUM_HEADS    = 12,
    GPT2_BASE_CHANNELS     = 768,
    SCRATCH_UNPADDED_VOCAB = 65,
    SCRATCH_PADDED_VOCAB   = 128,
    RAW_VOCAB_NO_ALIGN     = 17,
    UNALIGNED_CHANNELS     = 770,
    CUSTOM_CONF_LAYERS     = 6,
    CUSTOM_CONF_VOCAB      = 300,
    OVERSIZED_LINE_EXTRA   = 20
};

static const uint64_t CUSTOM_TRAIN_SEED  = 98765ULL;
static const uint64_t CUSTOM_SAMPLE_SEED = 4242ULL;
static const float    CUSTOM_ADAM_EPS    = 1e-6f;
static const float    FLOAT_TOLERANCE    = 1e-8f;

static const char *TEMP_CONF_PATH = "build/test_tmp.conf";

void setUp(void) {
    test_ensure_build_dir();
}

void tearDown(void) {
    remove(TEMP_CONF_PATH);
}

static void test_vocab_padding_and_gpt2_architecture_validation(void) {
    TEST_ASSERT_EQUAL_INT(GPT2_BASE_PADDED_VOCAB,
                          llm_pad_vocab_size(GPT2_BASE_VOCAB_SIZE, LLM_VOCAB_ALIGN_GPT2));
    TEST_ASSERT_EQUAL_INT(SCRATCH_PADDED_VOCAB,
                          llm_pad_vocab_size(SCRATCH_UNPADDED_VOCAB, LLM_VOCAB_ALIGN_SCRATCH));
    TEST_ASSERT_EQUAL_INT(RAW_VOCAB_NO_ALIGN, llm_pad_vocab_size(RAW_VOCAB_NO_ALIGN, 0));

    GPT2Config valid_cfg = {
        .max_seq_len       = GPT2_BASE_MAX_SEQ_LEN,
        .vocab_size        = GPT2_BASE_VOCAB_SIZE,
        .padded_vocab_size = GPT2_BASE_PADDED_VOCAB,
        .num_layers        = GPT2_BASE_NUM_LAYERS,
        .num_heads         = GPT2_BASE_NUM_HEADS,
        .channels          = GPT2_BASE_CHANNELS
    };
    TEST_ASSERT_TRUE(gpt2_config_is_valid(&valid_cfg));
    TEST_ASSERT_FALSE(gpt2_config_is_valid(NULL));

    GPT2Config invalid_cfg = valid_cfg;
    invalid_cfg.max_seq_len = 0;
    TEST_ASSERT_FALSE(gpt2_config_is_valid(&invalid_cfg));

    invalid_cfg = valid_cfg;
    invalid_cfg.vocab_size = 0;
    TEST_ASSERT_FALSE(gpt2_config_is_valid(&invalid_cfg));

    invalid_cfg = valid_cfg;
    invalid_cfg.padded_vocab_size = 1;
    TEST_ASSERT_FALSE(gpt2_config_is_valid(&invalid_cfg));

    invalid_cfg = valid_cfg;
    invalid_cfg.num_layers = 0;
    TEST_ASSERT_FALSE(gpt2_config_is_valid(&invalid_cfg));

    invalid_cfg = valid_cfg;
    invalid_cfg.num_heads = 0;
    TEST_ASSERT_FALSE(gpt2_config_is_valid(&invalid_cfg));

    invalid_cfg = valid_cfg;
    invalid_cfg.channels = UNALIGNED_CHANNELS;
    TEST_ASSERT_FALSE(gpt2_config_is_valid(&invalid_cfg));
}

static void test_config_has_key_recognizes_known_keys_and_rejects_unknown(void) {
    const char *const valid_keys[] = {
        "max_seq_len", "vocab_size", "layers", "heads", "channels",
        "batch_size", "seq_len", "grad_accum", "steps", "lr", "min_lr",
        "warmup", "beta1", "beta2", "eps", "weight_decay", "grad_clip",
        "shuffle", "seed", "sample_seed", "temperature", "top_k", "top_p",
        "model", "resume", "train_data", "val_data", "tokenizer", "merges",
        "checkpoint", "export", "stop_file", "log_file"
    };
    for (size_t idx = 0; idx < TEST_ARRAY_LEN(valid_keys); idx++) {
        TEST_ASSERT_TRUE(config_has_key(valid_keys[idx]));
    }

    TEST_ASSERT_FALSE(config_has_key(NULL));
    TEST_ASSERT_FALSE(config_has_key(""));
    TEST_ASSERT_FALSE(config_has_key("nonexistent_parameter"));
}

static void test_config_defaults_and_file_loading_with_boolean_shuffle(void) {
    GPT2Config   model_cfg  = {0};
    TrainConfig  train_cfg  = {0};
    SampleConfig sample_cfg = {0};
    PathConfig   path_cfg   = {0};

    config_init_defaults(&model_cfg, &train_cfg, &sample_cfg, &path_cfg);
    config_init_defaults(NULL, NULL, NULL, NULL);
    TEST_ASSERT_FALSE(train_cfg.shuffle);
    TEST_ASSERT_FALSE(sample_cfg.has_explicit_seed);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          config_load_file(LLM_DEFAULT_CONFIG_PATH, &model_cfg,
                                           &train_cfg, &sample_cfg, &path_cfg));
    TEST_ASSERT_EQUAL_INT(LLM_DEFAULT_NUM_LAYERS, model_cfg.num_layers);

    FILE *conf_file = FOPEN_CHECK(TEMP_CONF_PATH, "w");
    fputs("# Comment header\n\n"
          "  layers = 6 # inline comment\n"
          "vocab_size = 300\n"
          "eps = 1e-6\n"
          "shuffle = true\n"
          "seed = 98765\n"
          "checkpoint = custom/run.ckpt\n",
          conf_file);
    fclose(conf_file);

    config_init_defaults(&model_cfg, &train_cfg, &sample_cfg, &path_cfg);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          config_load_file(TEMP_CONF_PATH, &model_cfg,
                                           &train_cfg, &sample_cfg, &path_cfg));
    TEST_ASSERT_EQUAL_INT(CUSTOM_CONF_LAYERS, model_cfg.num_layers);
    TEST_ASSERT_EQUAL_INT(llm_pad_vocab_size(CUSTOM_CONF_VOCAB, LLM_VOCAB_ALIGN_SCRATCH),
                          model_cfg.padded_vocab_size);
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_TOLERANCE, CUSTOM_ADAM_EPS, train_cfg.epsilon);
    TEST_ASSERT_TRUE(train_cfg.shuffle);
    TEST_ASSERT_EQUAL_UINT64(CUSTOM_TRAIN_SEED, train_cfg.seed);
    TEST_ASSERT_EQUAL_UINT64(CUSTOM_TRAIN_SEED, sample_cfg.seed);
    TEST_ASSERT_EQUAL_STRING("custom/run.ckpt", path_cfg.checkpoint_path);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          config_load_file(TEMP_CONF_PATH, NULL, NULL, NULL, NULL));
}

static void test_explicit_sample_seed_survives_subsequent_train_seed(void) {
    GPT2Config   model_cfg  = {0};
    TrainConfig  train_cfg  = {0};
    SampleConfig sample_cfg = {0};
    PathConfig   path_cfg   = {0};
    config_init_defaults(&model_cfg, &train_cfg, &sample_cfg, &path_cfg);

    FILE *conf_file = FOPEN_CHECK(TEMP_CONF_PATH, "w");
    fputs("sample_seed = 4242\n"
          "seed = 98765\n"
          "shuffle = false\n",
          conf_file);
    fclose(conf_file);

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          config_load_file(TEMP_CONF_PATH, &model_cfg,
                                           &train_cfg, &sample_cfg, &path_cfg));
    TEST_ASSERT_EQUAL_UINT64(CUSTOM_TRAIN_SEED, train_cfg.seed);
    TEST_ASSERT_EQUAL_UINT64(CUSTOM_SAMPLE_SEED, sample_cfg.seed);
    TEST_ASSERT_TRUE(sample_cfg.has_explicit_seed);
    TEST_ASSERT_FALSE(train_cfg.shuffle);
}

static void test_config_rejects_malformed_lines_unknown_keys_and_long_lines(void) {
    GPT2Config   model_cfg  = {0};
    TrainConfig  train_cfg  = {0};
    SampleConfig sample_cfg = {0};
    PathConfig   path_cfg   = {0};

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR,
                          config_load_file(NULL, &model_cfg, &train_cfg, &sample_cfg, &path_cfg));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR,
                          config_load_file("build/no_such_file.conf", &model_cfg,
                                           &train_cfg, &sample_cfg, &path_cfg));
    TEST_ASSERT_EQUAL_INT(LLM_CONFIG_UNKNOWN_KEY,
                          config_set_kv(NULL, NULL, &model_cfg,
                                        &train_cfg, &sample_cfg, &path_cfg));
    TEST_ASSERT_EQUAL_INT(LLM_CONFIG_UNKNOWN_KEY,
                          config_set_kv("unknown_param", "1", &model_cfg,
                                        &train_cfg, &sample_cfg, &path_cfg));
    TEST_ASSERT_EQUAL_INT(LLM_CONFIG_INVALID_VALUE,
                          config_set_kv("shuffle", "maybe", &model_cfg,
                                        &train_cfg, &sample_cfg, &path_cfg));

    const char *const malformed_lines[] = {
        "missing_equals_sign\n",
        "unknown_param = 123\n",
        "lr = not_a_float\n"
    };
    for (size_t idx = 0; idx < TEST_ARRAY_LEN(malformed_lines); idx++) {
        FILE *conf_file = FOPEN_CHECK(TEMP_CONF_PATH, "w");
        fputs(malformed_lines[idx], conf_file);
        fclose(conf_file);
        TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR,
                              config_load_file(TEMP_CONF_PATH, &model_cfg,
                                               &train_cfg, &sample_cfg, &path_cfg));
    }

    FILE *long_file = FOPEN_CHECK(TEMP_CONF_PATH, "w");
    fputs("checkpoint = ", long_file);
    for (int pos = 0; pos < LLM_MAX_CONFIG_LINE_LEN + OVERSIZED_LINE_EXTRA; pos++) {
        fputc('a', long_file);
    }
    fputc('\n', long_file);
    fclose(long_file);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR,
                          config_load_file(TEMP_CONF_PATH, &model_cfg,
                                           &train_cfg, &sample_cfg, &path_cfg));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_vocab_padding_and_gpt2_architecture_validation);
    RUN_TEST(test_config_has_key_recognizes_known_keys_and_rejects_unknown);
    RUN_TEST(test_config_defaults_and_file_loading_with_boolean_shuffle);
    RUN_TEST(test_explicit_sample_seed_survives_subsequent_train_seed);
    RUN_TEST(test_config_rejects_malformed_lines_unknown_keys_and_long_lines);
    return UNITY_END();
}
