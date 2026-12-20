#include "unity.h"
#include "config.h"
#include "utils.h"

#include <stdio.h>

/* Unit tests covering include/config.h and src/core/config.c */

static const char *TMP_CONF = "build/test_tmp.conf";

void tearDown(void) {
    remove(TMP_CONF);
}

static void test_pad_vocab_size_aligns_up(void) {
    TEST_ASSERT_EQUAL_INT(50304, llm_pad_vocab_size(50257, LLM_VOCAB_ALIGN_GPT2));
    TEST_ASSERT_EQUAL_INT(256,   llm_pad_vocab_size(256, LLM_VOCAB_ALIGN_SCRATCH));
    TEST_ASSERT_EQUAL_INT(128,   llm_pad_vocab_size(65, LLM_VOCAB_ALIGN_SCRATCH));
    TEST_ASSERT_EQUAL_INT(1,     llm_pad_vocab_size(1, 1));
    TEST_ASSERT_EQUAL_INT(17,    llm_pad_vocab_size(17, 0));
}

static void test_gpt2_config_valid_and_invalid_cases(void) {
    GPT2Config valid = {
        .max_seq_len = 1024, .vocab_size = 50257, .padded_vocab_size = 50304,
        .num_layers = 12, .num_heads = 12, .channels = 768
    };
    TEST_ASSERT_EQUAL_INT(1, gpt2_config_is_valid(&valid));
    TEST_ASSERT_EQUAL_INT(0, gpt2_config_is_valid(NULL));

    GPT2Config bad = valid; bad.max_seq_len = 0;       TEST_ASSERT_EQUAL_INT(0, gpt2_config_is_valid(&bad));
    bad = valid; bad.vocab_size = 0;                   TEST_ASSERT_EQUAL_INT(0, gpt2_config_is_valid(&bad));
    bad = valid; bad.padded_vocab_size = 100;          TEST_ASSERT_EQUAL_INT(0, gpt2_config_is_valid(&bad));
    bad = valid; bad.num_layers = 0;                   TEST_ASSERT_EQUAL_INT(0, gpt2_config_is_valid(&bad));
    bad = valid; bad.num_heads = 0;                    TEST_ASSERT_EQUAL_INT(0, gpt2_config_is_valid(&bad));
    bad = valid; bad.channels = 0;                     TEST_ASSERT_EQUAL_INT(0, gpt2_config_is_valid(&bad));
    bad = valid; bad.channels = 770;                   TEST_ASSERT_EQUAL_INT(0, gpt2_config_is_valid(&bad));
}

static void test_config_init_defaults_uses_constants(void) {
    GPT2Config m;
    TrainConfig t;
    SampleConfig s;
    PathConfig p;
    config_init_defaults(&m, &t, &s, &p);

    TEST_ASSERT_EQUAL_INT(LLM_DEFAULT_MAX_SEQ_LEN,    m.max_seq_len);
    TEST_ASSERT_EQUAL_INT(LLM_DEFAULT_NUM_LAYERS,     m.num_layers);
    TEST_ASSERT_EQUAL_INT(LLM_DEFAULT_BATCH_SIZE,     t.batch_size);
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, LLM_DEFAULT_LEARNING_RATE, t.learning_rate);
    TEST_ASSERT_EQUAL_INT(LLM_DEFAULT_MAX_NEW_TOKENS, s.max_new_tokens);
    TEST_ASSERT_EQUAL_STRING(LLM_DEFAULT_CHECKPOINT_PATH, p.checkpoint_path);
    TEST_ASSERT_EQUAL_STRING(LLM_DEFAULT_STOP_FILE_PATH,  p.stop_file_path);

    /* Safe when individual pointers are NULL */
    config_init_defaults(NULL, NULL, NULL, NULL);
}

static void test_config_load_default_llm_conf_and_custom_file(void) {
    GPT2Config m; TrainConfig t; SampleConfig s; PathConfig p;
    config_init_defaults(&m, &t, &s, &p);

    /* Load shipped configs/default.conf cleanly */
    TEST_ASSERT_EQUAL_INT(0, config_load_file(LLM_DEFAULT_CONFIG_PATH, &m, &t, &s, &p));
    TEST_ASSERT_EQUAL_INT(LLM_DEFAULT_NUM_LAYERS, m.num_layers);
    TEST_ASSERT_EQUAL_INT(LLM_DEFAULT_BATCH_SIZE, t.batch_size);

    /* Load custom config file exercising comments, whitespace & all types */
    FILE *fp = FOPEN_CHECK(TMP_CONF, "w");
    fprintf(fp,
            "# Comment line\n"
            "\n"
            "  layers = 6 # inline comment\n"
            "  heads = 6\n"
            "  channels = 192\n"
            "  vocab_size = 300\n"
            "  lr = 0.0025\n"
            "  seed = 98765\n"
            "  temperature = 0.5\n"
            "  checkpoint = custom/run.ckpt\n");
    fclose(fp);

    TEST_ASSERT_EQUAL_INT(0, config_load_file(TMP_CONF, &m, &t, &s, &p));
    TEST_ASSERT_EQUAL_INT(6, m.num_layers);
    TEST_ASSERT_EQUAL_INT(300, m.vocab_size);
    TEST_ASSERT_EQUAL_INT(llm_pad_vocab_size(300, LLM_VOCAB_ALIGN_SCRATCH), m.padded_vocab_size);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.0025f, t.learning_rate);
    TEST_ASSERT_EQUAL_UINT64(98765ULL, t.seed);
    TEST_ASSERT_EQUAL_UINT64(98765ULL, s.seed);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.5f, s.temperature);
    TEST_ASSERT_EQUAL_STRING("custom/run.ckpt", p.checkpoint_path);

    /* NULL subset pointers are safe */
    TEST_ASSERT_EQUAL_INT(0, config_load_file(TMP_CONF, NULL, NULL, NULL, NULL));
}

static void test_config_load_file_error_cases(void) {
    GPT2Config m; TrainConfig t; SampleConfig s; PathConfig p;
    TEST_ASSERT_EQUAL_INT(-1, config_load_file(NULL, &m, &t, &s, &p));
    TEST_ASSERT_EQUAL_INT(-1, config_load_file("", &m, &t, &s, &p));
    TEST_ASSERT_EQUAL_INT(-1, config_load_file("build/no_such_file.conf", &m, &t, &s, &p));

    /* Missing '=' */
    FILE *fp = FOPEN_CHECK(TMP_CONF, "w");
    fprintf(fp, "not_a_valid_line\n");
    fclose(fp);
    TEST_ASSERT_EQUAL_INT(-1, config_load_file(TMP_CONF, &m, &t, &s, &p));

    /* Unknown key */
    fp = FOPEN_CHECK(TMP_CONF, "w");
    fprintf(fp, "unknown_param = 123\n");
    fclose(fp);
    TEST_ASSERT_EQUAL_INT(-1, config_load_file(TMP_CONF, &m, &t, &s, &p));

    /* Invalid numeric value */
    fp = FOPEN_CHECK(TMP_CONF, "w");
    fprintf(fp, "lr = not_a_float\n");
    fclose(fp);
    TEST_ASSERT_EQUAL_INT(-1, config_load_file(TMP_CONF, &m, &t, &s, &p));

    /* Overlong line (> LLM_MAX_CONFIG_LINE_LEN) rejected cleanly */
    fp = FOPEN_CHECK(TMP_CONF, "w");
    fprintf(fp, "checkpoint = ");
    for (int i = 0; i < LLM_MAX_CONFIG_LINE_LEN + 20; i++) fputc('a', fp);
    fputc('\n', fp);
    fclose(fp);
    TEST_ASSERT_EQUAL_INT(-1, config_load_file(TMP_CONF, &m, &t, &s, &p));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_pad_vocab_size_aligns_up);
    RUN_TEST(test_gpt2_config_valid_and_invalid_cases);
    RUN_TEST(test_config_init_defaults_uses_constants);
    RUN_TEST(test_config_load_default_llm_conf_and_custom_file);
    RUN_TEST(test_config_load_file_error_cases);
    return UNITY_END();
}
