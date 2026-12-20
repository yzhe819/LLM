#include "unity.h"
#include "config.h"
#include "utils.h"

static const char *TMP_CONF = "build/test_tmp.conf";

void tearDown(void) {
    remove(TMP_CONF);
}

static void test_pad_and_validate_gpt2_config(void) {
    TEST_ASSERT_EQUAL_INT(50304, llm_pad_vocab_size(50257, LLM_VOCAB_ALIGN_GPT2));
    TEST_ASSERT_EQUAL_INT(128,   llm_pad_vocab_size(65, LLM_VOCAB_ALIGN_SCRATCH));
    TEST_ASSERT_EQUAL_INT(17,    llm_pad_vocab_size(17, 0));

    GPT2Config valid = {1024, 50257, 50304, 12, 12, 768};
    TEST_ASSERT_EQUAL_INT(1, gpt2_config_is_valid(&valid));
    TEST_ASSERT_EQUAL_INT(0, gpt2_config_is_valid(NULL));

    GPT2Config bad = valid;
    bad.max_seq_len = 0;
    TEST_ASSERT_EQUAL_INT(0, gpt2_config_is_valid(&bad));

    bad = valid;
    bad.vocab_size = 0;
    TEST_ASSERT_EQUAL_INT(0, gpt2_config_is_valid(&bad));

    bad = valid;
    bad.padded_vocab_size = 1;
    TEST_ASSERT_EQUAL_INT(0, gpt2_config_is_valid(&bad));

    bad = valid;
    bad.num_layers = 0;
    TEST_ASSERT_EQUAL_INT(0, gpt2_config_is_valid(&bad));

    bad = valid;
    bad.num_heads = 0;
    TEST_ASSERT_EQUAL_INT(0, gpt2_config_is_valid(&bad));

    bad = valid;
    bad.channels = 770;
    TEST_ASSERT_EQUAL_INT(0, gpt2_config_is_valid(&bad));
}

static void test_config_defaults_and_file_loading(void) {
    GPT2Config   m;
    TrainConfig  t;
    SampleConfig s;
    PathConfig   p;

    config_init_defaults(&m, &t, &s, &p);
    config_init_defaults(NULL, NULL, NULL, NULL);
    TEST_ASSERT_EQUAL_INT(0, config_load_file(LLM_DEFAULT_CONFIG_PATH, &m, &t, &s, &p));
    TEST_ASSERT_EQUAL_INT(LLM_DEFAULT_NUM_LAYERS, m.num_layers);

    FILE *fp = FOPEN_CHECK(TMP_CONF, "w");
    fprintf(fp,
            "# Comment\n\n"
            "  layers = 6 # inline\n"
            "vocab_size = 300\n"
            "lr = 0.0025\n"
            "seed = 98765\n"
            "temperature = 0.5\n"
            "checkpoint = custom/run.ckpt\n");
    fclose(fp);

    TEST_ASSERT_EQUAL_INT(0, config_load_file(TMP_CONF, &m, &t, &s, &p));
    TEST_ASSERT_EQUAL_INT(6, m.num_layers);
    TEST_ASSERT_EQUAL_INT(llm_pad_vocab_size(300, LLM_VOCAB_ALIGN_SCRATCH), m.padded_vocab_size);
    TEST_ASSERT_EQUAL_UINT64(98765ULL, t.seed);
    TEST_ASSERT_EQUAL_UINT64(98765ULL, s.seed);
    TEST_ASSERT_EQUAL_STRING("custom/run.ckpt", p.checkpoint_path);
    TEST_ASSERT_EQUAL_INT(0, config_load_file(TMP_CONF, NULL, NULL, NULL, NULL));
}

static void test_config_error_cases(void) {
    GPT2Config   m;
    TrainConfig  t;
    SampleConfig s;
    PathConfig   p;

    TEST_ASSERT_EQUAL_INT(-1, config_load_file(NULL, &m, &t, &s, &p));
    TEST_ASSERT_EQUAL_INT(-1, config_load_file("build/no_such_file.conf", &m, &t, &s, &p));
    TEST_ASSERT_EQUAL_INT(1,  config_set_kv(NULL, NULL, &m, &t, &s, &p));

    const char *bad_lines[3] = {
        "missing_eq\n",
        "unknown_param = 123\n",
        "lr = not_a_float\n"
    };
    for (int i = 0; i < 3; i++) {
        FILE *fp = FOPEN_CHECK(TMP_CONF, "w");
        fprintf(fp, "%s", bad_lines[i]);
        fclose(fp);
        TEST_ASSERT_EQUAL_INT(-1, config_load_file(TMP_CONF, &m, &t, &s, &p));
    }

    FILE *fp = FOPEN_CHECK(TMP_CONF, "w");
    fprintf(fp, "checkpoint = ");
    for (int i = 0; i < LLM_MAX_CONFIG_LINE_LEN + 20; i++) {
        fputc('a', fp);
    }
    fputc('\n', fp);
    fclose(fp);
    TEST_ASSERT_EQUAL_INT(-1, config_load_file(TMP_CONF, &m, &t, &s, &p));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_pad_and_validate_gpt2_config);
    RUN_TEST(test_config_defaults_and_file_loading);
    RUN_TEST(test_config_error_cases);
    return UNITY_END();
}
