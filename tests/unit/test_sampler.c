#include "unity.h"
#include "test_helpers.h"
#include "sampler.h"
#include "signal_handler.h"

static const char *TOK_PATH  = "build/test_sampler_tok.bin";
static const char *STOP_FILE = "build/test_sampler_STOP";

void tearDown(void) {
    remove(TOK_PATH);
    remove(STOP_FILE);
    signal_handler_reset();
}

static void test_sampler_greedy_topk_topp_fast_and_guards(void) {
    const float logits[5] = {-2.0f, 5.0f, 4.5f, -3.0f, -4.0f};
    SampleConfig cfg = {
        .max_new_tokens = 10,
        .temperature    = 0.0f,
        .top_k          = 0,
        .top_p          = 1.0f,
        .seed           = 123ULL
    };
    uint64_t rng = 123ULL;

    TEST_ASSERT_EQUAL_INT(-1, sampler_sample_token(NULL, 5, &cfg, &rng));
    TEST_ASSERT_EQUAL_INT(-1, sampler_sample_token(logits, 0, &cfg, &rng));
    TEST_ASSERT_EQUAL_INT(1,  sampler_sample_token(logits, 5, &cfg, &rng));

    cfg.temperature = 2.0f;
    cfg.top_k       = 1;
    for (int i = 0; i < 15; i++) {
        TEST_ASSERT_EQUAL_INT(1, sampler_sample_token(logits, 5, &cfg, &rng));
    }

    cfg.top_k       = 2;
    cfg.temperature = 1.0f;
    for (int i = 0; i < 30; i++) {
        int id = sampler_sample_token(logits, 5, &cfg, &rng);
        TEST_ASSERT_TRUE(id == 1 || id == 2);
    }

    cfg.top_k       = 0;
    cfg.top_p       = 0.5f;
    cfg.temperature = 0.5f;
    for (int i = 0; i < 20; i++) {
        int id = sampler_sample_token(logits, 5, &cfg, &rng);
        TEST_ASSERT_TRUE(id == 1 || id == 2);
    }

    /* Fast Top-K + Top-P path (V=80 > 64) must match full-sort path identically. */
    float big[80];
    for (int i = 0; i < 80; i++) {
        big[i] = -5.0f;
    }
    big[10] = 4.0f;
    big[20] = 3.5f;
    big[30] = 3.0f;
    big[40] = 2.0f;

    SampleConfig fast_cfg = {1, 4,  1.0f, 0.75f, 777ULL};
    SampleConfig full_cfg = {1, 70, 1.0f, 0.75f, 777ULL};
    uint64_t r1 = 777ULL;
    uint64_t r2 = 777ULL;

    for (int i = 0; i < 30; i++) {
        int a = sampler_sample_token(big, 80, &fast_cfg, &r1);
        int b = sampler_sample_token(big, 80, &full_cfg, &r2);
        TEST_ASSERT_EQUAL_INT(b, a);
        TEST_ASSERT_TRUE(a == 10 || a == 20 || a == 30);
    }
}

static void test_sampler_generate_sliding_window_and_stop(void) {
    GPT2Config model_cfg = {4, 6, 8, 1, 2, 8};
    GPT2       model;
    uint64_t   rng = 55ULL;
    gpt2_init_random(&model, model_cfg, &rng);

    const char *pieces[6] = {"a", "b", "c", "d", "e", "<|eot|>"};
    test_write_tokenizer(TOK_PATH, LLMC_TOKENIZER_MAGIC, LLMC_TOKENIZER_VERSION_V2, pieces, 6, 5);

    Tokenizer tok;
    TEST_ASSERT_EQUAL_INT(0, tokenizer_init(&tok, TOK_PATH));

    SampleConfig sample_cfg = {
        .max_new_tokens = 6,
        .top_k          = 3,
        .temperature    = 0.8f,
        .top_p          = 0.9f,
        .seed           = 77ULL
    };
    int long_prompt[6] = {0, 1, 2, 3, 4, 0};
    sampler_generate(&model, &tok, long_prompt, 6, &sample_cfg);

    sample_cfg.max_new_tokens = 3;
    sampler_generate(&model, NULL, NULL, 0, &sample_cfg);

    FILE *sf = FOPEN_CHECK(STOP_FILE, "wb");
    fclose(sf);
    signal_handler_install(STOP_FILE);
    sampler_generate(&model, &tok, long_prompt, 2, &sample_cfg);
    signal_cleanup_stop_file();

    sampler_generate(NULL, NULL, NULL, 0, &sample_cfg);

    tokenizer_free(&tok);
    gpt2_free(&model);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_sampler_greedy_topk_topp_fast_and_guards);
    RUN_TEST(test_sampler_generate_sliding_window_and_stop);
    return UNITY_END();
}
