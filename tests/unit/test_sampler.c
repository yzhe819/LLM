#include "unity.h"
#include "model.h"
#include "sampler.h"
#include "signal_handler.h"
#include "utils.h"

#include <stdio.h>
#include <string.h>

/* Unit tests covering every function in src/infer/sampler.c */

static const char *TOK_PATH = "build/test_sampler_tok.bin";

void tearDown(void) {
    remove(TOK_PATH);
    signal_handler_reset();
}

static void test_sampler_greedy_topk_topp_and_determinism(void) {
    const float logits[5] = {-2.0f, 5.0f, 4.5f, -3.0f, -4.0f};
    SampleConfig cfg = {
        .max_new_tokens = 10, .temperature = 0.0f, .top_k = 0, .top_p = 1.0f, .seed = 123ULL
    };

    /* Greedy (temperature == 0) always picks argmax index 1 */
    uint64_t rng = 123ULL;
    TEST_ASSERT_EQUAL_INT(1, sampler_sample_token(logits, 5, &cfg, &rng));

    /* top_k == 1 always picks argmax index 1 even at high temperature */
    cfg.temperature = 2.0f;
    cfg.top_k = 1;
    for (int i = 0; i < 20; i++) {
        TEST_ASSERT_EQUAL_INT(1, sampler_sample_token(logits, 5, &cfg, &rng));
    }

    /* top_k == 2 only ever samples from {1, 2} */
    cfg.top_k = 2;
    cfg.temperature = 1.0f;
    for (int i = 0; i < 50; i++) {
        int id = sampler_sample_token(logits, 5, &cfg, &rng);
        TEST_ASSERT_TRUE(id == 1 || id == 2);
    }

    /* top_p == 0.5 nucleus restricts to highest-probability token(s) */
    cfg.top_k = 0;
    cfg.top_p = 0.5f;
    cfg.temperature = 0.5f;
    for (int i = 0; i < 30; i++) {
        int id = sampler_sample_token(logits, 5, &cfg, &rng);
        TEST_ASSERT_TRUE(id == 1 || id == 2);
    }

    /* Full unconstrained sampling with same seed is deterministic */
    cfg.top_k = 0;
    cfg.top_p = 1.0f;
    cfg.temperature = 1.0f;
    uint64_t r1 = 999ULL, r2 = 999ULL;
    for (int i = 0; i < 20; i++) {
        TEST_ASSERT_EQUAL_INT(sampler_sample_token(logits, 5, &cfg, &r1),
                              sampler_sample_token(logits, 5, &cfg, &r2));
    }
}

static void test_sampler_generate_prompt_sliding_window_and_no_tokenizer(void) {
    GPT2Config mcfg = {
        .max_seq_len = 4, .vocab_size = 6, .padded_vocab_size = 8,
        .num_layers = 1, .num_heads = 2, .channels = 8
    };
    GPT2 model;
    uint64_t rng = 55ULL;
    gpt2_init_random(&model, mcfg, &rng);

    /* Write small tokenizer (vocab 6, eot = 5) */
    FILE *fp = FOPEN_CHECK(TOK_PATH, "wb");
    uint32_t hdr[256];
    memset(hdr, 0, sizeof(hdr));
    hdr[0] = LLMC_TOKENIZER_MAGIC;
    hdr[1] = 2;
    hdr[2] = 6;
    hdr[3] = 5;
    FWRITE_CHECK(hdr, sizeof(uint32_t), 256, fp);
    const char *pieces[6] = {"a", "b", "c", "d", "e", "<|eot|>"};
    for (int i = 0; i < 6; i++) {
        uint8_t len = (uint8_t)strlen(pieces[i]);
        FWRITE_CHECK(&len, 1, 1, fp);
        FWRITE_CHECK(pieces[i], 1, len, fp);
    }
    fclose(fp);

    Tokenizer tok;
    TEST_ASSERT_EQUAL_INT(0, tokenizer_init(&tok, TOK_PATH));

    SampleConfig scfg = {
        .max_new_tokens = 6, /* Exceeds max_seq_len=4 -> exercises sliding window! */
        .temperature = 0.8f, .top_k = 3, .top_p = 0.9f, .seed = 77ULL
    };

    /* 1. Prompt longer than max_seq_len exercises prompt truncation + sliding window */
    int long_prompt[6] = {0, 1, 2, 3, 4, 0};
    sampler_generate(&model, &tok, long_prompt, 6, &scfg);

    /* 2. Empty prompt (starts from EOT) without tokenizer (prints raw IDs) */
    scfg.max_new_tokens = 3;
    sampler_generate(&model, NULL, NULL, 0, &scfg);

    /* 3. Graceful stop flag interrupts generation immediately */
    const char *stop_f = "build/test_sampler_STOP";
    FILE *sf = FOPEN_CHECK(stop_f, "wb");
    fclose(sf);
    signal_handler_install(stop_f);
    sampler_generate(&model, &tok, long_prompt, 2, &scfg);
    signal_cleanup_stop_file();

    tokenizer_free(&tok);
    gpt2_free(&model);
}

static void test_sampler_fast_topk_with_topp_matches_full_sort(void) {
    /* V=80 (> LLM_SAMPLER_FAST_TOPK_LIMIT=64) so top_k=4 exercises fast path
     * with top_p=0.75, while top_k=70 exercises the full-vocab qsort path. */
    float logits[80];
    for (int i = 0; i < 80; i++) logits[i] = -5.0f;
    logits[10] = 4.0f;
    logits[20] = 3.5f;
    logits[30] = 3.0f;
    logits[40] = 2.0f;
    logits[50] = -1.0f;

    SampleConfig fast_cfg = {
        .max_new_tokens = 1, .temperature = 1.0f, .top_k = 4, .top_p = 0.75f, .seed = 777ULL
    };
    SampleConfig full_cfg = {
        .max_new_tokens = 1, .temperature = 1.0f, .top_k = 70, .top_p = 0.75f, .seed = 777ULL
    };

    /* Because top-4 already holds >99% mass, both paths must pick identical tokens */
    uint64_t r_fast = 777ULL, r_full = 777ULL;
    for (int i = 0; i < 40; i++) {
        int a = sampler_sample_token(logits, 80, &fast_cfg, &r_fast);
        int b = sampler_sample_token(logits, 80, &full_cfg, &r_full);
        TEST_ASSERT_EQUAL_INT(b, a);
        TEST_ASSERT_TRUE(a == 10 || a == 20 || a == 30);
    }
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_sampler_greedy_topk_topp_and_determinism);
    RUN_TEST(test_sampler_fast_topk_with_topp_matches_full_sort);
    RUN_TEST(test_sampler_generate_prompt_sliding_window_and_no_tokenizer);
    return UNITY_END();
}
