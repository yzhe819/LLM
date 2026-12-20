#include "unity.h"
#include "sampler.h"
#include "signal_handler.h"
#include "test_helpers.h"

#include <math.h>

enum {
    SMALL_VOCAB_SIZE     = 5,
    BEST_SMALL_TOKEN_ID  = 1,
    NEXT_SMALL_TOKEN_ID  = 2,
    LARGE_VOCAB_EXTRA    = 16,
    LARGE_VOCAB_SIZE     = LLM_SAMPLER_FAST_TOPK_LIMIT + LARGE_VOCAB_EXTRA,
    FAST_CANDIDATE_A     = 10,
    FAST_CANDIDATE_B     = 20,
    FAST_CANDIDATE_C     = 30,
    FAST_CANDIDATE_D     = 40,
    FAST_TOP_K           = 4,
    FULL_SORT_TOP_K      = LLM_SAMPLER_FAST_TOPK_LIMIT + 6,
    SAMPLE_TRIAL_COUNT   = 25,

    GEN_MAX_SEQ_LEN      = 4,
    GEN_VOCAB_SIZE       = 6,
    GEN_PADDED_VOCAB     = 8,
    GEN_EOT_TOKEN_ID     = 5,
    GEN_NUM_HEADS        = 2,
    GEN_CHANNELS         = 8,
    GEN_MAX_NEW_TOKENS   = 6,
    GEN_SHORT_NEW_TOKENS = 3,
    GEN_PROMPT_LEN       = 6,
    GEN_SHORT_PROMPT_LEN = 2,
    OUT_OF_RANGE_PROMPT  = 999,
    MAX_CAPTURED_TOKENS  = 32,
    CAPTURED_TEXT_SIZE   = 128
};

static const uint64_t SAMPLER_BASE_SEED   = 123ULL;
static const uint64_t PARITY_TEST_SEED    = 777ULL;
static const uint64_t MODEL_INIT_SEED     = 55ULL;
static const uint64_t GENERATE_TEST_SEED  = 77ULL;
static const float    TINY_POS_TEMP       = 1e-37f;
static const float    SUBNORMAL_SAFE_TEMP = 1e-30f;
static const float    NUCLEUS_CUTOFF      = 0.75f;
static const float    TIGHT_TOP_P         = 0.5f;
static const float    BACKGROUND_LOGIT    = -5.0f;

static const char *SAMPLER_TOK_PATH  = "build/test_sampler_tok.bin";
static const char *SAMPLER_STOP_PATH = "build/test_sampler_STOP";

typedef struct {
    int    token_ids[MAX_CAPTURED_TOKENS];
    int    num_emitted;
    int    null_piece_count;
    char   rendered_text[CAPTURED_TEXT_SIZE];
    size_t text_len;
} CapturedTokenStream;

static void capture_token_callback(const char *piece, int token_id, void *user_data) {
    CapturedTokenStream *stream = (CapturedTokenStream *)user_data;
    if (stream->num_emitted < MAX_CAPTURED_TOKENS) {
        stream->token_ids[stream->num_emitted] = token_id;
    }
    stream->num_emitted++;
    if (piece == NULL) {
        stream->null_piece_count++;
        return;
    }
    int written = snprintf(stream->rendered_text + stream->text_len,
                           sizeof(stream->rendered_text) - stream->text_len, "%s", piece);
    if (written > 0) {
        stream->text_len += (size_t)written;
    }
}

void setUp(void) {
    test_ensure_build_dir();
}

void tearDown(void) {
    remove(SAMPLER_TOK_PATH);
    remove(SAMPLER_STOP_PATH);
    signal_handler_reset();
}

static void test_sampler_greedy_topk_and_topp_filtering(void) {
    const float logits[SMALL_VOCAB_SIZE] = {-2.0f, 5.0f, 4.5f, -3.0f, -4.0f};
    SampleConfig config = {
        .max_new_tokens = 1,
        .top_k          = 0,
        .temperature    = 0.0f,
        .top_p          = 1.0f,
        .seed           = SAMPLER_BASE_SEED
    };
    uint64_t rng = SAMPLER_BASE_SEED;

    TEST_ASSERT_EQUAL_INT(LLM_TOKEN_ID_NONE,
                          sampler_sample_token(NULL, SMALL_VOCAB_SIZE, &config, &rng));
    TEST_ASSERT_EQUAL_INT(LLM_TOKEN_ID_NONE, sampler_sample_token(logits, 0, &config, &rng));
    TEST_ASSERT_EQUAL_INT(BEST_SMALL_TOKEN_ID,
                          sampler_sample_token(logits, SMALL_VOCAB_SIZE, &config, &rng));

    config.temperature = 2.0f;
    config.top_k       = 1;
    for (int trial = 0; trial < SAMPLE_TRIAL_COUNT; trial++) {
        TEST_ASSERT_EQUAL_INT(BEST_SMALL_TOKEN_ID,
                              sampler_sample_token(logits, SMALL_VOCAB_SIZE, &config, &rng));
    }

    config.top_k       = 2;
    config.temperature = 1.0f;
    for (int trial = 0; trial < SAMPLE_TRIAL_COUNT; trial++) {
        int chosen = sampler_sample_token(logits, SMALL_VOCAB_SIZE, &config, &rng);
        TEST_ASSERT_TRUE(chosen == BEST_SMALL_TOKEN_ID || chosen == NEXT_SMALL_TOKEN_ID);
    }

    config.top_k       = 0;
    config.top_p       = TIGHT_TOP_P;
    config.temperature = TIGHT_TOP_P;
    for (int trial = 0; trial < SAMPLE_TRIAL_COUNT; trial++) {
        int chosen = sampler_sample_token(logits, SMALL_VOCAB_SIZE, &config, &rng);
        TEST_ASSERT_TRUE(chosen == BEST_SMALL_TOKEN_ID || chosen == NEXT_SMALL_TOKEN_ID);
    }
}

static void test_sampler_fast_topk_matches_full_vocab_sort_exact(void) {
    float large_logits[LARGE_VOCAB_SIZE] = {0};
    for (int idx = 0; idx < LARGE_VOCAB_SIZE; idx++) {
        large_logits[idx] = BACKGROUND_LOGIT;
    }
    large_logits[FAST_CANDIDATE_A] = 4.0f;
    large_logits[FAST_CANDIDATE_B] = 3.5f;
    large_logits[FAST_CANDIDATE_C] = 3.0f;
    large_logits[FAST_CANDIDATE_D] = 2.0f;

    SampleConfig fast_cfg = {
        .max_new_tokens = 1,
        .top_k          = FAST_TOP_K,
        .temperature    = 1.0f,
        .top_p          = NUCLEUS_CUTOFF,
        .seed           = PARITY_TEST_SEED
    };
    SampleConfig full_cfg = fast_cfg;
    full_cfg.top_k = FULL_SORT_TOP_K;

    uint64_t fast_rng = PARITY_TEST_SEED;
    uint64_t full_rng = PARITY_TEST_SEED;
    for (int trial = 0; trial < SAMPLE_TRIAL_COUNT; trial++) {
        int fast_tok = sampler_sample_token(large_logits, LARGE_VOCAB_SIZE, &fast_cfg, &fast_rng);
        int full_tok = sampler_sample_token(large_logits, LARGE_VOCAB_SIZE, &full_cfg, &full_rng);
        TEST_ASSERT_EQUAL_INT(full_tok, fast_tok);
        TEST_ASSERT_TRUE(fast_tok == FAST_CANDIDATE_A ||
                         fast_tok == FAST_CANDIDATE_B ||
                         fast_tok == FAST_CANDIDATE_C);
    }
}

static void test_sampler_tiny_positive_temperature_returns_argmax_without_nan_overflow(void) {
    const float small_logits[SMALL_VOCAB_SIZE] = {-10.0f, 50.0f, 49.5f, 0.0f, -80.0f};
    uint64_t rng = SAMPLER_BASE_SEED;

    SampleConfig full_tiny_cfg = {
        .max_new_tokens = 1,
        .top_k          = 0,
        .temperature    = TINY_POS_TEMP,
        .top_p          = 1.0f,
        .seed           = SAMPLER_BASE_SEED
    };
    for (int trial = 0; trial < SAMPLE_TRIAL_COUNT; trial++) {
        TEST_ASSERT_EQUAL_INT(BEST_SMALL_TOKEN_ID,
                              sampler_sample_token(small_logits, SMALL_VOCAB_SIZE,
                                                   &full_tiny_cfg, &rng));
    }

    float large_logits[LARGE_VOCAB_SIZE] = {0};
    for (int idx = 0; idx < LARGE_VOCAB_SIZE; idx++) {
        large_logits[idx] = -40.0f;
    }
    large_logits[FAST_CANDIDATE_B] = 60.0f;
    large_logits[FAST_CANDIDATE_C] = 59.0f;

    SampleConfig fast_tiny_cfg = {
        .max_new_tokens = 1,
        .top_k          = FAST_TOP_K,
        .temperature    = SUBNORMAL_SAFE_TEMP,
        .top_p          = NUCLEUS_CUTOFF,
        .seed           = SAMPLER_BASE_SEED
    };
    for (int trial = 0; trial < SAMPLE_TRIAL_COUNT; trial++) {
        TEST_ASSERT_EQUAL_INT(FAST_CANDIDATE_B,
                              sampler_sample_token(large_logits, LARGE_VOCAB_SIZE,
                                                   &fast_tiny_cfg, &rng));
    }
}

static void test_sampler_ignores_nan_logits_in_fast_topk_and_full_vocab_paths(void) {
    float poisoned_logits[LARGE_VOCAB_SIZE] = {0};
    for (int idx = 0; idx < LARGE_VOCAB_SIZE; idx++) {
        poisoned_logits[idx] = BACKGROUND_LOGIT;
    }
    poisoned_logits[0]                = NAN;
    poisoned_logits[1]                = NAN;
    poisoned_logits[FAST_CANDIDATE_A] = 6.0f;
    poisoned_logits[FAST_CANDIDATE_B] = 5.0f;

    uint64_t rng = PARITY_TEST_SEED;
    SampleConfig fast_topk_cfg = {
        .max_new_tokens = 1,
        .top_k          = 2,
        .temperature    = 1.0f,
        .top_p          = NUCLEUS_CUTOFF,
        .seed           = PARITY_TEST_SEED
    };
    for (int trial = 0; trial < SAMPLE_TRIAL_COUNT; trial++) {
        int chosen = sampler_sample_token(poisoned_logits, LARGE_VOCAB_SIZE, &fast_topk_cfg, &rng);
        TEST_ASSERT_TRUE(chosen == FAST_CANDIDATE_A || chosen == FAST_CANDIDATE_B);
    }

    SampleConfig full_vocab_cfg = fast_topk_cfg;
    full_vocab_cfg.top_k = 0;
    for (int trial = 0; trial < SAMPLE_TRIAL_COUNT; trial++) {
        int chosen = sampler_sample_token(poisoned_logits, LARGE_VOCAB_SIZE,
                                          &full_vocab_cfg, &rng);
        TEST_ASSERT_TRUE(chosen != 0 && chosen != 1);
    }

    float all_nan_logits[SMALL_VOCAB_SIZE] = {NAN, NAN, NAN, NAN, NAN};
    int fallback_id = sampler_sample_token(all_nan_logits, SMALL_VOCAB_SIZE, &fast_topk_cfg, &rng);
    TEST_ASSERT_EQUAL_INT(0, fallback_id);
}

static void test_sampler_generate_with_callback_and_sliding_window_stop(void) {
    GPT2Config model_cfg = {
        .max_seq_len       = GEN_MAX_SEQ_LEN,
        .vocab_size        = GEN_VOCAB_SIZE,
        .padded_vocab_size = GEN_PADDED_VOCAB,
        .num_layers        = 1,
        .num_heads         = GEN_NUM_HEADS,
        .channels          = GEN_CHANNELS
    };
    GPT2     model = {0};
    uint64_t rng   = MODEL_INIT_SEED;
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_init_random(&model, model_cfg, &rng));

    const char *const pieces[GEN_VOCAB_SIZE] = {"a", "b", "c", "d", "e", "<|eot|>"};
    test_write_dummy_tokenizer(SAMPLER_TOK_PATH, pieces, GEN_VOCAB_SIZE, GEN_EOT_TOKEN_ID);
    Tokenizer tokenizer = {0};
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, tokenizer_init(&tokenizer, SAMPLER_TOK_PATH));

    SampleConfig sample_cfg = {
        .max_new_tokens = GEN_MAX_NEW_TOKENS,
        .top_k          = GEN_SHORT_NEW_TOKENS,
        .temperature    = LLM_DEFAULT_TEMPERATURE,
        .top_p          = LLM_DEFAULT_TOP_P,
        .seed           = GENERATE_TEST_SEED
    };

    const int short_prompt[GEN_SHORT_PROMPT_LEN] = {0, 1};
    CapturedTokenStream stream = {0};
    sampler_generate_with_callback(&model, &tokenizer, short_prompt, GEN_SHORT_PROMPT_LEN,
                                   &sample_cfg, capture_token_callback, &stream);
    TEST_ASSERT_GREATER_OR_EQUAL(GEN_SHORT_PROMPT_LEN, stream.num_emitted);
    TEST_ASSERT_EQUAL_INT(0, stream.token_ids[0]);
    TEST_ASSERT_EQUAL_INT(1, stream.token_ids[1]);
    TEST_ASSERT_TRUE(strncmp(stream.rendered_text, "ab", GEN_SHORT_PROMPT_LEN) == 0);

    /* Out-of-range prompt token must fail validation before emitting any partial piece. */
    const int invalid_prompt[1] = {OUT_OF_RANGE_PROMPT};
    CapturedTokenStream rejected_stream = {0};
    sampler_generate_with_callback(&model, &tokenizer, invalid_prompt, 1,
                                   &sample_cfg, capture_token_callback, &rejected_stream);
    TEST_ASSERT_EQUAL_INT(0, rejected_stream.num_emitted);

    /* Null tokenizer passes NULL piece to callback; stdout wrapper covers sliding window & stop. */
    sample_cfg.max_new_tokens = GEN_SHORT_NEW_TOKENS;
    CapturedTokenStream raw_stream = {0};
    sampler_generate_with_callback(&model, NULL, NULL, 0,
                                   &sample_cfg, capture_token_callback, &raw_stream);
    TEST_ASSERT_EQUAL_INT(raw_stream.num_emitted, raw_stream.null_piece_count);

    const int long_prompt[GEN_PROMPT_LEN] = {0, 1, 2, 3, 4, 0};
    sampler_generate(&model, &tokenizer, long_prompt, GEN_PROMPT_LEN, &sample_cfg);
    sampler_generate(&model, NULL, NULL, 0, &sample_cfg);

    FILE *stop_file = FOPEN_CHECK(SAMPLER_STOP_PATH, "wb");
    fclose(stop_file);
    signal_handler_install(SAMPLER_STOP_PATH);
    sampler_generate(&model, &tokenizer, short_prompt, GEN_SHORT_PROMPT_LEN, &sample_cfg);
    signal_cleanup_stop_file();
    sampler_generate(NULL, NULL, NULL, 0, &sample_cfg);

    tokenizer_free(&tokenizer);
    gpt2_free(&model);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_sampler_greedy_topk_and_topp_filtering);
    RUN_TEST(test_sampler_fast_topk_matches_full_vocab_sort_exact);
    RUN_TEST(test_sampler_tiny_positive_temperature_returns_argmax_without_nan_overflow);
    RUN_TEST(test_sampler_ignores_nan_logits_in_fast_topk_and_full_vocab_paths);
    RUN_TEST(test_sampler_generate_with_callback_and_sliding_window_stop);
    return UNITY_END();
}
