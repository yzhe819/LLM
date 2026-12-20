#include "unity.h"
#include "dataloader.h"
#include "test_helpers.h"

enum {
    TEST_BATCH_SIZE        = 2,
    TEST_SEQ_LEN           = 4,
    TOKENS_PER_BATCH       = TEST_BATCH_SIZE * TEST_SEQ_LEN,
    SHARD_NUM_TOKENS       = 17,
    SHARD_A_START_TOKEN    = 100,
    SHARD_B_START_TOKEN    = 200,
    SEEK_TOKEN_OFFSET      = 5,
    PAST_END_SEEK_OFFSET   = 9999,
    TOTAL_MULTI_BATCHES    = 4,
    SHUFFLE_TRACE_STEPS    = 6,
    SHUFFLE_CHECKPOINT_IDX = 3,
    RAW_SHARD_TOKENS       = 20,
    INVALID_DATA_VERSION   = 99,
    TRUNCATED_CLAIMED_TOKS = 100,
    TRUNCATED_ACTUAL_TOKS  = 10,
    UNDERSIZED_SHARD_TOKS  = 4,
    OVERFLOW_DIM_64K       = 65536
};

static const uint64_t SHUFFLE_TEST_SEED = 1337ULL;

static const char *SINGLE_SHARD_PATH  = "build/test_dl_shard.bin";
static const char *LITERAL_BRACK_PATH = "build/test_dl_[literal].bin";
static const char *MULTI_SHARD_A      = "build/test_dl_multi_00.bin";
static const char *MULTI_SHARD_B      = "build/test_dl_multi_01.bin";
static const char *MULTI_SHARD_GLOB   = "build/test_dl_multi_*.bin";
static const char *RAW_SHARD_PATH     = "build/test_dl_raw.bin";
static const char *CORRUPT_SHARD_PATH = "build/test_dl_bad.bin";

static int shard_start_to_bucket(int first_token) {
    if (first_token == SHARD_A_START_TOKEN) {
        return 0;
    }
    if (first_token == SHARD_A_START_TOKEN + TOKENS_PER_BATCH) {
        return 1;
    }
    if (first_token == SHARD_B_START_TOKEN) {
        return 2;
    }
    if (first_token == SHARD_B_START_TOKEN + TOKENS_PER_BATCH) {
        return 3;
    }
    return -1;
}

void setUp(void) {
    test_ensure_build_dir();
}

void tearDown(void) {
    remove(SINGLE_SHARD_PATH);
    remove(LITERAL_BRACK_PATH);
    remove(MULTI_SHARD_A);
    remove(MULTI_SHARD_B);
    remove(RAW_SHARD_PATH);
    remove(CORRUPT_SHARD_PATH);
}

static void test_dataloader_single_shard_batching_seek_reset_and_wrap(void) {
    test_write_dataset_shard(SINGLE_SHARD_PATH, LLMC_DATA_VERSION,
                             SHARD_NUM_TOKENS, SHARD_NUM_TOKENS, SHARD_A_START_TOKEN, 0);

    DataLoader loader = {0};
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          dataloader_init(&loader, SINGLE_SHARD_PATH,
                                          TEST_BATCH_SIZE, TEST_SEQ_LEN));
    TEST_ASSERT_EQUAL_SIZE_T(SHARD_NUM_TOKENS, loader.num_tokens);
    TEST_ASSERT_EQUAL_SIZE_T(2U, loader.num_batches);

    dataloader_next_batch(&loader);
    for (int idx = 0; idx < TOKENS_PER_BATCH; idx++) {
        TEST_ASSERT_EQUAL_INT(SHARD_A_START_TOKEN + idx, loader.inputs[idx]);
        TEST_ASSERT_EQUAL_INT(SHARD_A_START_TOKEN + LLM_CAUSAL_TARGET_OFFSET + idx,
                              loader.targets[idx]);
    }

    dataloader_next_batch(&loader);
    TEST_ASSERT_EQUAL_INT(SHARD_A_START_TOKEN + TOKENS_PER_BATCH, loader.inputs[0]);
    TEST_ASSERT_EQUAL_SIZE_T(0U, loader.current_pos);

    dataloader_seek(&loader, SEEK_TOKEN_OFFSET);
    dataloader_next_batch(&loader);
    TEST_ASSERT_EQUAL_INT(SHARD_A_START_TOKEN + SEEK_TOKEN_OFFSET, loader.inputs[0]);

    dataloader_seek(&loader, PAST_END_SEEK_OFFSET);
    TEST_ASSERT_EQUAL_SIZE_T(0U, loader.current_pos);

    dataloader_next_batch(&loader);
    dataloader_reset(&loader);
    TEST_ASSERT_EQUAL_SIZE_T(0U, loader.current_pos);

    dataloader_free(&loader);
    dataloader_free(NULL);
}

static void test_dataloader_multi_shard_glob_and_literal_bracket_paths(void) {
    test_write_dataset_shard(MULTI_SHARD_A, LLMC_DATA_VERSION,
                             SHARD_NUM_TOKENS, SHARD_NUM_TOKENS, SHARD_A_START_TOKEN, 0);
    test_write_dataset_shard(MULTI_SHARD_B, LLMC_DATA_VERSION,
                             SHARD_NUM_TOKENS, SHARD_NUM_TOKENS, SHARD_B_START_TOKEN, 0);

    DataLoader loader = {0};
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          dataloader_init(&loader, MULTI_SHARD_GLOB,
                                          TEST_BATCH_SIZE, TEST_SEQ_LEN));
    TEST_ASSERT_EQUAL_SIZE_T(2U, loader.num_shards);
    TEST_ASSERT_EQUAL_SIZE_T(TOTAL_MULTI_BATCHES, loader.num_batches);

    const int expected_starts[] = {
        SHARD_A_START_TOKEN,
        SHARD_A_START_TOKEN + TOKENS_PER_BATCH,
        SHARD_B_START_TOKEN,
        SHARD_B_START_TOKEN + TOKENS_PER_BATCH,
        SHARD_A_START_TOKEN
    };
    for (size_t step_idx = 0; step_idx < TEST_ARRAY_LEN(expected_starts); step_idx++) {
        dataloader_next_batch(&loader);
        TEST_ASSERT_EQUAL_INT(expected_starts[step_idx], loader.inputs[0]);
    }
    dataloader_free(&loader);

    /* A real single file whose name contains '[' must open cleanly without glob failure. */
    test_write_dataset_shard(LITERAL_BRACK_PATH, LLMC_DATA_VERSION,
                             SHARD_NUM_TOKENS, SHARD_NUM_TOKENS, SHARD_A_START_TOKEN, 0);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          dataloader_init(&loader, LITERAL_BRACK_PATH,
                                          TEST_BATCH_SIZE, TEST_SEQ_LEN));
    dataloader_next_batch(&loader);
    TEST_ASSERT_EQUAL_INT(SHARD_A_START_TOKEN, loader.inputs[0]);
    dataloader_free(&loader);
}

static void test_dataloader_deterministic_epoch_shuffle_and_cursor_resume(void) {
    test_write_dataset_shard(MULTI_SHARD_A, LLMC_DATA_VERSION,
                             SHARD_NUM_TOKENS, SHARD_NUM_TOKENS, SHARD_A_START_TOKEN, 0);
    test_write_dataset_shard(MULTI_SHARD_B, LLMC_DATA_VERSION,
                             SHARD_NUM_TOKENS, SHARD_NUM_TOKENS, SHARD_B_START_TOKEN, 0);

    DataLoader loader  = {0};
    DataLoader resumed = {0};
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          dataloader_init(&loader, MULTI_SHARD_GLOB,
                                          TEST_BATCH_SIZE, TEST_SEQ_LEN));
    dataloader_set_shuffle(&loader, true, SHUFFLE_TEST_SEED);
    TEST_ASSERT_TRUE(loader.shuffle);

    int    bucket_hits[TOTAL_MULTI_BATCHES] = {0};
    int    batch_starts[SHUFFLE_TRACE_STEPS] = {0};
    size_t saved_cursor = 0;
    for (int step_idx = 0; step_idx < SHUFFLE_TRACE_STEPS; step_idx++) {
        if (step_idx == SHUFFLE_CHECKPOINT_IDX) {
            saved_cursor = loader.current_pos;
        }
        dataloader_next_batch(&loader);
        batch_starts[step_idx] = loader.inputs[0];
        if (step_idx < TOTAL_MULTI_BATCHES) {
            int bucket_idx = shard_start_to_bucket(batch_starts[step_idx]);
            TEST_ASSERT_GREATER_OR_EQUAL(0, bucket_idx);
            bucket_hits[bucket_idx]++;
        }
    }
    for (int bucket_idx = 0; bucket_idx < TOTAL_MULTI_BATCHES; bucket_idx++) {
        TEST_ASSERT_EQUAL_INT(1, bucket_hits[bucket_idx]);
    }

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          dataloader_init(&resumed, MULTI_SHARD_GLOB,
                                          TEST_BATCH_SIZE, TEST_SEQ_LEN));
    dataloader_set_shuffle(&resumed, true, SHUFFLE_TEST_SEED);
    dataloader_seek(&resumed, saved_cursor);
    for (int step_idx = SHUFFLE_CHECKPOINT_IDX; step_idx < SHUFFLE_TRACE_STEPS; step_idx++) {
        dataloader_next_batch(&resumed);
        TEST_ASSERT_EQUAL_INT(batch_starts[step_idx], resumed.inputs[0]);
    }

    dataloader_set_shuffle(&resumed, false, 0ULL);
    TEST_ASSERT_FALSE(resumed.shuffle);
    dataloader_reset(&resumed);
    dataloader_next_batch(&resumed);
    TEST_ASSERT_EQUAL_INT(SHARD_A_START_TOKEN, resumed.inputs[0]);

    dataloader_free(&resumed);
    dataloader_free(&loader);
}

static void test_dataloader_headerless_raw_fallback_and_corrupt_shard_guards(void) {
    FILE *raw_file = FOPEN_CHECK(RAW_SHARD_PATH, "wb");
    for (uint16_t tok_idx = 0; tok_idx < RAW_SHARD_TOKENS; tok_idx++) {
        FWRITE_CHECK(&tok_idx, sizeof(uint16_t), 1, raw_file);
    }
    fclose(raw_file);

    DataLoader loader = {0};
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          dataloader_init(&loader, RAW_SHARD_PATH,
                                          TEST_BATCH_SIZE, TEST_SEQ_LEN));
    dataloader_next_batch(&loader);
    TEST_ASSERT_EQUAL_INT(0, loader.inputs[0]);
    TEST_ASSERT_EQUAL_INT(LLM_CAUSAL_TARGET_OFFSET, loader.targets[0]);
    dataloader_free(&loader);

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR,
                          dataloader_init(NULL, SINGLE_SHARD_PATH, TEST_BATCH_SIZE, TEST_SEQ_LEN));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR,
                          dataloader_init(&loader, NULL, TEST_BATCH_SIZE, TEST_SEQ_LEN));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR,
                          dataloader_init(&loader, SINGLE_SHARD_PATH,
                                          LLM_MAX_ALLOWED_BATCH + 1, TEST_SEQ_LEN));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR,
                          dataloader_init(&loader, SINGLE_SHARD_PATH,
                                          OVERFLOW_DIM_64K, OVERFLOW_DIM_64K));
    dataloader_next_batch(NULL);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR,
                          dataloader_init(&loader, "build/no_such_shard.bin",
                                          TEST_BATCH_SIZE, TEST_SEQ_LEN));

    FILE *empty_file = FOPEN_CHECK(CORRUPT_SHARD_PATH, "wb");
    fclose(empty_file);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR,
                          dataloader_init(&loader, CORRUPT_SHARD_PATH,
                                          TEST_BATCH_SIZE, TEST_SEQ_LEN));

    test_write_dataset_shard(CORRUPT_SHARD_PATH, INVALID_DATA_VERSION,
                             RAW_SHARD_TOKENS, RAW_SHARD_TOKENS, 0, 0);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR,
                          dataloader_init(&loader, CORRUPT_SHARD_PATH,
                                          TEST_BATCH_SIZE, TEST_SEQ_LEN));

    test_write_dataset_shard(CORRUPT_SHARD_PATH, LLMC_DATA_VERSION,
                             TRUNCATED_CLAIMED_TOKS, TRUNCATED_ACTUAL_TOKS, 0, 0);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR,
                          dataloader_init(&loader, CORRUPT_SHARD_PATH,
                                          TEST_BATCH_SIZE, TEST_SEQ_LEN));

    test_write_dataset_shard(CORRUPT_SHARD_PATH, LLMC_DATA_VERSION,
                             UNDERSIZED_SHARD_TOKS, UNDERSIZED_SHARD_TOKS, 0, 0);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR,
                          dataloader_init(&loader, CORRUPT_SHARD_PATH,
                                          TEST_BATCH_SIZE, TEST_SEQ_LEN));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_dataloader_single_shard_batching_seek_reset_and_wrap);
    RUN_TEST(test_dataloader_multi_shard_glob_and_literal_bracket_paths);
    RUN_TEST(test_dataloader_deterministic_epoch_shuffle_and_cursor_resume);
    RUN_TEST(test_dataloader_headerless_raw_fallback_and_corrupt_shard_guards);
    return UNITY_END();
}
