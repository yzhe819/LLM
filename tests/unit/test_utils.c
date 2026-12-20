#include "unity.h"
#include "test_helpers.h"
#include "utils.h"

#include <stdlib.h>
#include <unistd.h>

enum {
    ALLOC_TEST_INTS    = 16,
    ALLOC_SENTINEL_VAL = 42,
    CALLOC_ELEM_BYTES  = 4,
    SEEK_TARGET_INDEX  = 2,
    PRNG_SYNC_STEPS    = 16,
    PRNG_SAMPLE_COUNT  = 10000,
    SHORT_COPY_BUF_LEN = 5,
    TRIM_BUF_LEN       = 32
};

static const uint64_t PRNG_SYNC_SEED    = 123456ULL;
static const uint64_t PRNG_STATS_SEED   = 777ULL;
static const float    EXPECTED_UNIFORM  = 0.5f;
static const float    EXPECTED_STD_DEV  = 1.0f;
static const float    UNIFORM_MEAN_TOL  = 0.03f;
static const float    NORMAL_STATS_TOL  = 0.05f;
static const float    FLOAT_PARSE_TOL   = 1e-7f;

static const char *TEMP_IO_FILE     = "build/test_utils_io.bin";
static const char *TEMP_NESTED_FILE = "build/test_utils_dir/sub1/sub2/file.bin";
static const char *BLOCKED_CHILD    = "build/test_utils_io.bin/child.txt";

void setUp(void) {
    test_ensure_build_dir();
}

void tearDown(void) {
    remove(TEMP_IO_FILE);
    remove(TEMP_NESTED_FILE);
    rmdir("build/test_utils_dir/sub1/sub2");
    rmdir("build/test_utils_dir/sub1");
    rmdir("build/test_utils_dir");
}

static void test_checked_memory_allocators_handle_zero_and_nonzero_sizes(void) {
    int *ints = (int *)MALLOC_CHECK(ALLOC_TEST_INTS * sizeof(int));
    ints[0] = ALLOC_SENTINEL_VAL;
    TEST_ASSERT_EQUAL_INT(ALLOC_SENTINEL_VAL, ints[0]);
    free(ints);

    void *zero_malloc = MALLOC_CHECK(0);
    void *zero_calloc = CALLOC_CHECK(0, CALLOC_ELEM_BYTES);
    TEST_ASSERT_NOT_NULL(zero_malloc);
    TEST_ASSERT_NOT_NULL(zero_calloc);
    free(zero_malloc);
    free(zero_calloc);
}

static void test_checked_file_io_and_parent_directory_creation(void) {
    const int32_t expected_words[] = {10, -20, 300, 4096};
    int32_t read_word = 0;

    FILE *write_file = FOPEN_CHECK(TEMP_IO_FILE, "wb");
    FWRITE_CHECK(expected_words, sizeof(int32_t), TEST_ARRAY_LEN(expected_words), write_file);
    FWRITE_CHECK(expected_words, sizeof(int32_t), 0, write_file);
    fclose(write_file);

    TEST_ASSERT_TRUE(llm_file_exists(TEMP_IO_FILE));
    TEST_ASSERT_FALSE(llm_file_exists("build"));
    TEST_ASSERT_FALSE(llm_file_exists(NULL));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, llm_ensure_parent_dir(BLOCKED_CHILD));

    FILE *read_file = FOPEN_CHECK(TEMP_IO_FILE, "rb");
    FREAD_CHECK(&read_word, sizeof(int32_t), 0, read_file);
    FSEEK_CHECK(read_file, (int64_t)(SEEK_TARGET_INDEX * sizeof(int32_t)), SEEK_SET);
    FREAD_CHECK(&read_word, sizeof(int32_t), 1, read_file);
    fclose(read_file);
    TEST_ASSERT_EQUAL_INT(expected_words[SEEK_TARGET_INDEX], read_word);

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, llm_ensure_parent_dir(NULL));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, llm_ensure_parent_dir("local_file.bin"));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, llm_ensure_parent_dir(TEMP_NESTED_FILE));

    FILE *nested_file = FOPEN_CHECK(TEMP_NESTED_FILE, "wb");
    fclose(nested_file);
    TEST_ASSERT_TRUE(llm_file_exists(TEMP_NESTED_FILE));

    double start_sec = llm_time_sec();
    double end_sec   = llm_time_sec();
    TEST_ASSERT_GREATER_THAN(0.0, start_sec);
    TEST_ASSERT_GREATER_OR_EQUAL(start_sec, end_sec);
}

static void test_xorshift_prng_determinism_distribution_and_null_guard(void) {
    TEST_ASSERT_EQUAL_UINT(0U, llm_rand_u32(NULL));
    TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, llm_rand_f32(NULL));
    TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, llm_rand_normal(NULL));

    uint64_t seed_alpha = PRNG_SYNC_SEED;
    uint64_t seed_beta  = PRNG_SYNC_SEED;
    uint64_t zero_seed  = 0ULL;
    for (int step = 0; step < PRNG_SYNC_STEPS; step++) {
        TEST_ASSERT_EQUAL_UINT(llm_rand_u32(&seed_alpha), llm_rand_u32(&seed_beta));
    }
    (void)llm_rand_u32(&zero_seed);
    TEST_ASSERT_TRUE(zero_seed != 0ULL);

    uint64_t rng_state   = PRNG_STATS_SEED;
    double   uniform_sum = 0.0;
    double   normal_sum  = 0.0;
    double   normal_sq   = 0.0;
    for (int idx = 0; idx < PRNG_SAMPLE_COUNT; idx++) {
        float uniform_sample = llm_rand_f32(&rng_state);
        float normal_sample  = llm_rand_normal(&rng_state);
        TEST_ASSERT_GREATER_OR_EQUAL(0.0f, uniform_sample);
        TEST_ASSERT_LESS_THAN(1.0f, uniform_sample);
        TEST_ASSERT_FLOAT_IS_FINITE(normal_sample);
        uniform_sum += (double)uniform_sample;
        normal_sum  += (double)normal_sample;
        normal_sq   += (double)normal_sample * (double)normal_sample;
    }

    double normal_mean = normal_sum / (double)PRNG_SAMPLE_COUNT;
    double normal_std  = sqrt(normal_sq / (double)PRNG_SAMPLE_COUNT - normal_mean * normal_mean);
    TEST_ASSERT_FLOAT_WITHIN(UNIFORM_MEAN_TOL, EXPECTED_UNIFORM,
                             (float)(uniform_sum / (double)PRNG_SAMPLE_COUNT));
    TEST_ASSERT_FLOAT_WITHIN(NORMAL_STATS_TOL, 0.0f, (float)normal_mean);
    TEST_ASSERT_FLOAT_WITHIN(NORMAL_STATS_TOL, EXPECTED_STD_DEV, (float)normal_std);
}

static void test_strict_numeric_parsers_reject_leading_and_trailing_whitespace(void) {
    int      parsed_int   = 0;
    float    parsed_float = 0.0f;
    uint64_t parsed_u64   = 0ULL;

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, llm_parse_int("-7", &parsed_int));
    TEST_ASSERT_EQUAL_INT(-7, parsed_int);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, llm_parse_int(" -1", &parsed_int));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, llm_parse_int("42 ", &parsed_int));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, llm_parse_int("\t10", &parsed_int));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, llm_parse_int("4x", &parsed_int));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, llm_parse_int("99999999999999999999", &parsed_int));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, llm_parse_int(NULL, &parsed_int));

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, llm_parse_float("3e-4", &parsed_float));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_PARSE_TOL, 3e-4f, parsed_float);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, llm_parse_float(" -1.0", &parsed_float));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, llm_parse_float("42.0 ", &parsed_float));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, llm_parse_float("nan", &parsed_float));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, llm_parse_float("inf", &parsed_float));

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, llm_parse_u64("1337", &parsed_u64));
    TEST_ASSERT_EQUAL_UINT64(1337ULL, parsed_u64);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, llm_parse_u64("-1", &parsed_u64));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, llm_parse_u64(" -1", &parsed_u64));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, llm_parse_u64("42 ", &parsed_u64));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, llm_parse_u64(" 42", &parsed_u64));
}

static void test_parse_bool_accepts_canonical_literals_and_rejects_invalid(void) {
    bool parsed_bool = false;

    const char *const true_literals[]  = {"true", "TRUE", "True", "1"};
    const char *const false_literals[] = {"false", "FALSE", "False", "0"};
    const char *const bad_literals[]   = {"", "2", "-1", "yes", "no", " true", "false "};

    for (size_t idx = 0; idx < TEST_ARRAY_LEN(true_literals); idx++) {
        parsed_bool = false;
        TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, llm_parse_bool(true_literals[idx], &parsed_bool));
        TEST_ASSERT_TRUE(parsed_bool);
    }
    for (size_t idx = 0; idx < TEST_ARRAY_LEN(false_literals); idx++) {
        parsed_bool = true;
        TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, llm_parse_bool(false_literals[idx], &parsed_bool));
        TEST_ASSERT_FALSE(parsed_bool);
    }
    for (size_t idx = 0; idx < TEST_ARRAY_LEN(bad_literals); idx++) {
        TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, llm_parse_bool(bad_literals[idx], &parsed_bool));
    }
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, llm_parse_bool(NULL, &parsed_bool));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, llm_parse_bool("true", NULL));
}

static void test_copy_str_and_in_place_str_trim(void) {
    char copy_buf[SHORT_COPY_BUF_LEN];
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, llm_copy_str(copy_buf, sizeof(copy_buf), "abcd"));
    TEST_ASSERT_EQUAL_STRING("abcd", copy_buf);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, llm_copy_str(copy_buf, sizeof(copy_buf), "abcde"));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, llm_copy_str(NULL, sizeof(copy_buf), "ab"));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, llm_copy_str(copy_buf, 0, "ab"));

    TEST_ASSERT_NULL(llm_str_trim(NULL));

    char padded_text[TRIM_BUF_LEN] = "  \t poetic code \r\n ";
    TEST_ASSERT_EQUAL_STRING("poetic code", llm_str_trim(padded_text));

    char blank_text[TRIM_BUF_LEN] = "   \t\r\n ";
    TEST_ASSERT_EQUAL_STRING("", llm_str_trim(blank_text));

    char clean_text[TRIM_BUF_LEN] = "already_trimmed";
    TEST_ASSERT_EQUAL_STRING("already_trimmed", llm_str_trim(clean_text));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_checked_memory_allocators_handle_zero_and_nonzero_sizes);
    RUN_TEST(test_checked_file_io_and_parent_directory_creation);
    RUN_TEST(test_xorshift_prng_determinism_distribution_and_null_guard);
    RUN_TEST(test_strict_numeric_parsers_reject_leading_and_trailing_whitespace);
    RUN_TEST(test_parse_bool_accepts_canonical_literals_and_rejects_invalid);
    RUN_TEST(test_copy_str_and_in_place_str_trim);
    return UNITY_END();
}
