#include "unity.h"
#include "utils.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

/* Unit tests covering every function in src/core/utils.c */

static const char *TMP_FILE = "build/test_utils_io.bin";
static const char *TMP_NESTED = "build/test_utils_dir/sub1/sub2/file.bin";

void tearDown(void) {
    remove(TMP_FILE);
    remove(TMP_NESTED);
    rmdir("build/test_utils_dir/sub1/sub2");
    rmdir("build/test_utils_dir/sub1");
    rmdir("build/test_utils_dir");
}

static void test_malloc_and_calloc_check(void) {
    int *p = (int *)MALLOC_CHECK(16 * sizeof(int));
    TEST_ASSERT_NOT_NULL(p);
    p[0] = 42;
    TEST_ASSERT_EQUAL_INT(42, p[0]);
    free(p);

    /* Zero-byte allocations safely return a valid freeable pointer */
    void *z1 = MALLOC_CHECK(0);
    void *z2 = CALLOC_CHECK(0, 4);
    TEST_ASSERT_NOT_NULL(z1);
    TEST_ASSERT_NOT_NULL(z2);
    free(z1);
    free(z2);

    float *zeros = (float *)CALLOC_CHECK(32, sizeof(float));
    TEST_ASSERT_NOT_NULL(zeros);
    for (int i = 0; i < 32; i++) {
        TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, zeros[i]);
    }
    free(zeros);
}

static void test_file_io_write_seek_read_roundtrip(void) {
    int32_t data_out[4] = {10, -20, 300, 4096};
    FILE *wf = FOPEN_CHECK(TMP_FILE, "wb");
    FWRITE_CHECK(data_out, sizeof(int32_t), 4, wf);
    /* Zero-count write is a safe no-op */
    FWRITE_CHECK(data_out, sizeof(int32_t), 0, wf);
    fclose(wf);

    TEST_ASSERT_EQUAL_INT(1, llm_file_exists(TMP_FILE));

    int32_t val = 0;
    FILE *rf = FOPEN_CHECK(TMP_FILE, "rb");
    /* Zero-count read is a safe no-op */
    FREAD_CHECK(&val, sizeof(int32_t), 0, rf);
    /* Seek directly to index 2 */
    FSEEK_CHECK(rf, (long)(2 * sizeof(int32_t)), SEEK_SET);
    FREAD_CHECK(&val, sizeof(int32_t), 1, rf);
    fclose(rf);

    TEST_ASSERT_EQUAL_INT(300, val);
}

static void test_file_exists_and_ensure_parent_dir(void) {
    TEST_ASSERT_EQUAL_INT(0, llm_file_exists(NULL));
    TEST_ASSERT_EQUAL_INT(0, llm_file_exists(""));
    TEST_ASSERT_EQUAL_INT(0, llm_file_exists("build/definitely_nonexistent_file.xyz"));
    /* Directories are not regular files */
    TEST_ASSERT_EQUAL_INT(0, llm_file_exists("build"));

    TEST_ASSERT_EQUAL_INT(-1, llm_ensure_parent_dir(NULL));
    TEST_ASSERT_EQUAL_INT(-1, llm_ensure_parent_dir(""));
    TEST_ASSERT_EQUAL_INT(0, llm_ensure_parent_dir("local_file_no_dir.bin"));

    TEST_ASSERT_EQUAL_INT(0, llm_ensure_parent_dir(TMP_NESTED));
    FILE *fp = FOPEN_CHECK(TMP_NESTED, "wb");
    fclose(fp);
    TEST_ASSERT_EQUAL_INT(1, llm_file_exists(TMP_NESTED));
}

static void test_time_sec_is_monotonic(void) {
    double t1 = llm_time_sec();
    double t2 = llm_time_sec();
    TEST_ASSERT_GREATER_THAN(0.0, t1);
    TEST_ASSERT_GREATER_OR_EQUAL(t1, t2);
}

static void test_prng_determinism_and_distributions(void) {
    uint64_t s1 = 123456ULL;
    uint64_t s2 = 123456ULL;
    for (int i = 0; i < 16; i++) {
        TEST_ASSERT_EQUAL_UINT(llm_rand_u32(&s1), llm_rand_u32(&s2));
    }

    /* Zero state must auto-recover and still produce non-zero sequence */
    uint64_t zero_state = 0ULL;
    uint32_t first = llm_rand_u32(&zero_state);
    TEST_ASSERT_TRUE(zero_state != 0ULL);
    TEST_ASSERT_TRUE(first != 0U || llm_rand_u32(&zero_state) != 0U);

    /* Uniform [0, 1) mean should be close to 0.5 */
    uint64_t rng = 777ULL;
    double sum_u = 0.0;
    const int N = 10000;
    for (int i = 0; i < N; i++) {
        float u = llm_rand_f32(&rng);
        TEST_ASSERT_GREATER_OR_EQUAL(0.0f, u);
        TEST_ASSERT_LESS_THAN(1.0f, u);
        sum_u += u;
    }
    TEST_ASSERT_FLOAT_WITHIN(0.03f, 0.5f, (float)(sum_u / N));

    /* Standard normal N(0, 1) mean ~ 0, std ~ 1 */
    double sum_n = 0.0, sum_sq = 0.0;
    for (int i = 0; i < N; i++) {
        float z = llm_rand_normal(&rng);
        TEST_ASSERT_FLOAT_IS_FINITE(z);
        sum_n  += z;
        sum_sq += (double)z * (double)z;
    }
    double mean = sum_n / N;
    double std  = sqrt(sum_sq / N - mean * mean);
    TEST_ASSERT_FLOAT_WITHIN(0.05f, 0.0f, (float)mean);
    TEST_ASSERT_FLOAT_WITHIN(0.05f, 1.0f, (float)std);
}

static void test_strict_parsers_and_copy_str(void) {
    int iv = 0;
    TEST_ASSERT_EQUAL_INT(0,  llm_parse_int("42", &iv));
    TEST_ASSERT_EQUAL_INT(42, iv);
    TEST_ASSERT_EQUAL_INT(0,  llm_parse_int("-7", &iv));
    TEST_ASSERT_EQUAL_INT(-7, iv);
    TEST_ASSERT_EQUAL_INT(-1, llm_parse_int("4x", &iv));
    TEST_ASSERT_EQUAL_INT(-1, llm_parse_int("abc", &iv));
    TEST_ASSERT_EQUAL_INT(-1, llm_parse_int("", &iv));
    TEST_ASSERT_EQUAL_INT(-1, llm_parse_int("99999999999999999999", &iv));

    float fv = 0.0f;
    TEST_ASSERT_EQUAL_INT(0,  llm_parse_float("3e-4", &fv));
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, 3e-4f, fv);
    TEST_ASSERT_EQUAL_INT(-1, llm_parse_float("1.5abc", &fv));
    TEST_ASSERT_EQUAL_INT(-1, llm_parse_float("nan", &fv));
    TEST_ASSERT_EQUAL_INT(-1, llm_parse_float("inf", &fv));

    uint64_t uv = 0;
    TEST_ASSERT_EQUAL_INT(0, llm_parse_u64("1337", &uv));
    TEST_ASSERT_EQUAL_UINT64(1337ULL, uv);
    TEST_ASSERT_EQUAL_INT(-1, llm_parse_u64("-1", &uv));
    TEST_ASSERT_EQUAL_INT(-1, llm_parse_u64("12abc", &uv));

    char buf[5];
    TEST_ASSERT_EQUAL_INT(0,  llm_copy_str(buf, sizeof(buf), "abcd"));
    TEST_ASSERT_EQUAL_STRING("abcd", buf);
    TEST_ASSERT_EQUAL_INT(-1, llm_copy_str(buf, sizeof(buf), "abcde"));
    TEST_ASSERT_EQUAL_INT(-1, llm_copy_str(NULL, 5, "a"));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_malloc_and_calloc_check);
    RUN_TEST(test_file_io_write_seek_read_roundtrip);
    RUN_TEST(test_file_exists_and_ensure_parent_dir);
    RUN_TEST(test_time_sec_is_monotonic);
    RUN_TEST(test_prng_determinism_and_distributions);
    RUN_TEST(test_strict_parsers_and_copy_str);
    return UNITY_END();
}
