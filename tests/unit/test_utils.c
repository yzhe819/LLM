#include "unity.h"
#include "utils.h"

#include <stdlib.h>
#include <unistd.h>

static const char *TMP_FILE   = "build/test_utils_io.bin";
static const char *TMP_NESTED = "build/test_utils_dir/sub1/sub2/file.bin";

void tearDown(void) {
    remove(TMP_FILE);
    remove(TMP_NESTED);
    rmdir("build/test_utils_dir/sub1/sub2");
    rmdir("build/test_utils_dir/sub1");
    rmdir("build/test_utils_dir");
}

static void test_alloc_io_fs_and_time(void) {
    int *p = MALLOC_CHECK(16 * sizeof(int));
    p[0] = 42;
    TEST_ASSERT_EQUAL_INT(42, p[0]);
    free(p);

    void *z1 = MALLOC_CHECK(0);
    void *z2 = CALLOC_CHECK(0, 4);
    TEST_ASSERT_NOT_NULL(z1);
    TEST_ASSERT_NOT_NULL(z2);
    free(z1);
    free(z2);

    int32_t out[4] = {10, -20, 300, 4096};
    int32_t val    = 0;

    FILE *wf = FOPEN_CHECK(TMP_FILE, "wb");
    FWRITE_CHECK(out, sizeof(int32_t), 4, wf);
    FWRITE_CHECK(out, sizeof(int32_t), 0, wf);
    fclose(wf);

    TEST_ASSERT_EQUAL_INT(1, llm_file_exists(TMP_FILE));
    TEST_ASSERT_EQUAL_INT(0, llm_file_exists("build"));
    TEST_ASSERT_EQUAL_INT(0, llm_file_exists(NULL));
    /* A regular file blocking a parent directory path must fail cleanly. */
    TEST_ASSERT_EQUAL_INT(-1, llm_ensure_parent_dir("build/test_utils_io.bin/child.txt"));

    FILE *rf = FOPEN_CHECK(TMP_FILE, "rb");
    FREAD_CHECK(&val, sizeof(int32_t), 0, rf);
    FSEEK_CHECK(rf, (off_t)(2 * sizeof(int32_t)), SEEK_SET);
    FREAD_CHECK(&val, sizeof(int32_t), 1, rf);
    fclose(rf);
    TEST_ASSERT_EQUAL_INT(300, val);

    TEST_ASSERT_EQUAL_INT(-1, llm_ensure_parent_dir(NULL));
    TEST_ASSERT_EQUAL_INT(0,  llm_ensure_parent_dir("local_file.bin"));
    TEST_ASSERT_EQUAL_INT(0,  llm_ensure_parent_dir(TMP_NESTED));

    FILE *nf = FOPEN_CHECK(TMP_NESTED, "wb");
    fclose(nf);
    TEST_ASSERT_EQUAL_INT(1, llm_file_exists(TMP_NESTED));

    double t1 = llm_time_sec();
    double t2 = llm_time_sec();
    TEST_ASSERT_GREATER_THAN(0.0, t1);
    TEST_ASSERT_GREATER_OR_EQUAL(t1, t2);
}

static void test_prng_and_strict_parsers(void) {
    uint64_t s1   = 123456ULL;
    uint64_t s2   = 123456ULL;
    uint64_t zero = 0ULL;

    for (int i = 0; i < 16; i++) {
        TEST_ASSERT_EQUAL_UINT(llm_rand_u32(&s1), llm_rand_u32(&s2));
    }
    (void)llm_rand_u32(&zero);
    TEST_ASSERT_TRUE(zero != 0ULL);

    uint64_t rng = 777ULL;
    double sum_u  = 0.0;
    double sum_n  = 0.0;
    double sum_sq = 0.0;
    const int N   = 10000;

    for (int i = 0; i < N; i++) {
        float u = llm_rand_f32(&rng);
        float z = llm_rand_normal(&rng);
        TEST_ASSERT_GREATER_OR_EQUAL(0.0f, u);
        TEST_ASSERT_LESS_THAN(1.0f, u);
        TEST_ASSERT_FLOAT_IS_FINITE(z);
        sum_u  += u;
        sum_n  += z;
        sum_sq += (double)z * (double)z;
    }

    double mean_n = sum_n / N;
    double std_n  = sqrt(sum_sq / N - mean_n * mean_n);
    TEST_ASSERT_FLOAT_WITHIN(0.03f, 0.5f, (float)(sum_u / N));
    TEST_ASSERT_FLOAT_WITHIN(0.05f, 0.0f, (float)mean_n);
    TEST_ASSERT_FLOAT_WITHIN(0.05f, 1.0f, (float)std_n);

    int      iv = 0;
    float    fv = 0.0f;
    uint64_t uv = 0;
    char     buf[5];

    TEST_ASSERT_EQUAL_INT(0,  llm_parse_int("-7", &iv));
    TEST_ASSERT_EQUAL_INT(-7, iv);
    TEST_ASSERT_EQUAL_INT(-1, llm_parse_int("4x", &iv));
    TEST_ASSERT_EQUAL_INT(-1, llm_parse_int("99999999999999999999", &iv));

    TEST_ASSERT_EQUAL_INT(0, llm_parse_float("3e-4", &fv));
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, 3e-4f, fv);
    TEST_ASSERT_EQUAL_INT(-1, llm_parse_float("nan", &fv));
    TEST_ASSERT_EQUAL_INT(-1, llm_parse_float("inf", &fv));

    TEST_ASSERT_EQUAL_INT(0, llm_parse_u64("1337", &uv));
    TEST_ASSERT_EQUAL_UINT64(1337ULL, uv);
    TEST_ASSERT_EQUAL_INT(-1, llm_parse_u64("-1", &uv));

    TEST_ASSERT_EQUAL_INT(0, llm_copy_str(buf, sizeof(buf), "abcd"));
    TEST_ASSERT_EQUAL_STRING("abcd", buf);
    TEST_ASSERT_EQUAL_INT(-1, llm_copy_str(buf, sizeof(buf), "abcde"));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_alloc_io_fs_and_time);
    RUN_TEST(test_prng_and_strict_parsers);
    return UNITY_END();
}
