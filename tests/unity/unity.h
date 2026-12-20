#ifndef UNITY_H
#define UNITY_H

#include <math.h>
#include <setjmp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* Classic Unity-style C11 test framework (setUp/tearDown, setjmp isolation). */
typedef void (*UnityTestFunction)(void);

typedef struct {
    const char *test_file;
    const char *current_test_name;
    int         current_test_line;
    int         tests_run;
    int         tests_failed;
    int         tests_ignored;
    int         current_test_failed;
    int         current_test_ignored;
    jmp_buf     abort_frame;
} UnityState;

extern UnityState Unity;

void setUp(void);
void tearDown(void);
void UnityBegin(const char *filename);
int  UnityEnd(void);
void UnityDefaultTestRun(UnityTestFunction func, const char *func_name, int func_line);
void UnityFail(const char *msg, int line);
void UnityIgnore(const char *msg, int line);

void UnityAssertEqualInt(long long expected, long long actual, const char *msg, int line);
void UnityAssertEqualUInt(unsigned long long expected, unsigned long long actual,
                          const char *msg, int line);
void UnityAssertEqualString(const char *expected, const char *actual, const char *msg, int line);
void UnityAssertFloatWithin(float delta, float expected, float actual, const char *msg, int line);
void UnityAssertEqualFloatArray(const float *expected, const float *actual,
                                size_t n, float delta, int line);

#define UNITY_BEGIN()  UnityBegin(__FILE__)
#define UNITY_END()    UnityEnd()
#define RUN_TEST(fn)   UnityDefaultTestRun((fn), #fn, __LINE__)

#define TEST_FAIL_MESSAGE(m)   UnityFail((m), __LINE__)
#define TEST_FAIL()            UnityFail("Explicit TEST_FAIL()", __LINE__)
#define TEST_IGNORE_MESSAGE(m) UnityIgnore((m), __LINE__)
#define TEST_IGNORE()          UnityIgnore("Ignored", __LINE__)

#define TEST_ASSERT(c)            do { if (!(c)) UnityFail("FALSE: " #c, __LINE__); } while (0)
#define TEST_ASSERT_TRUE(c)       TEST_ASSERT(c)
#define TEST_ASSERT_FALSE(c)      do { if (c) UnityFail("TRUE: " #c, __LINE__); } while (0)
#define TEST_ASSERT_MESSAGE(c, m) do { if (!(c)) UnityFail((m), __LINE__); } while (0)
#define TEST_ASSERT_NULL(p)       do { if ((p) != NULL) UnityFail("Expected NULL: " #p, __LINE__); } while (0)
#define TEST_ASSERT_NOT_NULL(p)   do { if ((p) == NULL) UnityFail("Expected non-NULL: " #p, __LINE__); } while (0)
#define TEST_ASSERT_EQUAL_PTR(e, a) \
    do { if ((const void *)(e) != (const void *)(a)) UnityFail("Ptr mismatch", __LINE__); } while (0)

#define TEST_ASSERT_EQUAL_INT(e, a) \
    UnityAssertEqualInt((long long)(e), (long long)(a), NULL, __LINE__)
#define TEST_ASSERT_EQUAL_INT_MESSAGE(e, a, m) \
    UnityAssertEqualInt((long long)(e), (long long)(a), (m), __LINE__)
#define TEST_ASSERT_EQUAL_UINT(e, a) \
    UnityAssertEqualUInt((unsigned long long)(e), (unsigned long long)(a), NULL, __LINE__)
#define TEST_ASSERT_EQUAL_SIZE_T(e, a) \
    UnityAssertEqualUInt((unsigned long long)(e), (unsigned long long)(a), NULL, __LINE__)
#define TEST_ASSERT_EQUAL_UINT64(e, a) \
    UnityAssertEqualUInt((unsigned long long)(e), (unsigned long long)(a), NULL, __LINE__)

#define TEST_ASSERT_GREATER_THAN(t, a) \
    do { if (!((a) > (t)))  UnityFail("Expected > " #t, __LINE__); } while (0)
#define TEST_ASSERT_GREATER_OR_EQUAL(t, a) \
    do { if (!((a) >= (t))) UnityFail("Expected >= " #t, __LINE__); } while (0)
#define TEST_ASSERT_LESS_THAN(t, a) \
    do { if (!((a) < (t)))  UnityFail("Expected < " #t, __LINE__); } while (0)
#define TEST_ASSERT_LESS_OR_EQUAL(t, a) \
    do { if (!((a) <= (t))) UnityFail("Expected <= " #t, __LINE__); } while (0)

#define TEST_ASSERT_EQUAL_STRING(e, a) \
    UnityAssertEqualString((e), (a), NULL, __LINE__)
#define TEST_ASSERT_FLOAT_WITHIN(d, e, a) \
    UnityAssertFloatWithin((float)(d), (float)(e), (float)(a), NULL, __LINE__)
#define TEST_ASSERT_FLOAT_WITHIN_MESSAGE(d, e, a, m) \
    UnityAssertFloatWithin((float)(d), (float)(e), (float)(a), (m), __LINE__)
#define TEST_ASSERT_FLOAT_IS_FINITE(v) \
    do { if (!isfinite((v))) UnityFail("Expected finite: " #v, __LINE__); } while (0)
#define TEST_ASSERT_EQUAL_FLOAT_ARRAY(e, a, n, d) \
    UnityAssertEqualFloatArray((e), (a), (n), (float)(d), __LINE__)

#endif /* UNITY_H */
