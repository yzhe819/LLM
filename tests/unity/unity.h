#ifndef UNITY_H
#define UNITY_H

#include <math.h>
#include <setjmp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/*
 * Classic Unity-Style C Unit Testing Framework (Pure C11, Zero Dependencies)
 *
 * Implements the canonical ThrowTheSwitch Unity API used across C projects:
 *   - Lifecycle hooks : setUp() and tearDown() executed around every test case
 *   - Test isolation  : setjmp/longjmp aborts only the failing test so the
 *                       remaining tests in the suite still execute
 *   - Runner macros   : UNITY_BEGIN(), RUN_TEST(fn), UNITY_END()
 *   - Assertions      : TEST_ASSERT_TRUE/FALSE, EQUAL_INT/UINT/SIZE_T/STRING,
 *                       NULL/NOT_NULL, FLOAT_WITHIN, EQUAL_FLOAT_ARRAY,
 *                       GREATER_THAN, LESS_THAN, FAIL_MESSAGE, IGNORE_MESSAGE
 */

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

/* Suite hooks (implemented per test file, or default empty weak stubs in unity.c) */
void setUp(void);
void tearDown(void);

/* Core framework functions */
void UnityBegin(const char *filename);
int  UnityEnd(void);
void UnityDefaultTestRun(UnityTestFunction func, const char *func_name, int func_line);

/* Assertion helpers */
void UnityFail(const char *msg, int line);
void UnityIgnore(const char *msg, int line);
void UnityAssertEqualInt(long long expected, long long actual, const char *msg, int line);
void UnityAssertEqualUInt(unsigned long long expected, unsigned long long actual,
                          const char *msg, int line);
void UnityAssertEqualString(const char *expected, const char *actual,
                            const char *msg, int line);
void UnityAssertFloatWithin(float delta, float expected, float actual,
                            const char *msg, int line);
void UnityAssertEqualFloatArray(const float *expected, const float *actual,
                                size_t num_elements, float delta, int line);

/* Runner macros */
#define UNITY_BEGIN() UnityBegin(__FILE__)
#define UNITY_END()   UnityEnd()
#define RUN_TEST(func) UnityDefaultTestRun((func), #func, __LINE__)

/* Failure & ignore control */
#define TEST_FAIL_MESSAGE(msg)   UnityFail((msg), __LINE__)
#define TEST_FAIL()              UnityFail("Explicit TEST_FAIL()", __LINE__)
#define TEST_IGNORE_MESSAGE(msg) UnityIgnore((msg), __LINE__)
#define TEST_IGNORE()            UnityIgnore("Ignored", __LINE__)

/* Boolean assertions */
#define TEST_ASSERT(cond) \
    do { if (!(cond)) UnityFail("Expression evaluated to FALSE: " #cond, __LINE__); } while (0)
#define TEST_ASSERT_TRUE(cond) TEST_ASSERT(cond)
#define TEST_ASSERT_FALSE(cond) \
    do { if (cond) UnityFail("Expression evaluated to TRUE: " #cond, __LINE__); } while (0)
#define TEST_ASSERT_MESSAGE(cond, msg) \
    do { if (!(cond)) UnityFail((msg), __LINE__); } while (0)

/* Pointer assertions */
#define TEST_ASSERT_NULL(ptr) \
    do { if ((ptr) != NULL) UnityFail("Expected NULL: " #ptr, __LINE__); } while (0)
#define TEST_ASSERT_NOT_NULL(ptr) \
    do { if ((ptr) == NULL) UnityFail("Expected non-NULL: " #ptr, __LINE__); } while (0)
#define TEST_ASSERT_EQUAL_PTR(exp, act) \
    do { if ((const void *)(exp) != (const void *)(act)) \
        UnityFail("Pointer mismatch: " #exp " != " #act, __LINE__); } while (0)

/* Integer & size assertions */
#define TEST_ASSERT_EQUAL_INT(exp, act) \
    UnityAssertEqualInt((long long)(exp), (long long)(act), NULL, __LINE__)
#define TEST_ASSERT_EQUAL_INT_MESSAGE(exp, act, msg) \
    UnityAssertEqualInt((long long)(exp), (long long)(act), (msg), __LINE__)
#define TEST_ASSERT_EQUAL_UINT(exp, act) \
    UnityAssertEqualUInt((unsigned long long)(exp), (unsigned long long)(act), NULL, __LINE__)
#define TEST_ASSERT_EQUAL_SIZE_T(exp, act) \
    UnityAssertEqualUInt((unsigned long long)(exp), (unsigned long long)(act), NULL, __LINE__)
#define TEST_ASSERT_EQUAL_UINT64(exp, act) \
    UnityAssertEqualUInt((unsigned long long)(exp), (unsigned long long)(act), NULL, __LINE__)

/* Comparison assertions */
#define TEST_ASSERT_GREATER_THAN(threshold, actual) \
    do { if (!((actual) > (threshold))) \
        UnityFail("Expected " #actual " > " #threshold, __LINE__); } while (0)
#define TEST_ASSERT_GREATER_OR_EQUAL(threshold, actual) \
    do { if (!((actual) >= (threshold))) \
        UnityFail("Expected " #actual " >= " #threshold, __LINE__); } while (0)
#define TEST_ASSERT_LESS_THAN(threshold, actual) \
    do { if (!((actual) < (threshold))) \
        UnityFail("Expected " #actual " < " #threshold, __LINE__); } while (0)
#define TEST_ASSERT_LESS_OR_EQUAL(threshold, actual) \
    do { if (!((actual) <= (threshold))) \
        UnityFail("Expected " #actual " <= " #threshold, __LINE__); } while (0)

/* String assertions */
#define TEST_ASSERT_EQUAL_STRING(exp, act) \
    UnityAssertEqualString((exp), (act), NULL, __LINE__)

/* Floating-point assertions */
#define TEST_ASSERT_FLOAT_WITHIN(delta, exp, act) \
    UnityAssertFloatWithin((float)(delta), (float)(exp), (float)(act), NULL, __LINE__)
#define TEST_ASSERT_FLOAT_WITHIN_MESSAGE(delta, exp, act, msg) \
    UnityAssertFloatWithin((float)(delta), (float)(exp), (float)(act), (msg), __LINE__)
#define TEST_ASSERT_FLOAT_IS_FINITE(val) \
    do { if (!isfinite((val))) UnityFail("Expected finite float: " #val, __LINE__); } while (0)
#define TEST_ASSERT_EQUAL_FLOAT_ARRAY(exp, act, count, delta) \
    UnityAssertEqualFloatArray((exp), (act), (count), (float)(delta), __LINE__)

#endif /* UNITY_H */
