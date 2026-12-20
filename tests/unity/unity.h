#ifndef UNITY_H
#define UNITY_H

#include <math.h>
#include <setjmp.h>
#include <stdbool.h>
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
void UnityDefaultTestRun(UnityTestFunction test_func, const char *func_name, int func_line);
_Noreturn void UnityFail(const char *message, int line);
_Noreturn void UnityIgnore(const char *message, int line);

void UnityAssertEqualInt(long long expected, long long actual,
                         const char *message, int line);
void UnityAssertEqualUInt(unsigned long long expected, unsigned long long actual,
                          const char *message, int line);
void UnityAssertEqualString(const char *expected, const char *actual,
                            const char *message, int line);
void UnityAssertFloatWithin(float delta, float expected, float actual,
                            const char *message, int line);
void UnityAssertEqualFloatArray(const float *expected, const float *actual,
                                size_t count, float delta, int line);

#define UNITY_BEGIN()        UnityBegin(__FILE__)
#define UNITY_END()          UnityEnd()
#define RUN_TEST(test_func)  UnityDefaultTestRun((test_func), #test_func, __LINE__)

#define TEST_FAIL_MESSAGE(message)    UnityFail((message), __LINE__)
#define TEST_FAIL()                   UnityFail("Explicit TEST_FAIL()", __LINE__)
#define TEST_IGNORE_MESSAGE(message)  UnityIgnore((message), __LINE__)
#define TEST_IGNORE()                 UnityIgnore("Ignored", __LINE__)

#define TEST_ASSERT(condition) \
    do { \
        if (!(condition)) { \
            UnityFail("FALSE: " #condition, __LINE__); \
        } \
    } while (0)

#define TEST_ASSERT_TRUE(condition)  TEST_ASSERT(condition)

#define TEST_ASSERT_FALSE(condition) \
    do { \
        if (condition) { \
            UnityFail("TRUE: " #condition, __LINE__); \
        } \
    } while (0)

#define TEST_ASSERT_MESSAGE(condition, message) \
    do { \
        if (!(condition)) { \
            UnityFail((message), __LINE__); \
        } \
    } while (0)

#define TEST_ASSERT_NULL(pointer) \
    do { \
        if ((pointer) != NULL) { \
            UnityFail("Expected NULL: " #pointer, __LINE__); \
        } \
    } while (0)

#define TEST_ASSERT_NOT_NULL(pointer) \
    do { \
        if ((pointer) == NULL) { \
            UnityFail("Expected non-NULL: " #pointer, __LINE__); \
        } \
    } while (0)

#define TEST_ASSERT_EQUAL_PTR(expected, actual) \
    do { \
        if ((const void *)(expected) != (const void *)(actual)) { \
            UnityFail("Pointer mismatch: " #expected " != " #actual, __LINE__); \
        } \
    } while (0)

#define TEST_ASSERT_EQUAL_INT(expected, actual) \
    UnityAssertEqualInt((long long)(expected), (long long)(actual), NULL, __LINE__)

#define TEST_ASSERT_EQUAL_INT_MESSAGE(expected, actual, message) \
    UnityAssertEqualInt((long long)(expected), (long long)(actual), (message), __LINE__)

#define TEST_ASSERT_EQUAL_UINT(expected, actual) \
    UnityAssertEqualUInt((unsigned long long)(expected), \
                         (unsigned long long)(actual), NULL, __LINE__)

#define TEST_ASSERT_EQUAL_SIZE_T(expected, actual) \
    UnityAssertEqualUInt((unsigned long long)(expected), \
                         (unsigned long long)(actual), NULL, __LINE__)

#define TEST_ASSERT_EQUAL_UINT64(expected, actual) \
    UnityAssertEqualUInt((unsigned long long)(expected), \
                         (unsigned long long)(actual), NULL, __LINE__)

#define TEST_ASSERT_GREATER_THAN(threshold, actual) \
    do { \
        if (!((actual) > (threshold))) { \
            UnityFail("Expected > " #threshold, __LINE__); \
        } \
    } while (0)

#define TEST_ASSERT_GREATER_OR_EQUAL(threshold, actual) \
    do { \
        if (!((actual) >= (threshold))) { \
            UnityFail("Expected >= " #threshold, __LINE__); \
        } \
    } while (0)

#define TEST_ASSERT_LESS_THAN(threshold, actual) \
    do { \
        if (!((actual) < (threshold))) { \
            UnityFail("Expected < " #threshold, __LINE__); \
        } \
    } while (0)

#define TEST_ASSERT_LESS_OR_EQUAL(threshold, actual) \
    do { \
        if (!((actual) <= (threshold))) { \
            UnityFail("Expected <= " #threshold, __LINE__); \
        } \
    } while (0)

#define TEST_ASSERT_EQUAL_STRING(expected, actual) \
    UnityAssertEqualString((expected), (actual), NULL, __LINE__)

#define TEST_ASSERT_FLOAT_WITHIN(delta, expected, actual) \
    UnityAssertFloatWithin((float)(delta), (float)(expected), (float)(actual), NULL, __LINE__)

#define TEST_ASSERT_FLOAT_WITHIN_MESSAGE(delta, expected, actual, message) \
    UnityAssertFloatWithin((float)(delta), (float)(expected), (float)(actual), \
                           (message), __LINE__)

#define TEST_ASSERT_FLOAT_IS_FINITE(value) \
    do { \
        if (!isfinite((value))) { \
            UnityFail("Expected finite: " #value, __LINE__); \
        } \
    } while (0)

#define TEST_ASSERT_EQUAL_FLOAT_ARRAY(expected, actual, count, delta) \
    UnityAssertEqualFloatArray((expected), (actual), (count), (float)(delta), __LINE__)

#endif /* UNITY_H */
