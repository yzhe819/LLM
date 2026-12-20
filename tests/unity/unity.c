#include "unity.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

UnityState Unity;

/* Default empty hooks; test files may override setUp() / tearDown() as needed. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((weak)) void setUp(void) {}
__attribute__((weak)) void tearDown(void) {}
#elif defined(UNITY_DEFINE_DEFAULT_HOOKS)
void setUp(void) {}
void tearDown(void) {}
#endif

void UnityBegin(const char *filename) {
    memset(&Unity, 0, sizeof(Unity));
    Unity.test_file = filename;
    printf("\n=== Suite: %s ===\n", filename);
}

int UnityEnd(void) {
    printf("-----------------------\n");
    printf("%d Tests %d Failures %d Ignored\n",
           Unity.tests_run, Unity.tests_failed, Unity.tests_ignored);
    if (Unity.tests_failed == 0) {
        printf("OK\n");
        return 0;
    }
    printf("FAIL\n");
    return 1;
}

void UnityDefaultTestRun(UnityTestFunction func, const char *func_name, int func_line) {
    Unity.current_test_name    = func_name;
    Unity.current_test_line    = func_line;
    Unity.current_test_failed  = 0;
    Unity.current_test_ignored = 0;
    Unity.tests_run++;

    if (setjmp(Unity.abort_frame) == 0) {
        setUp();
        func();
    }
    tearDown();

    if (Unity.current_test_ignored) {
        Unity.tests_ignored++;
        printf("  [IGNORE] %s\n", func_name);
    } else if (Unity.current_test_failed) {
        Unity.tests_failed++;
    } else {
        printf("  [PASS]   %s\n", func_name);
    }
}

void UnityFail(const char *msg, int line) {
    Unity.current_test_failed = 1;
    fprintf(stderr, "  [FAIL]   %s:%d:%s: %s\n",
            Unity.test_file, line, Unity.current_test_name,
            msg ? msg : "Assertion failed");
    longjmp(Unity.abort_frame, 1);
}

void UnityIgnore(const char *msg, int line) {
    Unity.current_test_ignored = 1;
    printf("  [IGNORE] %s:%d:%s: %s\n",
           Unity.test_file, line, Unity.current_test_name,
           msg ? msg : "Test ignored");
    longjmp(Unity.abort_frame, 1);
}

void UnityAssertEqualInt(long long expected, long long actual, const char *msg, int line) {
    if (expected != actual) {
        char buf[256];
        snprintf(buf, sizeof(buf), "Expected %lld Was %lld%s%s",
                 expected, actual, msg ? " | " : "", msg ? msg : "");
        UnityFail(buf, line);
    }
}

void UnityAssertEqualUInt(unsigned long long expected, unsigned long long actual,
                          const char *msg, int line) {
    if (expected != actual) {
        char buf[256];
        snprintf(buf, sizeof(buf), "Expected %llu Was %llu%s%s",
                 expected, actual, msg ? " | " : "", msg ? msg : "");
        UnityFail(buf, line);
    }
}

void UnityAssertEqualString(const char *expected, const char *actual,
                            const char *msg, int line) {
    if (expected == NULL && actual == NULL) return;
    if (expected == NULL || actual == NULL || strcmp(expected, actual) != 0) {
        char buf[512];
        snprintf(buf, sizeof(buf), "Expected \"%s\" Was \"%s\"%s%s",
                 expected ? expected : "(NULL)",
                 actual ? actual : "(NULL)",
                 msg ? " | " : "", msg ? msg : "");
        UnityFail(buf, line);
    }
}

void UnityAssertFloatWithin(float delta, float expected, float actual,
                            const char *msg, int line) {
    float diff = fabsf(expected - actual);
    if (!isfinite(expected) || !isfinite(actual) || diff > fabsf(delta)) {
        char buf[256];
        snprintf(buf, sizeof(buf), "Expected %.6f Was %.6f (delta %.6f, diff %.6f)%s%s",
                 expected, actual, fabsf(delta), diff,
                 msg ? " | " : "", msg ? msg : "");
        UnityFail(buf, line);
    }
}

void UnityAssertEqualFloatArray(const float *expected, const float *actual,
                                size_t num_elements, float delta, int line) {
    if (expected == NULL || actual == NULL) {
        UnityFail("NULL array passed to TEST_ASSERT_EQUAL_FLOAT_ARRAY", line);
    }
    for (size_t i = 0; i < num_elements; i++) {
        float diff = fabsf(expected[i] - actual[i]);
        if (!isfinite(expected[i]) || !isfinite(actual[i]) || diff > fabsf(delta)) {
            char buf[256];
            snprintf(buf, sizeof(buf),
                     "Float array mismatch at index %zu: Expected %.6f Was %.6f (delta %.6f)",
                     i, expected[i], actual[i], fabsf(delta));
            UnityFail(buf, line);
        }
    }
}
