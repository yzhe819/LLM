#include "unity.h"

enum {
    UNITY_ABORT_JMP_VALUE     = 1,
    UNITY_MESSAGE_BUFFER_SIZE = 256,
    UNITY_STRING_BUFFER_SIZE  = 512
};

UnityState Unity;

#if defined(__GNUC__) || defined(__clang__)
__attribute__((weak)) void setUp(void) {}
__attribute__((weak)) void tearDown(void) {}
#elif defined(UNITY_DEFINE_DEFAULT_HOOKS)
void setUp(void) {}
void tearDown(void) {}
#endif

static const char *unity_detail_prefix(const char *message) {
    return (message != NULL) ? " | " : "";
}

static const char *unity_detail_text(const char *message) {
    return (message != NULL) ? message : "";
}

static bool unity_floats_within_delta(float expected, float actual, float delta) {
    if (!isfinite(expected) || !isfinite(actual) || !isfinite(delta)) {
        return false;
    }
    return fabsf(expected - actual) <= fabsf(delta);
}

void UnityBegin(const char *filename) {
    memset(&Unity, 0, sizeof(Unity));
    Unity.test_file = filename;
    printf("\n=== Suite: %s ===\n", filename);
}

int UnityEnd(void) {
    printf("-----------------------\n%d Tests %d Failures %d Ignored\n%s\n",
           Unity.tests_run,
           Unity.tests_failed,
           Unity.tests_ignored,
           Unity.tests_failed == 0 ? "OK" : "FAIL");
    return Unity.tests_failed != 0;
}

void UnityDefaultTestRun(UnityTestFunction test_func, const char *func_name, int func_line) {
    Unity.current_test_name    = func_name;
    Unity.current_test_line    = func_line;
    Unity.current_test_failed  = 0;
    Unity.current_test_ignored = 0;
    Unity.tests_run++;

    if (setjmp(Unity.abort_frame) == 0) {
        setUp();
        test_func();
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

_Noreturn void UnityFail(const char *message, int line) {
    Unity.current_test_failed = 1;
    fprintf(stderr, "  [FAIL]   %s:%d:%s: %s\n",
            Unity.test_file, line, Unity.current_test_name,
            message ? message : "Assertion failed");
    longjmp(Unity.abort_frame, UNITY_ABORT_JMP_VALUE);
}

_Noreturn void UnityIgnore(const char *message, int line) {
    Unity.current_test_ignored = 1;
    printf("  [IGNORE] %s:%d:%s: %s\n",
           Unity.test_file, line, Unity.current_test_name,
           message ? message : "Test ignored");
    longjmp(Unity.abort_frame, UNITY_ABORT_JMP_VALUE);
}

void UnityAssertEqualInt(long long expected, long long actual,
                         const char *message, int line) {
    if (expected != actual) {
        char message_buf[UNITY_MESSAGE_BUFFER_SIZE];
        snprintf(message_buf, sizeof(message_buf), "Expected %lld Was %lld%s%s",
                 expected, actual, unity_detail_prefix(message), unity_detail_text(message));
        UnityFail(message_buf, line);
    }
}

void UnityAssertEqualUInt(unsigned long long expected, unsigned long long actual,
                          const char *message, int line) {
    if (expected != actual) {
        char message_buf[UNITY_MESSAGE_BUFFER_SIZE];
        snprintf(message_buf, sizeof(message_buf), "Expected %llu Was %llu%s%s",
                 expected, actual, unity_detail_prefix(message), unity_detail_text(message));
        UnityFail(message_buf, line);
    }
}

void UnityAssertEqualString(const char *expected, const char *actual,
                            const char *message, int line) {
    if (expected == NULL && actual == NULL) {
        return;
    }
    if (!expected || !actual || strcmp(expected, actual) != 0) {
        char message_buf[UNITY_STRING_BUFFER_SIZE];
        snprintf(message_buf, sizeof(message_buf), "Expected \"%s\" Was \"%s\"%s%s",
                 expected ? expected : "(NULL)",
                 actual ? actual : "(NULL)",
                 unity_detail_prefix(message), unity_detail_text(message));
        UnityFail(message_buf, line);
    }
}

void UnityAssertFloatWithin(float delta, float expected, float actual,
                            const char *message, int line) {
    if (!unity_floats_within_delta(expected, actual, delta)) {
        float diff = fabsf(expected - actual);
        char message_buf[UNITY_MESSAGE_BUFFER_SIZE];
        snprintf(message_buf, sizeof(message_buf),
                 "Expected %.6f Was %.6f (delta %.6f, diff %.6f)%s%s",
                 (double)expected, (double)actual, (double)fabsf(delta), (double)diff,
                 unity_detail_prefix(message), unity_detail_text(message));
        UnityFail(message_buf, line);
    }
}

void UnityAssertEqualFloatArray(const float *expected, const float *actual,
                                size_t count, float delta, int line) {
    if (!expected || !actual) {
        UnityFail("NULL array passed to TEST_ASSERT_EQUAL_FLOAT_ARRAY", line);
    }
    for (size_t idx = 0; idx < count; idx++) {
        if (!unity_floats_within_delta(expected[idx], actual[idx], delta)) {
            char message_buf[UNITY_MESSAGE_BUFFER_SIZE];
            snprintf(message_buf, sizeof(message_buf),
                     "Mismatch at [%zu]: Expected %.6f Was %.6f",
                     idx, (double)expected[idx], (double)actual[idx]);
            UnityFail(message_buf, line);
        }
    }
}
