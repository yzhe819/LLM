#include "unity.h"

UnityState Unity;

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
    printf("-----------------------\n%d Tests %d Failures %d Ignored\n%s\n",
           Unity.tests_run,
           Unity.tests_failed,
           Unity.tests_ignored,
           Unity.tests_failed == 0 ? "OK" : "FAIL");
    return Unity.tests_failed != 0;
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

void UnityAssertEqualInt(long long exp, long long act, const char *msg, int line) {
    if (exp != act) {
        char buf[256];
        snprintf(buf, sizeof(buf), "Expected %lld Was %lld%s%s",
                 exp, act, msg ? " | " : "", msg ? msg : "");
        UnityFail(buf, line);
    }
}

void UnityAssertEqualUInt(unsigned long long exp, unsigned long long act,
                          const char *msg, int line) {
    if (exp != act) {
        char buf[256];
        snprintf(buf, sizeof(buf), "Expected %llu Was %llu%s%s",
                 exp, act, msg ? " | " : "", msg ? msg : "");
        UnityFail(buf, line);
    }
}

void UnityAssertEqualString(const char *exp, const char *act, const char *msg, int line) {
    if (exp == NULL && act == NULL) return;
    if (!exp || !act || strcmp(exp, act) != 0) {
        char buf[512];
        snprintf(buf, sizeof(buf), "Expected \"%s\" Was \"%s\"%s%s",
                 exp ? exp : "(NULL)", act ? act : "(NULL)",
                 msg ? " | " : "", msg ? msg : "");
        UnityFail(buf, line);
    }
}

void UnityAssertFloatWithin(float delta, float exp, float act, const char *msg, int line) {
    float diff = fabsf(exp - act);
    if (!isfinite(exp) || !isfinite(act) || diff > fabsf(delta)) {
        char buf[256];
        snprintf(buf, sizeof(buf), "Expected %.6f Was %.6f (delta %.6f, diff %.6f)%s%s",
                 (double)exp, (double)act, (double)fabsf(delta), (double)diff,
                 msg ? " | " : "", msg ? msg : "");
        UnityFail(buf, line);
    }
}

void UnityAssertEqualFloatArray(const float *exp, const float *act,
                                size_t n, float delta, int line) {
    if (!exp || !act) {
        UnityFail("NULL array passed to TEST_ASSERT_EQUAL_FLOAT_ARRAY", line);
    }
    for (size_t i = 0; i < n; i++) {
        float diff = fabsf(exp[i] - act[i]);
        if (!isfinite(exp[i]) || !isfinite(act[i]) || diff > fabsf(delta)) {
            char buf[256];
            snprintf(buf, sizeof(buf), "Mismatch at [%zu]: Expected %.6f Was %.6f",
                     i, (double)exp[i], (double)act[i]);
            UnityFail(buf, line);
        }
    }
}
