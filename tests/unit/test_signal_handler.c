#include "unity.h"
#include "signal_handler.h"
#include "utils.h"

#include <signal.h>

static const char *STOP_FILE = "build/test_sig_STOP";

void setUp(void) {
    remove(STOP_FILE);
    signal_handler_reset();
}

void tearDown(void) {
    remove(STOP_FILE);
    signal_handler_reset();
}

static void test_signals_and_stop_file(void) {
    signal_handler_install(NULL);
    TEST_ASSERT_EQUAL_INT(0, signal_stop_requested());
    TEST_ASSERT_EQUAL_STRING("none", signal_stop_reason());

    raise(SIGINT);
    TEST_ASSERT_EQUAL_INT(1, signal_stop_requested());
    TEST_ASSERT_EQUAL_STRING("SIGINT (Ctrl+C)", signal_stop_reason());

    signal_handler_install(NULL);
    raise(SIGTERM);
    TEST_ASSERT_EQUAL_INT(1, signal_stop_requested());
    TEST_ASSERT_EQUAL_STRING("SIGTERM", signal_stop_reason());

    signal_handler_install(STOP_FILE);
    FILE *fp = FOPEN_CHECK(STOP_FILE, "wb");
    fclose(fp);
    TEST_ASSERT_EQUAL_INT(1, signal_stop_requested());
    TEST_ASSERT_EQUAL_STRING("stop-file", signal_stop_reason());

    signal_cleanup_stop_file();
    TEST_ASSERT_EQUAL_INT(0, llm_file_exists(STOP_FILE));

    signal_handler_reset();
    fp = FOPEN_CHECK(STOP_FILE, "wb");
    fclose(fp);
    TEST_ASSERT_EQUAL_INT(0, signal_stop_requested());
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_signals_and_stop_file);
    return UNITY_END();
}
