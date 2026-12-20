#include "unity.h"
#include "signal_handler.h"
#include "test_helpers.h"
#include "utils.h"

#include <signal.h>

static const char *STOP_FILE_PATH = "build/test_sig_STOP";

void setUp(void) {
    test_ensure_build_dir();
    remove(STOP_FILE_PATH);
    signal_handler_reset();
}

void tearDown(void) {
    remove(STOP_FILE_PATH);
    signal_handler_reset();
}

static void test_signal_handler_captures_sigint_and_sigterm(void) {
    signal_handler_install(NULL);
    TEST_ASSERT_FALSE(signal_stop_requested());
    TEST_ASSERT_EQUAL_STRING("none", signal_stop_reason());

    raise(SIGINT);
    TEST_ASSERT_TRUE(signal_stop_requested());
    TEST_ASSERT_EQUAL_STRING("SIGINT (Ctrl+C)", signal_stop_reason());

    signal_handler_install(NULL);
    TEST_ASSERT_FALSE(signal_stop_requested());
    raise(SIGTERM);
    TEST_ASSERT_TRUE(signal_stop_requested());
    TEST_ASSERT_EQUAL_STRING("SIGTERM", signal_stop_reason());
}

static void test_signal_handler_detects_and_cleans_up_stop_file(void) {
    signal_handler_install(STOP_FILE_PATH);
    TEST_ASSERT_FALSE(signal_stop_requested());

    FILE *stop_file = FOPEN_CHECK(STOP_FILE_PATH, "wb");
    fclose(stop_file);
    TEST_ASSERT_TRUE(signal_stop_requested());
    TEST_ASSERT_EQUAL_STRING("stop-file", signal_stop_reason());

    signal_cleanup_stop_file();
    TEST_ASSERT_FALSE(llm_file_exists(STOP_FILE_PATH));

    signal_handler_reset();
    stop_file = FOPEN_CHECK(STOP_FILE_PATH, "wb");
    fclose(stop_file);
    TEST_ASSERT_FALSE(signal_stop_requested());
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_signal_handler_captures_sigint_and_sigterm);
    RUN_TEST(test_signal_handler_detects_and_cleans_up_stop_file);
    return UNITY_END();
}
