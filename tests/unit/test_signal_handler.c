#include "unity.h"
#include "signal_handler.h"
#include "utils.h"

#include <signal.h>
#include <stdio.h>

/* Unit tests covering every function in src/core/signal_handler.c */

static const char *STOP_FILE = "build/test_sig_STOP";

void setUp(void) {
    remove(STOP_FILE);
    signal_handler_reset();
}

void tearDown(void) {
    remove(STOP_FILE);
    signal_handler_reset();
}

static void test_sigint_sets_graceful_stop_flag_and_reason(void) {
    signal_handler_install(NULL);
    TEST_ASSERT_EQUAL_INT(0, signal_stop_requested());
    TEST_ASSERT_EQUAL_STRING("none", signal_stop_reason());

    /* First SIGINT triggers graceful stop (does not exit process) */
    raise(SIGINT);
    TEST_ASSERT_EQUAL_INT(1, signal_stop_requested());
    TEST_ASSERT_EQUAL_STRING("SIGINT (Ctrl+C)", signal_stop_reason());

    /* Reset clears flag and reason cleanly */
    signal_handler_reset();
    TEST_ASSERT_EQUAL_INT(0, signal_stop_requested());
    TEST_ASSERT_EQUAL_STRING("none", signal_stop_reason());
}

static void test_sigterm_sets_graceful_stop_flag_and_reason(void) {
    signal_handler_install(NULL);
    raise(SIGTERM);
    TEST_ASSERT_EQUAL_INT(1, signal_stop_requested());
    TEST_ASSERT_EQUAL_STRING("SIGTERM", signal_stop_reason());
}

static void test_stop_file_triggers_and_cleans_up(void) {
    signal_handler_install(STOP_FILE);
    TEST_ASSERT_EQUAL_INT(0, signal_stop_requested());

    /* Creating the stop-file triggers graceful stop */
    FILE *fp = FOPEN_CHECK(STOP_FILE, "wb");
    fclose(fp);

    TEST_ASSERT_EQUAL_INT(1, signal_stop_requested());
    TEST_ASSERT_EQUAL_STRING("stop-file", signal_stop_reason());

    /* Cleanup removes the stop-file so a subsequent resume won't stop immediately */
    signal_cleanup_stop_file();
    TEST_ASSERT_EQUAL_INT(0, llm_file_exists(STOP_FILE));

    /* Reset also clears stop_file_path so an old path is no longer watched */
    signal_handler_reset();
    fp = FOPEN_CHECK(STOP_FILE, "wb");
    fclose(fp);
    TEST_ASSERT_EQUAL_INT(0, signal_stop_requested());
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_sigint_sets_graceful_stop_flag_and_reason);
    RUN_TEST(test_sigterm_sets_graceful_stop_flag_and_reason);
    RUN_TEST(test_stop_file_triggers_and_cleans_up);
    return UNITY_END();
}
