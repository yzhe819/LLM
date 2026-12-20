#include "unity.h"
#include "logger.h"

#include <stdio.h>
#include <string.h>

/* Unit tests covering every function in src/train/logger.c */

static const char *LOG_PATH = "build/test_metrics_log.csv";

void tearDown(void) {
    remove(LOG_PATH);
}

static void read_entire_file(const char *path, char *buf, size_t buf_size) {
    FILE *fp = fopen(path, "r");
    TEST_ASSERT_NOT_NULL(fp);
    size_t n = fread(buf, 1, buf_size - 1, fp);
    buf[n] = '\0';
    fclose(fp);
}

static void test_logger_disabled_and_null_guards(void) {
    TrainLogger logger;
    TEST_ASSERT_EQUAL_INT(-1, logger_init(NULL, LOG_PATH, 0));
    TEST_ASSERT_EQUAL_INT(0,  logger_init(&logger, NULL, 0));
    TEST_ASSERT_NULL(logger.fp);
    TEST_ASSERT_EQUAL_INT(0,  logger_init(&logger, "", 0));
    TEST_ASSERT_NULL(logger.fp);

    /* Logging/closing when disabled or NULL must be safe no-ops */
    logger_log_step(&logger, 1, 2.5f, -1.0f, 1e-4f, 0.5f, 10.0, 1000.0);
    logger_log_step(NULL, 1, 2.5f, -1.0f, 1e-4f, 0.5f, 10.0, 1000.0);
    logger_close(&logger);
    logger_close(NULL);
}

static void test_logger_write_and_resume_append(void) {
    TrainLogger logger;
    TEST_ASSERT_EQUAL_INT(0, logger_init(&logger, LOG_PATH, 0));
    logger_log_step(&logger, 1, 3.5f, 3.25f, 3e-4f, 1.25f, 12.5, 2048.0);
    logger_log_step(&logger, 2, 3.1f, -1.0f, 2.9e-4f, 0.95f, 11.0, 2327.2);
    logger_close(&logger);

    /* Reopen with append_if_exists=1 -> must append row 3 without duplicating header */
    TEST_ASSERT_EQUAL_INT(0, logger_init(&logger, LOG_PATH, 1));
    logger_log_step(&logger, 3, 2.8f, 2.9f, 2.5e-4f, 0.80f, 10.2, 2500.0);
    logger_close(&logger);

    char content[1024];
    read_entire_file(LOG_PATH, content, sizeof(content));

    /* Header appears exactly once, followed by 3 rows */
    const char *hdr = "step,train_loss,val_loss,lr,grad_norm,ms,tok_per_sec\n";
    TEST_ASSERT_TRUE(strncmp(content, hdr, strlen(hdr)) == 0);
    TEST_ASSERT_NULL(strstr(content + strlen(hdr), "step,train_loss"));
    TEST_ASSERT_NOT_NULL(strstr(content, "\n1,3.500000,3.250000,"));
    TEST_ASSERT_NOT_NULL(strstr(content, "\n2,3.100000,,"));
    TEST_ASSERT_NOT_NULL(strstr(content, "\n3,2.800000,2.900000,"));
}

static void test_logger_empty_file_and_invalid_path(void) {
    /* Empty file on resume still writes header */
    FILE *fp = fopen(LOG_PATH, "wb");
    TEST_ASSERT_NOT_NULL(fp);
    fclose(fp);

    TrainLogger logger;
    TEST_ASSERT_EQUAL_INT(0, logger_init(&logger, LOG_PATH, 1));
    logger_close(&logger);

    char content[256];
    read_entire_file(LOG_PATH, content, sizeof(content));
    TEST_ASSERT_NOT_NULL(strstr(content, "step,train_loss,val_loss"));

    /* Directory path cannot be opened as a file */
    TEST_ASSERT_EQUAL_INT(-1, logger_init(&logger, "build", 0));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_logger_disabled_and_null_guards);
    RUN_TEST(test_logger_write_and_resume_append);
    RUN_TEST(test_logger_empty_file_and_invalid_path);
    return UNITY_END();
}
