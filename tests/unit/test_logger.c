#include "unity.h"
#include "logger.h"

static const char *LOG_PATH = "build/test_metrics_log.csv";

void tearDown(void) {
    remove(LOG_PATH);
}

static void read_file_to_buf(const char *path, char *buf, size_t n) {
    FILE *fp = fopen(path, "r");
    TEST_ASSERT_NOT_NULL(fp);
    size_t got = fread(buf, 1, n - 1, fp);
    buf[got] = '\0';
    fclose(fp);
}

static void test_logger_write_resume_and_guards(void) {
    TrainLogger log;
    TEST_ASSERT_EQUAL_INT(-1, logger_init(NULL, LOG_PATH, 0));
    TEST_ASSERT_EQUAL_INT(0,  logger_init(&log, NULL, 0));
    TEST_ASSERT_EQUAL_INT(0,  logger_init(&log, "", 0));

    logger_log_step(&log, 1, 2.5f, -1.0f, 1e-4f, 0.5f, 10.0, 1000.0);
    logger_log_step(NULL, 1, 2.5f, -1.0f, 1e-4f, 0.5f, 10.0, 1000.0);
    logger_close(&log);
    logger_close(NULL);

    TEST_ASSERT_EQUAL_INT(0, logger_init(&log, LOG_PATH, 0));
    logger_log_step(&log, 1, 3.5f, 3.25f, 3e-4f,   1.25f, 12.5, 2048.0);
    logger_log_step(&log, 2, 3.1f, -1.0f, 2.9e-4f, 0.95f, 11.0, 2327.2);
    logger_close(&log);

    TEST_ASSERT_EQUAL_INT(0, logger_init(&log, LOG_PATH, 1));
    logger_log_step(&log, 3, 2.8f, 2.9f, 2.5e-4f, 0.80f, 10.2, 2500.0);
    logger_close(&log);

    char buf[1024];
    read_file_to_buf(LOG_PATH, buf, sizeof(buf));

    const char *hdr = "step,train_loss,val_loss,lr,grad_norm,ms,tok_per_sec\n";
    TEST_ASSERT_TRUE(strncmp(buf, hdr, strlen(hdr)) == 0);
    TEST_ASSERT_NULL(strstr(buf + strlen(hdr), "step,train_loss"));
    TEST_ASSERT_NOT_NULL(strstr(buf, "\n1,3.500000,3.250000,"));
    TEST_ASSERT_NOT_NULL(strstr(buf, "\n2,3.100000,,"));
    TEST_ASSERT_NOT_NULL(strstr(buf, "\n3,2.800000,2.900000,"));

    /* An empty file on resume still gets a fresh CSV header; a directory path fails. */
    FILE *fp = fopen(LOG_PATH, "wb");
    TEST_ASSERT_NOT_NULL(fp);
    fclose(fp);

    TEST_ASSERT_EQUAL_INT(0, logger_init(&log, LOG_PATH, 1));
    logger_close(&log);

    read_file_to_buf(LOG_PATH, buf, sizeof(buf));
    TEST_ASSERT_NOT_NULL(strstr(buf, "step,train_loss"));
    TEST_ASSERT_EQUAL_INT(-1, logger_init(&log, "build", 0));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_logger_write_resume_and_guards);
    return UNITY_END();
}
