#include "unity.h"
#include "logger.h"
#include "test_helpers.h"

enum {
    LOG_READ_BUFFER_SIZE = 1024,
    LOG_STEP_ONE         = 1,
    LOG_STEP_TWO         = 2,
    LOG_STEP_THREE       = 3
};

static const float  STEP_ONE_TRAIN_LOSS   = 3.5f;
static const float  STEP_ONE_VAL_LOSS     = 3.25f;
static const float  STEP_ONE_LR           = 3e-4f;
static const float  STEP_ONE_GRAD_NORM    = 1.25f;
static const double STEP_ONE_MS           = 12.5;
static const double STEP_ONE_TOK_SEC      = 2048.0;

static const float  STEP_TWO_TRAIN_LOSS   = 3.1f;
static const float  STEP_TWO_LR           = 2.9e-4f;
static const float  STEP_TWO_GRAD_NORM    = 0.95f;
static const double STEP_TWO_MS           = 11.0;
static const double STEP_TWO_TOK_SEC      = 2327.2;

static const float  STEP_THREE_TRAIN_LOSS = 2.8f;
static const float  STEP_THREE_VAL_LOSS   = 2.9f;
static const float  STEP_THREE_LR         = 2.5e-4f;
static const float  STEP_THREE_GRAD_NORM  = 0.80f;
static const double STEP_THREE_MS         = 10.2;
static const double STEP_THREE_TOK_SEC    = 2500.0;

static const char *METRICS_CSV_PATH = "build/test_metrics_log.csv";
static const char *EXPECTED_CSV_HDR = "step,train_loss,val_loss,lr,grad_norm,ms,tok_per_sec\n";

void setUp(void) {
    test_ensure_build_dir();
}

void tearDown(void) {
    remove(METRICS_CSV_PATH);
}

static void test_logger_writes_csv_rows_and_appends_on_resume_without_duplicate_header(void) {
    TrainLogger logger = {0};
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, logger_init(&logger, METRICS_CSV_PATH, false));
    logger_log_step(&logger, LOG_STEP_ONE, STEP_ONE_TRAIN_LOSS, STEP_ONE_VAL_LOSS,
                    STEP_ONE_LR, STEP_ONE_GRAD_NORM, STEP_ONE_MS, STEP_ONE_TOK_SEC);
    logger_log_step(&logger, LOG_STEP_TWO, STEP_TWO_TRAIN_LOSS, LLM_LOSS_NONE,
                    STEP_TWO_LR, STEP_TWO_GRAD_NORM, STEP_TWO_MS, STEP_TWO_TOK_SEC);
    logger_close(&logger);

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, logger_init(&logger, METRICS_CSV_PATH, true));
    logger_log_step(&logger, LOG_STEP_THREE, STEP_THREE_TRAIN_LOSS, STEP_THREE_VAL_LOSS,
                    STEP_THREE_LR, STEP_THREE_GRAD_NORM, STEP_THREE_MS, STEP_THREE_TOK_SEC);
    logger_close(&logger);

    char csv_text[LOG_READ_BUFFER_SIZE] = {0};
    test_read_file_to_buffer(METRICS_CSV_PATH, csv_text, sizeof(csv_text));

    size_t hdr_len = strlen(EXPECTED_CSV_HDR);
    TEST_ASSERT_TRUE(strncmp(csv_text, EXPECTED_CSV_HDR, hdr_len) == 0);
    TEST_ASSERT_NULL(strstr(csv_text + hdr_len, "step,train_loss"));
    TEST_ASSERT_NOT_NULL(strstr(csv_text, "\n1,3.500000,3.250000,"));
    TEST_ASSERT_NOT_NULL(strstr(csv_text, "\n2,3.100000,,"));
    TEST_ASSERT_NOT_NULL(strstr(csv_text, "\n3,2.800000,2.900000,"));
}

static void test_logger_null_noop_empty_resume_header_and_directory_error(void) {
    TrainLogger logger = {0};
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, logger_init(NULL, METRICS_CSV_PATH, false));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, logger_init(&logger, NULL, false));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, logger_init(&logger, "", false));

    logger_log_step(&logger, LOG_STEP_ONE, STEP_ONE_TRAIN_LOSS, LLM_LOSS_NONE,
                    STEP_ONE_LR, STEP_ONE_GRAD_NORM, STEP_ONE_MS, STEP_ONE_TOK_SEC);
    logger_log_step(NULL, LOG_STEP_ONE, STEP_ONE_TRAIN_LOSS, LLM_LOSS_NONE,
                    STEP_ONE_LR, STEP_ONE_GRAD_NORM, STEP_ONE_MS, STEP_ONE_TOK_SEC);
    logger_close(&logger);
    logger_close(NULL);

    FILE *empty_file = FOPEN_CHECK(METRICS_CSV_PATH, "wb");
    fclose(empty_file);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, logger_init(&logger, METRICS_CSV_PATH, true));
    logger_close(&logger);

    char csv_text[LOG_READ_BUFFER_SIZE] = {0};
    test_read_file_to_buffer(METRICS_CSV_PATH, csv_text, sizeof(csv_text));
    TEST_ASSERT_NOT_NULL(strstr(csv_text, "step,train_loss"));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, logger_init(&logger, "build", false));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_logger_writes_csv_rows_and_appends_on_resume_without_duplicate_header);
    RUN_TEST(test_logger_null_noop_empty_resume_header_and_directory_error);
    return UNITY_END();
}
