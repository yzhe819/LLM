#include "logger.h"
#include "utils.h"

/* Structured CSV training metrics logger (resume-safe without duplicate headers). */

#define LLM_CSV_LOSS_FIELD_LEN 64

static const char *const LLM_CSV_METRICS_HEADER =
    "step,train_loss,val_loss,lr,grad_norm,ms,tok_per_sec";

static bool log_file_has_content(const char *path) {
    FILE *existing_file = fopen(path, "rb");
    if (!existing_file) return false;

    int first_byte = fgetc(existing_file);
    fclose(existing_file);
    return first_byte != EOF;
}

LlmStatus logger_init(TrainLogger *logger, const char *path, bool append_if_exists) {
    if (!logger) return LLM_STATUS_ERROR;
    logger->file = NULL;
    if (!path || !path[0]) return LLM_STATUS_OK;
    if (llm_ensure_parent_dir(path) != LLM_STATUS_OK) return LLM_STATUS_ERROR;

    bool should_append = append_if_exists && log_file_has_content(path);
    logger->file = fopen(path, should_append ? "a" : "w");
    if (!logger->file) {
        fprintf(stderr, "[ERROR] Could not open log file '%s'.\n", path);
        return LLM_STATUS_ERROR;
    }

    if (!should_append) {
        fprintf(logger->file, "%s\n", LLM_CSV_METRICS_HEADER);
        fflush(logger->file);
    }
    return LLM_STATUS_OK;
}

void logger_log_step(TrainLogger *logger, int step, float train_loss, float val_loss,
                     float learning_rate, float grad_norm,
                     double step_duration_ms, double tokens_per_sec) {
    if (!logger || !logger->file) return;

    char val_loss_field[LLM_CSV_LOSS_FIELD_LEN] = "";
    if (llm_loss_is_valid(val_loss)) {
        snprintf(val_loss_field, sizeof(val_loss_field), "%.6f", (double)val_loss);
    }

    fprintf(logger->file, "%d,%.6f,%s,%.6e,%.4f,%.2f,%.1f\n",
            step,
            (double)train_loss,
            val_loss_field,
            (double)learning_rate,
            (double)grad_norm,
            step_duration_ms,
            tokens_per_sec);
    fflush(logger->file);
}

void logger_close(TrainLogger *logger) {
    if (!logger || !logger->file) return;
    fclose(logger->file);
    logger->file = NULL;
}
