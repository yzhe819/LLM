#include "logger.h"
#include "utils.h"

#include <string.h>

/*
 * Structured CSV Training Metrics Logger
 */

static int file_has_content(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;
    int ch = fgetc(fp);
    fclose(fp);
    return ch != EOF;
}

int logger_init(TrainLogger *logger, const char *path, int append_if_exists) {
    if (!logger) return -1;
    logger->fp = NULL;
    if (!path || path[0] == '\0') return 0;

    if (llm_ensure_parent_dir(path) != 0) {
        fprintf(stderr, "[ERROR] Could not create parent directory for log '%s'.\n", path);
        return -1;
    }

    int append = append_if_exists && file_has_content(path);
    logger->fp = fopen(path, append ? "a" : "w");
    if (!logger->fp) {
        fprintf(stderr, "[ERROR] Could not open log file '%s'.\n", path);
        return -1;
    }

    if (!append) {
        fprintf(logger->fp, "step,train_loss,val_loss,lr,grad_norm,ms,tok_per_sec\n");
        fflush(logger->fp);
    }
    return 0;
}

void logger_log_step(TrainLogger *logger, int step, float train_loss, float val_loss,
                     float lr, float grad_norm, double step_ms, double tok_per_sec) {
    if (!logger || !logger->fp) return;
    if (val_loss >= 0.0f) {
        fprintf(logger->fp, "%d,%.6f,%.6f,%.6e,%.4f,%.2f,%.1f\n",
                step, (double)train_loss, (double)val_loss,
                (double)lr, (double)grad_norm, step_ms, tok_per_sec);
    } else {
        fprintf(logger->fp, "%d,%.6f,,%.6e,%.4f,%.2f,%.1f\n",
                step, (double)train_loss,
                (double)lr, (double)grad_norm, step_ms, tok_per_sec);
    }
    fflush(logger->fp);
}

void logger_close(TrainLogger *logger) {
    if (!logger) return;
    if (logger->fp) {
        fclose(logger->fp);
        logger->fp = NULL;
    }
}
