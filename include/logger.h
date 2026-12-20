#ifndef LLM_LOGGER_H
#define LLM_LOGGER_H

#include <stdbool.h>
#include <stdio.h>
#include "constants.h"

/* CSV training metrics logger (resume-safe without duplicate headers). */
typedef struct {
    FILE *file;
} TrainLogger;

LlmStatus logger_init(TrainLogger *logger, const char *path, bool append_if_exists);
void      logger_log_step(TrainLogger *logger, int step, float train_loss, float val_loss,
                          float learning_rate, float grad_norm,
                          double step_duration_ms, double tokens_per_sec);
void      logger_close(TrainLogger *logger);

#endif /* LLM_LOGGER_H */
