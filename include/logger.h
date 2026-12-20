#ifndef LLM_LOGGER_H
#define LLM_LOGGER_H

#include <stdio.h>

/* CSV training metrics logger (resume-safe without duplicate headers). */
typedef struct {
    FILE *fp;
} TrainLogger;

int  logger_init(TrainLogger *logger, const char *path, int append_if_exists);
void logger_log_step(TrainLogger *logger, int step, float train_loss, float val_loss,
                     float lr, float grad_norm, double step_ms, double tok_per_sec);
void logger_close(TrainLogger *logger);

#endif /* LLM_LOGGER_H */
