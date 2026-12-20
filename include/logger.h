#ifndef LLM_LOGGER_H
#define LLM_LOGGER_H

#include <stdio.h>

/*
 * Lightweight CSV training metrics logger.
 * Writes one flushed row per step so loss curves can be plotted live or after
 * resuming across checkpoints without duplicate headers.
 */

typedef struct {
    FILE *fp;
} TrainLogger;

/* Open `path` for CSV logging (no-op if path is NULL/empty). Returns 0 on success. */
int  logger_init(TrainLogger *logger, const char *path, int append_if_exists);

/* Append one step row (pass val_loss < 0.0f on steps without validation). */
void logger_log_step(TrainLogger *logger, int step, float train_loss, float val_loss,
                     float lr, float grad_norm, double step_ms, double tok_per_sec);

/* Close the log file and reset `logger`. */
void logger_close(TrainLogger *logger);

#endif /* LLM_LOGGER_H */
