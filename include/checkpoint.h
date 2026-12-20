#ifndef LLM_CHECKPOINT_H
#define LLM_CHECKPOINT_H

#include <stdint.h>
#include "constants.h"
#include "model.h"

/* Atomic model weights (.bin) and resumable training checkpoint (.ckpt) I/O. */
typedef struct {
    int      step;
    float    last_loss;
    uint64_t rng_state;
    uint64_t dataset_cursor;
} TrainingState;

typedef enum {
    CHECKPOINT_FORMAT_UNKNOWN      = 0,
    CHECKPOINT_FORMAT_LLMC_WEIGHTS = 1,
    CHECKPOINT_FORMAT_TRAINING     = 2
} CheckpointFormat;

CheckpointFormat checkpoint_detect_format(const char *path);
LlmStatus        checkpoint_load_weights(GPT2 *model, const char *path);
LlmStatus        checkpoint_save_weights(const GPT2 *model, const char *path);
LlmStatus        checkpoint_save_training(const GPT2 *model, const TrainingState *state,
                                          const char *path);
LlmStatus        checkpoint_load_training(GPT2 *model, TrainingState *state,
                                          const char *path);
LlmStatus        checkpoint_load_auto(GPT2 *model, TrainingState *state,
                                      const char *path, CheckpointFormat *out_format);
LlmStatus        checkpoint_inspect(const char *path);

#endif /* LLM_CHECKPOINT_H */
