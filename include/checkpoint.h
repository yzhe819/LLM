#ifndef LLM_CHECKPOINT_H
#define LLM_CHECKPOINT_H

#include <stddef.h>
#include <stdint.h>
#include "config.h"
#include "constants.h"
#include "model.h"

/*
 * Checkpoint & Model Import/Export subsystem.
 * Binary format magic & version constants are defined in include/constants.h.
 */

typedef struct {
    int      step;              /* Completed optimization steps (0-based)       */
    float    last_loss;         /* Most recent training loss                    */
    uint64_t rng_state;         /* PRNG state for reproducible continuation     */
    uint64_t data_pos;          /* Token cursor inside training dataset         */
} TrainingState;

typedef enum {
    CHECKPOINT_FORMAT_UNKNOWN = 0,
    CHECKPOINT_FORMAT_LLMC_WEIGHTS = 1, /* Pure weights (.bin, magic 20240326)  */
    CHECKPOINT_FORMAT_FULL_CKPT    = 2  /* Full resumable (.ckpt, 20240327)     */
} CheckpointFormat;

/* Inspect a file's magic number to determine its format. */
CheckpointFormat checkpoint_detect_format(const char *path);

/* Load pure weights from a karpathy/llm.c v3 .bin file (imported or online model). */
int checkpoint_load_weights(GPT2 *model, const char *path);

/* Save pure weights in karpathy/llm.c v3 .bin format (atomic write). */
int checkpoint_save_weights(const GPT2 *model, const char *path);

/* Save full resumable training checkpoint: weights + AdamW + cursor (atomic write). */
int checkpoint_save_training(const GPT2 *model, const TrainingState *state, const char *path);

/* Load full resumable training checkpoint: weights + AdamW + cursor. */
int checkpoint_load_training(GPT2 *model, TrainingState *state, const char *path);

/*
 * Smart loader: automatically detects whether `path` is a pure weights `.bin`
 * or a full resumable `.ckpt`, loads the model, and populates `state` if full.
 * Sets `*out_format` to indicate which format was loaded.
 */
int checkpoint_load_auto(GPT2 *model, TrainingState *state,
                         const char *path, CheckpointFormat *out_format);

/* Print detailed metadata about any .bin or .ckpt file without training. */
int checkpoint_inspect(const char *path);

#endif /* LLM_CHECKPOINT_H */
