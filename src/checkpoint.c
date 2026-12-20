#define _POSIX_C_SOURCE 200809L

#include "checkpoint.h"
#include "utils.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/*
 * Atomic Model & Training Checkpoint I/O
 *
 * Guarantees safe interruption at any time:
 *   Every save writes into "<path>.tmp", flushes to OS/disk (fflush + fsync),
 *   and atomically swaps into place via rename(). A crash or forced kill can
 *   never leave behind a half-written, corrupted checkpoint.
 */

/* Fixed-size metadata block stored immediately after the 256-int32 .ckpt header. */
typedef struct {
    float    last_loss;
    uint32_t reserved;
    uint64_t rng_state;
    uint64_t data_pos;
} CkptMeta;

static int atomic_finish(FILE *fp, const char *tmp_path, const char *final_path) {
    if (fflush(fp) != 0) {
        fprintf(stderr, "[ERROR] fflush failed for '%s': %s\n", tmp_path, strerror(errno));
        fclose(fp);
        remove(tmp_path);
        return -1;
    }
    if (fsync(fileno(fp)) != 0) {
        fprintf(stderr, "[WARN] fsync failed for '%s': %s\n", tmp_path, strerror(errno));
    }
    if (fclose(fp) != 0) {
        fprintf(stderr, "[ERROR] fclose failed for '%s': %s\n", tmp_path, strerror(errno));
        remove(tmp_path);
        return -1;
    }
    if (rename(tmp_path, final_path) != 0) {
        fprintf(stderr, "[ERROR] Atomic rename '%s' -> '%s' failed: %s\n",
                tmp_path, final_path, strerror(errno));
        remove(tmp_path);
        return -1;
    }
    return 0;
}

CheckpointFormat checkpoint_detect_format(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return CHECKPOINT_FORMAT_UNKNOWN;

    int32_t magic = 0;
    size_t n = fread(&magic, sizeof(int32_t), 1, fp);
    fclose(fp);
    if (n != 1) return CHECKPOINT_FORMAT_UNKNOWN;

    if (magic == LLMC_MODEL_MAGIC) return CHECKPOINT_FORMAT_LLMC_WEIGHTS;
    if (magic == LLM_CKPT_MAGIC)   return CHECKPOINT_FORMAT_FULL_CKPT;
    return CHECKPOINT_FORMAT_UNKNOWN;
}

int checkpoint_load_weights(GPT2 *model, const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "[ERROR] Could not open model weights '%s': %s\n", path, strerror(errno));
        return -1;
    }

    int32_t header[256];
    if (fread(header, sizeof(int32_t), 256, fp) != 256) {
        fprintf(stderr, "[ERROR] Truncated model header in '%s'.\n", path);
        fclose(fp);
        return -1;
    }

    if (header[0] != LLMC_MODEL_MAGIC) {
        fprintf(stderr, "[ERROR] Invalid magic in '%s' (got %d, expected %d).\n",
                path, header[0], LLMC_MODEL_MAGIC);
        fclose(fp);
        return -1;
    }

    int version = header[1];
    if (version != 1 && version != LLMC_MODEL_VERSION) {
        fprintf(stderr, "[ERROR] Unsupported llm.c model version %d in '%s' (supported: 1 or %d).\n",
                version, path, LLMC_MODEL_VERSION);
        fclose(fp);
        return -1;
    }

    GPT2Config cfg;
    cfg.max_seq_len       = header[2];
    cfg.vocab_size        = header[3];
    cfg.num_layers        = header[4];
    cfg.num_heads         = header[5];
    cfg.channels          = header[6];
    cfg.padded_vocab_size = (version == 3) ? header[7] : header[3];

    if (!gpt2_config_is_valid(&cfg)) {
        fprintf(stderr, "[ERROR] Corrupted model config in '%s'.\n", path);
        fclose(fp);
        return -1;
    }

    gpt2_alloc_empty(model, cfg);
    size_t read = fread(model->params_memory, sizeof(float), model->num_parameters, fp);
    fclose(fp);

    if (read != model->num_parameters) {
        fprintf(stderr, "[ERROR] Truncated weights in '%s' (read %zu / %zu floats).\n",
                path, read, model->num_parameters);
        gpt2_free(model);
        return -1;
    }

    return 0;
}

int checkpoint_save_weights(const GPT2 *model, const char *path) {
    if (!model || !model->params_memory || !path || path[0] == '\0') {
        return -1;
    }
    if (llm_ensure_parent_dir(path) != 0) {
        fprintf(stderr, "[ERROR] Failed to create parent directory for '%s'.\n", path);
        return -1;
    }

    char tmp_path[1040];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);

    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) {
        fprintf(stderr, "[ERROR] Failed to open '%s' for writing: %s\n",
                tmp_path, strerror(errno));
        return -1;
    }

    int32_t header[256];
    memset(header, 0, sizeof(header));
    header[0] = LLMC_MODEL_MAGIC;
    header[1] = LLMC_MODEL_VERSION;
    header[2] = model->config.max_seq_len;
    header[3] = model->config.vocab_size;
    header[4] = model->config.num_layers;
    header[5] = model->config.num_heads;
    header[6] = model->config.channels;
    header[7] = model->config.padded_vocab_size;

    if (fwrite(header, sizeof(int32_t), 256, fp) != 256 ||
        fwrite(model->params_memory, sizeof(float), model->num_parameters, fp) != model->num_parameters) {
        fprintf(stderr, "[ERROR] Write error while saving weights to '%s'.\n", tmp_path);
        fclose(fp);
        remove(tmp_path);
        return -1;
    }

    return atomic_finish(fp, tmp_path, path);
}

int checkpoint_save_training(const GPT2 *model, const TrainingState *state, const char *path) {
    if (!model || !model->params_memory || !state || !path || path[0] == '\0') {
        return -1;
    }
    if (llm_ensure_parent_dir(path) != 0) {
        fprintf(stderr, "[ERROR] Failed to create parent directory for '%s'.\n", path);
        return -1;
    }

    char tmp_path[1040];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);

    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) {
        fprintf(stderr, "[ERROR] Failed to open '%s' for writing: %s\n",
                tmp_path, strerror(errno));
        return -1;
    }

    int has_opt = (model->m_memory != NULL && model->v_memory != NULL) ? 1 : 0;

    int32_t header[256];
    memset(header, 0, sizeof(header));
    header[0] = LLM_CKPT_MAGIC;
    header[1] = LLM_CKPT_VERSION;
    header[2] = model->config.max_seq_len;
    header[3] = model->config.vocab_size;
    header[4] = model->config.num_layers;
    header[5] = model->config.num_heads;
    header[6] = model->config.channels;
    header[7] = model->config.padded_vocab_size;
    header[8] = state->step;
    header[9] = has_opt;

    CkptMeta meta;
    memset(&meta, 0, sizeof(meta));
    meta.last_loss = state->last_loss;
    meta.rng_state = state->rng_state;
    meta.data_pos  = state->data_pos;

    int ok = 1;
    if (fwrite(header, sizeof(int32_t), 256, fp) != 256) ok = 0;
    if (ok && fwrite(&meta, sizeof(CkptMeta), 1, fp) != 1) ok = 0;
    if (ok && fwrite(model->params_memory, sizeof(float), model->num_parameters, fp) != model->num_parameters) ok = 0;
    if (ok && has_opt) {
        if (fwrite(model->m_memory, sizeof(float), model->num_parameters, fp) != model->num_parameters) ok = 0;
        if (ok && fwrite(model->v_memory, sizeof(float), model->num_parameters, fp) != model->num_parameters) ok = 0;
    }

    if (!ok) {
        fprintf(stderr, "[ERROR] Write error while saving training checkpoint to '%s'.\n", tmp_path);
        fclose(fp);
        remove(tmp_path);
        return -1;
    }

    return atomic_finish(fp, tmp_path, path);
}

int checkpoint_load_training(GPT2 *model, TrainingState *state, const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "[ERROR] Could not open checkpoint '%s': %s\n", path, strerror(errno));
        return -1;
    }

    int32_t header[256];
    if (fread(header, sizeof(int32_t), 256, fp) != 256) {
        fprintf(stderr, "[ERROR] Truncated checkpoint header in '%s'.\n", path);
        fclose(fp);
        return -1;
    }

    if (header[0] != LLM_CKPT_MAGIC || header[1] != LLM_CKPT_VERSION) {
        fprintf(stderr, "[ERROR] Invalid training checkpoint '%s' (magic=%d, version=%d).\n",
                path, header[0], header[1]);
        fclose(fp);
        return -1;
    }

    GPT2Config cfg;
    cfg.max_seq_len       = header[2];
    cfg.vocab_size        = header[3];
    cfg.num_layers        = header[4];
    cfg.num_heads         = header[5];
    cfg.channels          = header[6];
    cfg.padded_vocab_size = header[7];

    int step    = header[8];
    int has_opt = header[9];

    CkptMeta meta;
    if (fread(&meta, sizeof(CkptMeta), 1, fp) != 1) {
        fprintf(stderr, "[ERROR] Truncated metadata in '%s'.\n", path);
        fclose(fp);
        return -1;
    }

    gpt2_alloc_empty(model, cfg);
    if (fread(model->params_memory, sizeof(float), model->num_parameters, fp) != model->num_parameters) {
        fprintf(stderr, "[ERROR] Truncated weights in '%s'.\n", path);
        fclose(fp);
        gpt2_free(model);
        return -1;
    }

    if (has_opt) {
        gpt2_ensure_optimizer_state(model);
        if (fread(model->m_memory, sizeof(float), model->num_parameters, fp) != model->num_parameters ||
            fread(model->v_memory, sizeof(float), model->num_parameters, fp) != model->num_parameters) {
            fprintf(stderr, "[ERROR] Truncated optimizer state in '%s'.\n", path);
            fclose(fp);
            gpt2_free(model);
            return -1;
        }
    }

    fclose(fp);

    if (state) {
        state->step      = step;
        state->last_loss = meta.last_loss;
        state->rng_state = meta.rng_state;
        state->data_pos  = meta.data_pos;
    }
    return 0;
}

int checkpoint_load_auto(GPT2 *model, TrainingState *state,
                         const char *path, CheckpointFormat *out_format) {
    CheckpointFormat fmt = checkpoint_detect_format(path);
    if (out_format) *out_format = fmt;

    if (fmt == CHECKPOINT_FORMAT_LLMC_WEIGHTS) {
        if (state) memset(state, 0, sizeof(TrainingState));
        return checkpoint_load_weights(model, path);
    }
    if (fmt == CHECKPOINT_FORMAT_FULL_CKPT) {
        return checkpoint_load_training(model, state, path);
    }

    fprintf(stderr, "[ERROR] Unknown or unreadable model/checkpoint format: '%s'\n", path);
    return -1;
}

int checkpoint_inspect(const char *path) {
    CheckpointFormat fmt = checkpoint_detect_format(path);
    if (fmt == CHECKPOINT_FORMAT_UNKNOWN) {
        fprintf(stderr, "[ERROR] '%s' is not a recognized llm.c (.bin) or resumable (.ckpt) file.\n",
                path);
        return -1;
    }

    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;

    int32_t header[256];
    if (fread(header, sizeof(int32_t), 256, fp) != 256) {
        fclose(fp);
        return -1;
    }

    GPT2Config cfg;
    cfg.max_seq_len       = header[2];
    cfg.vocab_size        = header[3];
    cfg.num_layers        = header[4];
    cfg.num_heads         = header[5];
    cfg.channels          = header[6];
    cfg.padded_vocab_size = (fmt == CHECKPOINT_FORMAT_LLMC_WEIGHTS && header[1] == 1)
                          ? header[3] : header[7];

    size_t param_sizes[NUM_PARAMETER_TENSORS];
    size_t total_params = tensor_fill_param_sizes(param_sizes, cfg);

    printf("File Inspection: %s\n", path);
    printf("  Format            : %s (magic=%d, version=%d)\n",
           (fmt == CHECKPOINT_FORMAT_LLMC_WEIGHTS)
               ? "llm.c Weights (.bin)"
               : "Full Resumable Training Checkpoint (.ckpt)",
           header[0], header[1]);
    printf("  max_seq_len       : %d\n", cfg.max_seq_len);
    printf("  vocab_size        : %d (padded: %d)\n", cfg.vocab_size, cfg.padded_vocab_size);
    printf("  num_layers        : %d\n", cfg.num_layers);
    printf("  num_heads         : %d\n", cfg.num_heads);
    printf("  channels          : %d\n", cfg.channels);
    printf("  parameters        : %zu (%.2f MB weights)\n",
           total_params, (double)(total_params * sizeof(float)) / (1024.0 * 1024.0));

    if (fmt == CHECKPOINT_FORMAT_FULL_CKPT) {
        CkptMeta meta;
        if (fread(&meta, sizeof(CkptMeta), 1, fp) == 1) {
            printf("  completed_steps   : %d\n", header[8]);
            printf("  optimizer_state   : %s\n", header[9] ? "included (AdamW m & v)" : "not included");
            printf("  last_loss         : %.6f\n", meta.last_loss);
            printf("  dataset_cursor    : %llu tokens\n", (unsigned long long)meta.data_pos);
            printf("  rng_state         : %llu\n", (unsigned long long)meta.rng_state);
        }
    }

    fclose(fp);
    return 0;
}
