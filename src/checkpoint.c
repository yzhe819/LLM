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
 * Every save writes to "<path>.tmp", flushes (fflush + fsync), and atomically
 * swaps via rename(). All format constants & header indices live in constants.h.
 */

typedef struct {
    float    last_loss;
    uint32_t reserved;
    uint64_t rng_state;
    uint64_t data_pos;
} CkptMeta;

_Static_assert(sizeof(CkptMeta) == LLM_CKPT_META_BYTES, "CkptMeta ABI layout changed");

static GPT2Config config_from_header(const int32_t h[LLM_HEADER_INTS], int padded_available) {
    GPT2Config cfg = {
        .max_seq_len       = h[HDR_MAX_SEQ_LEN],
        .vocab_size        = h[HDR_VOCAB_SIZE],
        .padded_vocab_size = padded_available ? h[HDR_PADDED_VOCAB] : h[HDR_VOCAB_SIZE],
        .num_layers        = h[HDR_NUM_LAYERS],
        .num_heads         = h[HDR_NUM_HEADS],
        .channels          = h[HDR_CHANNELS]
    };
    return cfg;
}

static void config_to_header(int32_t h[LLM_HEADER_INTS], int32_t magic, int32_t version,
                             GPT2Config cfg) {
    memset(h, 0, LLM_HEADER_INTS * sizeof(int32_t));
    h[HDR_MAGIC]        = magic;
    h[HDR_VERSION]      = version;
    h[HDR_MAX_SEQ_LEN]  = cfg.max_seq_len;
    h[HDR_VOCAB_SIZE]   = cfg.vocab_size;
    h[HDR_NUM_LAYERS]   = cfg.num_layers;
    h[HDR_NUM_HEADS]    = cfg.num_heads;
    h[HDR_CHANNELS]     = cfg.channels;
    h[HDR_PADDED_VOCAB] = cfg.padded_vocab_size;
}

static FILE *open_read_header(const char *path, int32_t header[LLM_HEADER_INTS]) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "[ERROR] Could not open '%s': %s\n", path, strerror(errno));
        return NULL;
    }
    if (fread(header, sizeof(int32_t), LLM_HEADER_INTS, fp) != LLM_HEADER_INTS) {
        fprintf(stderr, "[ERROR] Truncated header in '%s'.\n", path);
        fclose(fp);
        return NULL;
    }
    return fp;
}

static FILE *atomic_open(const char *path, char tmp_path[LLM_MAX_TMP_PATH_LEN]) {
    if (!path || path[0] == '\0') return NULL;
    if (llm_ensure_parent_dir(path) != 0) {
        fprintf(stderr, "[ERROR] Failed to create parent directory for '%s'.\n", path);
        return NULL;
    }
    snprintf(tmp_path, LLM_MAX_TMP_PATH_LEN, "%s.tmp", path);
    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) {
        fprintf(stderr, "[ERROR] Failed to open '%s' for writing: %s\n",
                tmp_path, strerror(errno));
    }
    return fp;
}

static int atomic_finish(FILE *fp, const char *tmp_path, const char *final_path, int write_ok) {
    if (!write_ok || fflush(fp) != 0) {
        fprintf(stderr, "[ERROR] Write/flush failed for '%s': %s\n", tmp_path, strerror(errno));
        fclose(fp);
        remove(tmp_path);
        return -1;
    }
    if (fsync(fileno(fp)) != 0 && errno != EINVAL && errno != EROFS && errno != ENOTSUP) {
        fprintf(stderr, "[ERROR] fsync failed for '%s': %s\n", tmp_path, strerror(errno));
        fclose(fp);
        remove(tmp_path);
        return -1;
    }
    if (fclose(fp) != 0 || rename(tmp_path, final_path) != 0) {
        fprintf(stderr, "[ERROR] Atomic commit failed for '%s': %s\n", final_path, strerror(errno));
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
    int32_t header[LLM_HEADER_INTS];
    FILE *fp = open_read_header(path, header);
    if (!fp) return -1;

    int version = header[HDR_VERSION];
    if (header[HDR_MAGIC] != LLMC_MODEL_MAGIC ||
        (version != LLMC_MODEL_VERSION_V1 && version != LLMC_MODEL_VERSION)) {
        fprintf(stderr, "[ERROR] Invalid llm.c weights '%s' (magic=%d, version=%d).\n",
                path, header[HDR_MAGIC], version);
        fclose(fp);
        return -1;
    }

    GPT2Config cfg = config_from_header(header, version == LLMC_MODEL_VERSION);
    if (!gpt2_config_is_valid(&cfg)) {
        fprintf(stderr, "[ERROR] Corrupted model config in '%s'.\n", path);
        fclose(fp);
        return -1;
    }

    gpt2_alloc_empty(model, cfg);
    size_t read = fread(model->params_memory, sizeof(float), model->num_parameters, fp);
    fclose(fp);
    if (read != model->num_parameters) {
        fprintf(stderr, "[ERROR] Truncated weights in '%s' (%zu / %zu floats).\n",
                path, read, model->num_parameters);
        gpt2_free(model);
        return -1;
    }
    return 0;
}

int checkpoint_save_weights(const GPT2 *model, const char *path) {
    if (!model || !model->params_memory) return -1;
    char tmp_path[LLM_MAX_TMP_PATH_LEN];
    FILE *fp = atomic_open(path, tmp_path);
    if (!fp) return -1;

    int32_t header[LLM_HEADER_INTS];
    config_to_header(header, LLMC_MODEL_MAGIC, LLMC_MODEL_VERSION, model->config);
    int ok = (fwrite(header, sizeof(int32_t), LLM_HEADER_INTS, fp) == LLM_HEADER_INTS)
          && (fwrite(model->params_memory, sizeof(float), model->num_parameters, fp) == model->num_parameters);
    return atomic_finish(fp, tmp_path, path, ok);
}

int checkpoint_save_training(const GPT2 *model, const TrainingState *state, const char *path) {
    if (!model || !model->params_memory || !state) return -1;
    char tmp_path[LLM_MAX_TMP_PATH_LEN];
    FILE *fp = atomic_open(path, tmp_path);
    if (!fp) return -1;

    int has_opt = (model->m_memory != NULL && model->v_memory != NULL);
    int32_t header[LLM_HEADER_INTS];
    config_to_header(header, LLM_CKPT_MAGIC, LLM_CKPT_VERSION, model->config);
    header[HDR_CKPT_STEP]    = state->step;
    header[HDR_CKPT_HAS_OPT] = has_opt;

    CkptMeta meta = {
        .last_loss = state->last_loss,
        .reserved  = 0,
        .rng_state = state->rng_state,
        .data_pos  = state->data_pos
    };

    size_t n = model->num_parameters;
    int ok = (fwrite(header, sizeof(int32_t), LLM_HEADER_INTS, fp) == LLM_HEADER_INTS)
          && (fwrite(&meta, sizeof(CkptMeta), 1, fp) == 1)
          && (fwrite(model->params_memory, sizeof(float), n, fp) == n);
    if (ok && has_opt) {
        ok = (fwrite(model->m_memory, sizeof(float), n, fp) == n)
          && (fwrite(model->v_memory, sizeof(float), n, fp) == n);
    }
    return atomic_finish(fp, tmp_path, path, ok);
}

int checkpoint_load_training(GPT2 *model, TrainingState *state, const char *path) {
    int32_t header[LLM_HEADER_INTS];
    FILE *fp = open_read_header(path, header);
    if (!fp) return -1;

    if (header[HDR_MAGIC] != LLM_CKPT_MAGIC || header[HDR_VERSION] != LLM_CKPT_VERSION) {
        fprintf(stderr, "[ERROR] Invalid training checkpoint '%s' (magic=%d, version=%d).\n",
                path, header[HDR_MAGIC], header[HDR_VERSION]);
        fclose(fp);
        return -1;
    }

    GPT2Config cfg = config_from_header(header, 1);
    CkptMeta meta;
    if (!gpt2_config_is_valid(&cfg) || fread(&meta, sizeof(CkptMeta), 1, fp) != 1) {
        fprintf(stderr, "[ERROR] Corrupted checkpoint metadata in '%s'.\n", path);
        fclose(fp);
        return -1;
    }

    gpt2_alloc_empty(model, cfg);
    size_t n = model->num_parameters;
    int ok = (fread(model->params_memory, sizeof(float), n, fp) == n);
    if (ok && header[HDR_CKPT_HAS_OPT]) {
        gpt2_ensure_optimizer_state(model);
        ok = (fread(model->m_memory, sizeof(float), n, fp) == n)
          && (fread(model->v_memory, sizeof(float), n, fp) == n);
    }
    fclose(fp);

    if (!ok) {
        fprintf(stderr, "[ERROR] Truncated payload in checkpoint '%s'.\n", path);
        gpt2_free(model);
        return -1;
    }
    if (state) {
        state->step      = header[HDR_CKPT_STEP];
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
    int32_t header[LLM_HEADER_INTS];
    FILE *fp = open_read_header(path, header);
    if (!fp) return -1;

    int is_weights = (header[HDR_MAGIC] == LLMC_MODEL_MAGIC);
    int is_ckpt    = (header[HDR_MAGIC] == LLM_CKPT_MAGIC);
    if (!is_weights && !is_ckpt) {
        fprintf(stderr, "[ERROR] '%s' is not a recognized llm.c (.bin) or resumable (.ckpt) file.\n",
                path);
        fclose(fp);
        return -1;
    }

    GPT2Config cfg = config_from_header(header, !(is_weights && header[HDR_VERSION] == LLMC_MODEL_VERSION_V1));
    size_t param_sizes[NUM_PARAMETER_TENSORS];
    size_t total_params = tensor_fill_param_sizes(param_sizes, cfg);

    printf("File Inspection: %s\n"
           "  Format            : %s (magic=%d, version=%d)\n"
           "  max_seq_len       : %d\n"
           "  vocab_size        : %d (padded: %d)\n"
           "  num_layers        : %d\n"
           "  num_heads         : %d\n"
           "  channels          : %d\n"
           "  parameters        : %zu (%.2f MB weights)\n",
           path,
           is_weights ? "llm.c Weights (.bin)" : "Full Resumable Training Checkpoint (.ckpt)",
           header[HDR_MAGIC], header[HDR_VERSION],
           cfg.max_seq_len, cfg.vocab_size, cfg.padded_vocab_size,
           cfg.num_layers, cfg.num_heads, cfg.channels,
           total_params, (double)(total_params * sizeof(float)) / LLM_BYTES_PER_MB);

    if (is_ckpt) {
        CkptMeta meta;
        if (fread(&meta, sizeof(CkptMeta), 1, fp) == 1) {
            printf("  completed_steps   : %d\n"
                   "  optimizer_state   : %s\n"
                   "  last_loss         : %.6f\n"
                   "  dataset_cursor    : %llu tokens\n"
                   "  rng_state         : %llu\n",
                   header[HDR_CKPT_STEP],
                   header[HDR_CKPT_HAS_OPT] ? "included (AdamW m & v)" : "not included",
                   meta.last_loss, (unsigned long long)meta.data_pos,
                   (unsigned long long)meta.rng_state);
        }
    }

    fclose(fp);
    return 0;
}
