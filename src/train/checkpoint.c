#include "checkpoint.h"
#include "utils.h"

#include <errno.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

_Static_assert(sizeof(float) == sizeof(int32_t),
               "Binary checkpoint I/O requires 32-bit IEEE-754 float");
_Static_assert((int)LLM_MODEL_HDR_MAGIC == (int)LLM_CKPT_HDR_MAGIC &&
               (int)LLM_MODEL_HDR_VERSION == (int)LLM_CKPT_HDR_VERSION &&
               (int)LLM_MODEL_HDR_MAX_SEQ_LEN == (int)LLM_CKPT_HDR_MAX_SEQ_LEN &&
               (int)LLM_MODEL_HDR_VOCAB_SIZE == (int)LLM_CKPT_HDR_VOCAB_SIZE &&
               (int)LLM_MODEL_HDR_NUM_LAYERS == (int)LLM_CKPT_HDR_NUM_LAYERS &&
               (int)LLM_MODEL_HDR_NUM_HEADS == (int)LLM_CKPT_HDR_NUM_HEADS &&
               (int)LLM_MODEL_HDR_CHANNELS == (int)LLM_CKPT_HDR_CHANNELS &&
               (int)LLM_MODEL_HDR_PADDED_VOCAB == (int)LLM_CKPT_HDR_PADDED_VOCAB,
               "Model and training checkpoint headers must share config slots 0..7");

/*
 * Atomic Model (.bin) & Resumable Training Checkpoint (.ckpt) I/O
 *
 * Binary wire layouts (100% compatible with karpathy/llm.c and native v1 checkpoints):
 *   1. Weights (.bin, karpathy/llm.c v3 & v1):
 *        int32_t header[256]: [0]=20240326, [1]=3 (or 1), [2]=max_seq_len, [3]=vocab_size,
 *                             [4]=num_layers, [5]=num_heads, [6]=channels, [7]=padded_vocab
 *        float   params[num_parameters] (16 ParameterTensors in contiguous arena order)
 *   2. Resumable Training Checkpoint (.ckpt, v1):
 *        int32_t            header[256]: [0]=20240327, [1]=1, [2..7]=config,
 *                                        [8]=step, [9]=has_optimizer
 *        CheckpointMetadata metadata (24 bytes): last_loss, reserved, rng_state, cursor
 *        float              params[N] [, first_moments[N], second_moments[N]]
 *
 * Durability: every save writes "<path>.tmp", flushes (fflush + fsync), and atomically
 * replaces <path> via rename() so Ctrl+C or power loss never leaves half-written files.
 */

typedef struct {
    float    last_loss;
    uint32_t reserved;
    uint64_t rng_state;
    uint64_t dataset_cursor;
} CheckpointMetadata;

_Static_assert(sizeof(CheckpointMetadata) == LLM_CHECKPOINT_META_BYTES,
               "CheckpointMetadata wire ABI must stay 24 bytes");

typedef struct {
    CheckpointFormat format;
    int32_t          magic;
    int32_t          version;
    GPT2Config       model_config;
    int              step;
    bool             has_optimizer_state;
} ParsedCheckpointHeader;

static CheckpointFormat format_from_magic(int32_t magic) {
    if (magic == LLMC_MODEL_MAGIC) return CHECKPOINT_FORMAT_LLMC_WEIGHTS;
    if (magic == LLM_CKPT_MAGIC)   return CHECKPOINT_FORMAT_TRAINING;
    return CHECKPOINT_FORMAT_UNKNOWN;
}

static LlmStatus parse_checkpoint_header(const int32_t raw_header[LLM_HEADER_INTS],
                                         ParsedCheckpointHeader *out_header) {
    memset(out_header, 0, sizeof(ParsedCheckpointHeader));

    int32_t          magic   = raw_header[LLM_MODEL_HDR_MAGIC];
    int32_t          version = raw_header[LLM_MODEL_HDR_VERSION];
    CheckpointFormat format  = format_from_magic(magic);

    if (format == CHECKPOINT_FORMAT_LLMC_WEIGHTS) {
        if (version != LLMC_MODEL_VERSION_V1 && version != LLMC_MODEL_VERSION) {
            return LLM_STATUS_ERROR;
        }
        bool has_padded_vocab = (version == LLMC_MODEL_VERSION);
        GPT2Config config = {
            .max_seq_len       = raw_header[LLM_MODEL_HDR_MAX_SEQ_LEN],
            .vocab_size        = raw_header[LLM_MODEL_HDR_VOCAB_SIZE],
            .padded_vocab_size = has_padded_vocab
                               ? raw_header[LLM_MODEL_HDR_PADDED_VOCAB]
                               : raw_header[LLM_MODEL_HDR_VOCAB_SIZE],
            .num_layers        = raw_header[LLM_MODEL_HDR_NUM_LAYERS],
            .num_heads         = raw_header[LLM_MODEL_HDR_NUM_HEADS],
            .channels          = raw_header[LLM_MODEL_HDR_CHANNELS]
        };
        if (!gpt2_config_is_valid(&config)) return LLM_STATUS_ERROR;

        out_header->format       = format;
        out_header->magic        = magic;
        out_header->version      = version;
        out_header->model_config = config;
        return LLM_STATUS_OK;
    }

    if (format == CHECKPOINT_FORMAT_TRAINING) {
        int32_t step          = raw_header[LLM_CKPT_HDR_STEP];
        int32_t has_optimizer = raw_header[LLM_CKPT_HDR_HAS_OPTIMIZER];
        if (version != LLM_CKPT_VERSION || step < 0 ||
            (has_optimizer != 0 && has_optimizer != 1)) {
            return LLM_STATUS_ERROR;
        }
        GPT2Config config = {
            .max_seq_len       = raw_header[LLM_CKPT_HDR_MAX_SEQ_LEN],
            .vocab_size        = raw_header[LLM_CKPT_HDR_VOCAB_SIZE],
            .padded_vocab_size = raw_header[LLM_CKPT_HDR_PADDED_VOCAB],
            .num_layers        = raw_header[LLM_CKPT_HDR_NUM_LAYERS],
            .num_heads         = raw_header[LLM_CKPT_HDR_NUM_HEADS],
            .channels          = raw_header[LLM_CKPT_HDR_CHANNELS]
        };
        if (!gpt2_config_is_valid(&config)) return LLM_STATUS_ERROR;

        out_header->format              = format;
        out_header->magic               = magic;
        out_header->version             = version;
        out_header->model_config        = config;
        out_header->step                = (int)step;
        out_header->has_optimizer_state = (has_optimizer != 0);
        return LLM_STATUS_OK;
    }

    return LLM_STATUS_ERROR;
}

static void populate_common_header(int32_t raw_header[LLM_HEADER_INTS], int32_t magic,
                                   int32_t version, GPT2Config config) {
    memset(raw_header, 0, LLM_HEADER_INTS * sizeof(int32_t));
    raw_header[LLM_MODEL_HDR_MAGIC]        = magic;
    raw_header[LLM_MODEL_HDR_VERSION]      = version;
    raw_header[LLM_MODEL_HDR_MAX_SEQ_LEN]  = config.max_seq_len;
    raw_header[LLM_MODEL_HDR_VOCAB_SIZE]   = config.vocab_size;
    raw_header[LLM_MODEL_HDR_NUM_LAYERS]   = config.num_layers;
    raw_header[LLM_MODEL_HDR_NUM_HEADS]    = config.num_heads;
    raw_header[LLM_MODEL_HDR_CHANNELS]     = config.channels;
    raw_header[LLM_MODEL_HDR_PADDED_VOCAB] = config.padded_vocab_size;
}

static FILE *open_header_stream(const char *path, int32_t raw_header[LLM_HEADER_INTS]) {
    if (!path || !path[0]) return NULL;

    FILE *file = fopen(path, "rb");
    if (!file) {
        fprintf(stderr, "[ERROR] Could not open '%s': %s\n", path, strerror(errno));
        return NULL;
    }
    if (fread(raw_header, sizeof(int32_t), LLM_HEADER_INTS, file) != LLM_HEADER_INTS) {
        fprintf(stderr, "[ERROR] Truncated header in '%s'.\n", path);
        fclose(file);
        return NULL;
    }
    return file;
}

static FILE *open_atomic_temp_file(const char *final_path,
                                   char temp_path[LLM_MAX_TEMP_PATH_LEN]) {
    if (!final_path || !final_path[0]) return NULL;
    if (llm_ensure_parent_dir(final_path) != LLM_STATUS_OK) return NULL;

    int formatted_len = snprintf(temp_path, LLM_MAX_TEMP_PATH_LEN, "%s%s",
                                 final_path, LLM_TEMP_FILE_SUFFIX);
    if (formatted_len < 0 || (size_t)formatted_len >= LLM_MAX_TEMP_PATH_LEN) {
        fprintf(stderr, "[ERROR] Temporary checkpoint path exceeds limit for '%s'.\n",
                final_path);
        return NULL;
    }

    FILE *temp_file = fopen(temp_path, "wb");
    if (!temp_file) {
        fprintf(stderr, "[ERROR] Could not open '%s': %s\n", temp_path, strerror(errno));
    }
    return temp_file;
}

static LlmStatus commit_atomic_temp_file(FILE *temp_file, const char *temp_path,
                                         const char *final_path, bool write_succeeded) {
    bool flush_failed = (!write_succeeded || fflush(temp_file) != 0);
    if (!flush_failed) {
        if (fsync(fileno(temp_file)) != 0 &&
            errno != EINVAL && errno != EROFS && errno != ENOTSUP) {
            flush_failed = true;
        }
    }
    if (flush_failed) {
        fprintf(stderr, "[ERROR] Write/sync failed for '%s': %s\n",
                temp_path, strerror(errno));
        fclose(temp_file);
        remove(temp_path);
        return LLM_STATUS_ERROR;
    }
    if (fclose(temp_file) != 0 || rename(temp_path, final_path) != 0) {
        fprintf(stderr, "[ERROR] Atomic commit failed for '%s': %s\n",
                final_path, strerror(errno));
        remove(temp_path);
        return LLM_STATUS_ERROR;
    }
    return LLM_STATUS_OK;
}

static LlmStatus read_weights_payload(GPT2 *model, const ParsedCheckpointHeader *header,
                                      FILE *file, const char *path) {
    if (gpt2_alloc_empty(model, header->model_config) != LLM_STATUS_OK) {
        return LLM_STATUS_ERROR;
    }

    size_t num_params = model->num_parameters;
    size_t elems_read = fread(model->params_memory, sizeof(float), num_params, file);
    if (elems_read != num_params) {
        fprintf(stderr, "[ERROR] Truncated weights in '%s'.\n", path);
        gpt2_free(model);
        return LLM_STATUS_ERROR;
    }
    return LLM_STATUS_OK;
}

static LlmStatus read_training_payload(GPT2 *model, TrainingState *state,
                                       const ParsedCheckpointHeader *header,
                                       FILE *file, const char *path) {
    CheckpointMetadata metadata;
    if (fread(&metadata, sizeof(CheckpointMetadata), 1, file) != 1) {
        fprintf(stderr, "[ERROR] Truncated checkpoint metadata in '%s'.\n", path);
        return LLM_STATUS_ERROR;
    }
    if (gpt2_alloc_empty(model, header->model_config) != LLM_STATUS_OK) {
        return LLM_STATUS_ERROR;
    }

    size_t num_params = model->num_parameters;
    bool   payload_ok = (fread(model->params_memory, sizeof(float), num_params, file) ==
                         num_params);
    if (payload_ok && header->has_optimizer_state) {
        gpt2_ensure_optimizer_state(model);
        payload_ok = (fread(model->first_moments, sizeof(float), num_params, file) ==
                      num_params) &&
                     (fread(model->second_moments, sizeof(float), num_params, file) ==
                      num_params);
    }
    if (!payload_ok) {
        fprintf(stderr, "[ERROR] Truncated payload in '%s'.\n", path);
        gpt2_free(model);
        return LLM_STATUS_ERROR;
    }

    if (state) {
        *state = (TrainingState){
            .step           = header->step,
            .last_loss      = metadata.last_loss,
            .rng_state      = metadata.rng_state,
            .dataset_cursor = metadata.dataset_cursor
        };
    }
    return LLM_STATUS_OK;
}

CheckpointFormat checkpoint_detect_format(const char *path) {
    if (!path || !path[0]) return CHECKPOINT_FORMAT_UNKNOWN;

    FILE *file = fopen(path, "rb");
    if (!file) return CHECKPOINT_FORMAT_UNKNOWN;

    int32_t magic      = 0;
    size_t  elems_read = fread(&magic, sizeof(int32_t), 1, file);
    fclose(file);
    if (elems_read != 1) return CHECKPOINT_FORMAT_UNKNOWN;

    return format_from_magic(magic);
}

LlmStatus checkpoint_load_weights(GPT2 *model, const char *path) {
    if (!model) return LLM_STATUS_ERROR;

    int32_t raw_header[LLM_HEADER_INTS];
    FILE   *file = open_header_stream(path, raw_header);
    if (!file) return LLM_STATUS_ERROR;

    ParsedCheckpointHeader header;
    if (parse_checkpoint_header(raw_header, &header) != LLM_STATUS_OK ||
        header.format != CHECKPOINT_FORMAT_LLMC_WEIGHTS) {
        fprintf(stderr, "[ERROR] Invalid llm.c weights '%s'.\n", path);
        fclose(file);
        return LLM_STATUS_ERROR;
    }

    LlmStatus status = read_weights_payload(model, &header, file, path);
    fclose(file);
    return status;
}

LlmStatus checkpoint_save_weights(const GPT2 *model, const char *path) {
    if (!model || !model->params_memory) return LLM_STATUS_ERROR;

    char  temp_path[LLM_MAX_TEMP_PATH_LEN];
    FILE *temp_file = open_atomic_temp_file(path, temp_path);
    if (!temp_file) return LLM_STATUS_ERROR;

    int32_t raw_header[LLM_HEADER_INTS];
    populate_common_header(raw_header, LLMC_MODEL_MAGIC, LLMC_MODEL_VERSION, model->config);

    size_t num_params = model->num_parameters;
    bool   write_ok   = (fwrite(raw_header, sizeof(int32_t), LLM_HEADER_INTS, temp_file) ==
                         LLM_HEADER_INTS) &&
                        (fwrite(model->params_memory, sizeof(float), num_params, temp_file) ==
                         num_params);
    return commit_atomic_temp_file(temp_file, temp_path, path, write_ok);
}

LlmStatus checkpoint_save_training(const GPT2 *model, const TrainingState *state,
                                   const char *path) {
    if (!model || !model->params_memory || !state || state->step < 0) {
        return LLM_STATUS_ERROR;
    }

    char  temp_path[LLM_MAX_TEMP_PATH_LEN];
    FILE *temp_file = open_atomic_temp_file(path, temp_path);
    if (!temp_file) return LLM_STATUS_ERROR;

    bool has_optimizer = (model->first_moments != NULL && model->second_moments != NULL);
    int32_t raw_header[LLM_HEADER_INTS];
    populate_common_header(raw_header, LLM_CKPT_MAGIC, LLM_CKPT_VERSION, model->config);
    raw_header[LLM_CKPT_HDR_STEP]          = state->step;
    raw_header[LLM_CKPT_HDR_HAS_OPTIMIZER] = has_optimizer ? 1 : 0;

    CheckpointMetadata metadata = {
        .last_loss      = state->last_loss,
        .reserved       = 0,
        .rng_state      = state->rng_state,
        .dataset_cursor = state->dataset_cursor
    };

    size_t num_params = model->num_parameters;
    bool   write_ok   = (fwrite(raw_header, sizeof(int32_t), LLM_HEADER_INTS, temp_file) ==
                         LLM_HEADER_INTS) &&
                        (fwrite(&metadata, sizeof(CheckpointMetadata), 1, temp_file) == 1) &&
                        (fwrite(model->params_memory, sizeof(float), num_params, temp_file) ==
                         num_params);
    if (write_ok && has_optimizer) {
        write_ok = (fwrite(model->first_moments, sizeof(float), num_params, temp_file) ==
                    num_params) &&
                   (fwrite(model->second_moments, sizeof(float), num_params, temp_file) ==
                    num_params);
    }
    return commit_atomic_temp_file(temp_file, temp_path, path, write_ok);
}

LlmStatus checkpoint_load_training(GPT2 *model, TrainingState *state, const char *path) {
    if (!model) return LLM_STATUS_ERROR;

    int32_t raw_header[LLM_HEADER_INTS];
    FILE   *file = open_header_stream(path, raw_header);
    if (!file) return LLM_STATUS_ERROR;

    ParsedCheckpointHeader header;
    if (parse_checkpoint_header(raw_header, &header) != LLM_STATUS_OK ||
        header.format != CHECKPOINT_FORMAT_TRAINING) {
        fprintf(stderr, "[ERROR] Invalid training checkpoint '%s'.\n", path);
        fclose(file);
        return LLM_STATUS_ERROR;
    }

    LlmStatus status = read_training_payload(model, state, &header, file, path);
    fclose(file);
    return status;
}

LlmStatus checkpoint_load_auto(GPT2 *model, TrainingState *state,
                               const char *path, CheckpointFormat *out_format) {
    if (out_format) *out_format = CHECKPOINT_FORMAT_UNKNOWN;
    if (!model) return LLM_STATUS_ERROR;

    int32_t raw_header[LLM_HEADER_INTS];
    FILE   *file = open_header_stream(path, raw_header);
    if (!file) return LLM_STATUS_ERROR;

    CheckpointFormat detected_format = format_from_magic(raw_header[LLM_MODEL_HDR_MAGIC]);
    if (out_format) *out_format = detected_format;

    ParsedCheckpointHeader header;
    if (parse_checkpoint_header(raw_header, &header) != LLM_STATUS_OK) {
        fprintf(stderr, "[ERROR] Invalid or unrecognized model/checkpoint '%s'.\n", path);
        fclose(file);
        return LLM_STATUS_ERROR;
    }

    LlmStatus status = LLM_STATUS_ERROR;
    if (header.format == CHECKPOINT_FORMAT_LLMC_WEIGHTS) {
        if (state) memset(state, 0, sizeof(TrainingState));
        status = read_weights_payload(model, &header, file, path);
    } else if (header.format == CHECKPOINT_FORMAT_TRAINING) {
        status = read_training_payload(model, state, &header, file, path);
    }

    fclose(file);
    return status;
}

LlmStatus checkpoint_inspect(const char *path) {
    int32_t raw_header[LLM_HEADER_INTS];
    FILE   *file = open_header_stream(path, raw_header);
    if (!file) return LLM_STATUS_ERROR;

    ParsedCheckpointHeader header;
    if (parse_checkpoint_header(raw_header, &header) != LLM_STATUS_OK) {
        fprintf(stderr, "[ERROR] Invalid or unrecognized file '%s'.\n", path);
        fclose(file);
        return LLM_STATUS_ERROR;
    }

    CheckpointMetadata metadata = {0};
    bool is_training_ckpt = (header.format == CHECKPOINT_FORMAT_TRAINING);
    if (is_training_ckpt && fread(&metadata, sizeof(CheckpointMetadata), 1, file) != 1) {
        fprintf(stderr, "[ERROR] Truncated checkpoint metadata in '%s'.\n", path);
        fclose(file);
        return LLM_STATUS_ERROR;
    }
    fclose(file);

    const GPT2Config *cfg = &header.model_config;
    size_t param_sizes[LLM_NUM_PARAMETER_TENSORS];
    size_t num_params = tensor_fill_param_sizes(param_sizes, *cfg);
    double weights_mb = (double)(num_params * sizeof(float)) / LLM_BYTES_PER_MB;
    const char *label = is_training_ckpt
                      ? "Full Resumable Training Checkpoint (.ckpt)"
                      : "llm.c Weights (.bin)";

    printf("File Inspection: %s\n"
           "  Format     : %s (magic=%d, version=%d)\n"
           "  Config     : L=%d, NH=%d, C=%d, V=%d (pad=%d), maxT=%d\n"
           "  Parameters : %zu (%.2f MB weights)\n",
           path, label, header.magic, header.version,
           cfg->num_layers, cfg->num_heads, cfg->channels,
           cfg->vocab_size, cfg->padded_vocab_size, cfg->max_seq_len,
           num_params, weights_mb);

    if (is_training_ckpt) {
        printf("  State      : step=%d, opt=%s, loss=%.6f, cursor=%llu, rng=%llu\n",
               header.step,
               header.has_optimizer_state ? "AdamW" : "none",
               (double)metadata.last_loss,
               (unsigned long long)metadata.dataset_cursor,
               (unsigned long long)metadata.rng_state);
    }
    return LLM_STATUS_OK;
}
