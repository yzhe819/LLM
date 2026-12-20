#define _POSIX_C_SOURCE 200809L

#include "checkpoint.h"
#include "utils.h"

#include <errno.h>
#include <string.h>
#include <unistd.h>

_Static_assert(sizeof(float) == 4, "Binary checkpoint I/O requires 32-bit IEEE-754 float");
_Static_assert(sizeof(int32_t) == 4, "Binary checkpoint I/O requires 32-bit int32_t");

/*
 * Atomic Model (.bin) & Resumable Training Checkpoint (.ckpt) I/O
 *
 * Binary layouts:
 *   1. Weights (.bin, karpathy/llm.c v3):
 *        int32_t header[256]: [0]=20240326, [1]=3 (or v1), [2]=maxT, [3]=V,
 *                             [4]=L, [5]=NH, [6]=C, [7]=Vp (v3 only)
 *        float   params[num_parameters]  (16 ParameterTensors in exact order)
 *   2. Full Checkpoint (.ckpt, v1):
 *        int32_t  header[256]: [0]=20240327, [1]=1, [2..7]=config, [8]=step, [9]=has_opt
 *        CkptMeta meta (24 bytes): last_loss, reserved, rng_state, data_pos
 *        float    params[N] [, m[N], v[N] if has_opt == 1]
 *
 * Durability: every save writes "<path>.tmp", flushes (fflush + fsync), and
 * atomically replaces <path> via rename() so Ctrl+C / crashes never corrupt disk state.
 */

typedef struct {
    float    last_loss;
    uint32_t reserved;
    uint64_t rng_state;
    uint64_t data_pos;
} CkptMeta;

_Static_assert(sizeof(CkptMeta) == LLM_CKPT_META_BYTES, "CkptMeta ABI layout changed");

static GPT2Config config_from_header(const int32_t h[LLM_HEADER_INTS], int has_padded) {
    return (GPT2Config){
        .max_seq_len       = h[HDR_MAX_SEQ_LEN],
        .vocab_size        = h[HDR_VOCAB_SIZE],
        .padded_vocab_size = has_padded ? h[HDR_PADDED_VOCAB] : h[HDR_VOCAB_SIZE],
        .num_layers        = h[HDR_NUM_LAYERS],
        .num_heads         = h[HDR_NUM_HEADS],
        .channels          = h[HDR_CHANNELS]
    };
}

static void config_to_header(int32_t h[LLM_HEADER_INTS], int32_t magic,
                             int32_t version, GPT2Config c) {
    memset(h, 0, LLM_HEADER_INTS * sizeof(int32_t));
    h[HDR_MAGIC]        = magic;
    h[HDR_VERSION]      = version;
    h[HDR_MAX_SEQ_LEN]  = c.max_seq_len;
    h[HDR_VOCAB_SIZE]   = c.vocab_size;
    h[HDR_NUM_LAYERS]   = c.num_layers;
    h[HDR_NUM_HEADS]    = c.num_heads;
    h[HDR_CHANNELS]     = c.channels;
    h[HDR_PADDED_VOCAB] = c.padded_vocab_size;
}

static FILE *open_read_header(const char *path, int32_t h[LLM_HEADER_INTS]) {
    if (!path || !path[0]) return NULL;
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "[ERROR] Could not open '%s': %s\n", path, strerror(errno));
        return NULL;
    }
    if (fread(h, sizeof(int32_t), LLM_HEADER_INTS, fp) != LLM_HEADER_INTS) {
        fprintf(stderr, "[ERROR] Truncated header in '%s'.\n", path);
        fclose(fp);
        return NULL;
    }
    return fp;
}

static FILE *atomic_open(const char *path, char tmp_path[LLM_MAX_TMP_PATH_LEN]) {
    if (!path || !path[0] || llm_ensure_parent_dir(path) != 0) return NULL;
    int written = snprintf(tmp_path, LLM_MAX_TMP_PATH_LEN, "%s.tmp", path);
    if (written < 0 || (size_t)written >= LLM_MAX_TMP_PATH_LEN) return NULL;

    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) {
        fprintf(stderr, "[ERROR] Could not open '%s': %s\n", tmp_path, strerror(errno));
    }
    return fp;
}

static int atomic_finish(FILE *fp, const char *tmp_path, const char *final_path, int write_ok) {
    int sync_failed = (!write_ok || fflush(fp) != 0);
    if (!sync_failed) {
        if (fsync(fileno(fp)) != 0 && errno != EINVAL && errno != EROFS && errno != ENOTSUP) {
            sync_failed = 1;
        }
    }
    if (sync_failed) {
        fprintf(stderr, "[ERROR] Write/sync failed for '%s': %s\n", tmp_path, strerror(errno));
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
    if (!path || !path[0]) return CHECKPOINT_FORMAT_UNKNOWN;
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
    if (!model) return -1;
    int32_t h[LLM_HEADER_INTS];
    FILE *fp = open_read_header(path, h);
    if (!fp) return -1;

    int version = h[HDR_VERSION];
    GPT2Config cfg = config_from_header(h, version == LLMC_MODEL_VERSION);
    if (h[HDR_MAGIC] != LLMC_MODEL_MAGIC ||
        (version != LLMC_MODEL_VERSION_V1 && version != LLMC_MODEL_VERSION) ||
        !gpt2_config_is_valid(&cfg)) {
        fprintf(stderr, "[ERROR] Invalid llm.c weights '%s'.\n", path);
        fclose(fp);
        return -1;
    }

    gpt2_alloc_empty(model, cfg);
    size_t read = fread(model->params_memory, sizeof(float), model->num_parameters, fp);
    fclose(fp);
    if (read != model->num_parameters) {
        fprintf(stderr, "[ERROR] Truncated weights in '%s'.\n", path);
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

    int32_t h[LLM_HEADER_INTS];
    config_to_header(h, LLMC_MODEL_MAGIC, LLMC_MODEL_VERSION, model->config);
    int ok = (fwrite(h, sizeof(int32_t), LLM_HEADER_INTS, fp) == LLM_HEADER_INTS) &&
             (fwrite(model->params_memory, sizeof(float), model->num_parameters, fp) ==
              model->num_parameters);
    return atomic_finish(fp, tmp_path, path, ok);
}

int checkpoint_save_training(const GPT2 *model, const TrainingState *state, const char *path) {
    if (!model || !model->params_memory || !state) return -1;
    char tmp_path[LLM_MAX_TMP_PATH_LEN];
    FILE *fp = atomic_open(path, tmp_path);
    if (!fp) return -1;

    int has_opt = (model->m_memory != NULL && model->v_memory != NULL);
    int32_t h[LLM_HEADER_INTS];
    config_to_header(h, LLM_CKPT_MAGIC, LLM_CKPT_VERSION, model->config);
    h[HDR_CKPT_STEP]    = state->step;
    h[HDR_CKPT_HAS_OPT] = has_opt;

    CkptMeta meta = {
        .last_loss = state->last_loss,
        .reserved  = 0,
        .rng_state = state->rng_state,
        .data_pos  = state->data_pos
    };

    size_t n = model->num_parameters;
    int ok = (fwrite(h, sizeof(int32_t), LLM_HEADER_INTS, fp) == LLM_HEADER_INTS) &&
             (fwrite(&meta, sizeof(CkptMeta), 1, fp) == 1) &&
             (fwrite(model->params_memory, sizeof(float), n, fp) == n);
    if (ok && has_opt) {
        ok = (fwrite(model->m_memory, sizeof(float), n, fp) == n) &&
             (fwrite(model->v_memory, sizeof(float), n, fp) == n);
    }
    return atomic_finish(fp, tmp_path, path, ok);
}

int checkpoint_load_training(GPT2 *model, TrainingState *state, const char *path) {
    if (!model) return -1;
    int32_t h[LLM_HEADER_INTS];
    FILE *fp = open_read_header(path, h);
    if (!fp) return -1;

    GPT2Config cfg = config_from_header(h, 1);
    CkptMeta meta;
    if (h[HDR_MAGIC] != LLM_CKPT_MAGIC || h[HDR_VERSION] != LLM_CKPT_VERSION ||
        h[HDR_CKPT_STEP] < 0 || !gpt2_config_is_valid(&cfg) ||
        fread(&meta, sizeof(CkptMeta), 1, fp) != 1) {
        fprintf(stderr, "[ERROR] Invalid training checkpoint '%s'.\n", path);
        fclose(fp);
        return -1;
    }

    gpt2_alloc_empty(model, cfg);
    size_t n = model->num_parameters;
    int ok = (fread(model->params_memory, sizeof(float), n, fp) == n);
    if (ok && h[HDR_CKPT_HAS_OPT]) {
        gpt2_ensure_optimizer_state(model);
        ok = (fread(model->m_memory, sizeof(float), n, fp) == n) &&
             (fread(model->v_memory, sizeof(float), n, fp) == n);
    }
    fclose(fp);

    if (!ok) {
        fprintf(stderr, "[ERROR] Truncated payload in '%s'.\n", path);
        gpt2_free(model);
        return -1;
    }
    if (state) {
        *state = (TrainingState){
            .step      = h[HDR_CKPT_STEP],
            .last_loss = meta.last_loss,
            .rng_state = meta.rng_state,
            .data_pos  = meta.data_pos
        };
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
    fprintf(stderr, "[ERROR] Unknown or unreadable model/checkpoint: '%s'\n",
            path ? path : "(null)");
    return -1;
}

int checkpoint_inspect(const char *path) {
    int32_t h[LLM_HEADER_INTS];
    FILE *fp = open_read_header(path, h);
    if (!fp) return -1;

    int is_weights = (h[HDR_MAGIC] == LLMC_MODEL_MAGIC);
    int is_ckpt    = (h[HDR_MAGIC] == LLM_CKPT_MAGIC);
    int has_padded = !(is_weights && h[HDR_VERSION] == LLMC_MODEL_VERSION_V1);
    GPT2Config cfg = config_from_header(h, has_padded);

    if ((!is_weights && !is_ckpt) || !gpt2_config_is_valid(&cfg)) {
        fprintf(stderr, "[ERROR] Invalid or unrecognized file '%s'.\n", path);
        fclose(fp);
        return -1;
    }

    size_t param_sizes[NUM_PARAMETER_TENSORS];
    size_t total = tensor_fill_param_sizes(param_sizes, cfg);
    double mb = (double)(total * sizeof(float)) / LLM_BYTES_PER_MB;

    printf("File Inspection: %s\n"
           "  Format     : %s (magic=%d, version=%d)\n"
           "  Config     : L=%d, NH=%d, C=%d, V=%d (pad=%d), maxT=%d\n"
           "  Parameters : %zu (%.2f MB weights)\n",
           path,
           is_weights ? "llm.c Weights (.bin)" : "Full Resumable Training Checkpoint (.ckpt)",
           h[HDR_MAGIC], h[HDR_VERSION],
           cfg.num_layers, cfg.num_heads, cfg.channels,
           cfg.vocab_size, cfg.padded_vocab_size, cfg.max_seq_len,
           total, mb);

    if (is_ckpt) {
        CkptMeta meta;
        if (fread(&meta, sizeof(CkptMeta), 1, fp) == 1) {
            printf("  State      : step=%d, opt=%s, loss=%.6f, cursor=%llu, rng=%llu\n",
                   h[HDR_CKPT_STEP],
                   h[HDR_CKPT_HAS_OPT] ? "AdamW" : "none",
                   meta.last_loss,
                   (unsigned long long)meta.data_pos,
                   (unsigned long long)meta.rng_state);
        }
    }

    fclose(fp);
    return 0;
}
