#include "config.h"
#include "utils.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Default Configuration & Key=Value Config File Loader (configs/default.conf)
 *
 * Keeps all defaults sourced from include/constants.h and lets users tune
 * architecture, training, sampling, and paths without editing C code.
 */

typedef enum { CFG_INT, CFG_FLOAT, CFG_U64, CFG_STR } CfgKind;

typedef struct {
    const char *key;
    CfgKind     kind;
    void       *dst;
    size_t      dst_size;
} CfgEntry;

void config_init_defaults(GPT2Config *model, TrainConfig *train,
                          SampleConfig *sample, PathConfig *paths) {
    if (model) {
        *model = (GPT2Config){
            .max_seq_len       = LLM_DEFAULT_MAX_SEQ_LEN,
            .vocab_size        = LLM_DEFAULT_VOCAB_SIZE,
            .padded_vocab_size = llm_pad_vocab_size(LLM_DEFAULT_VOCAB_SIZE, LLM_VOCAB_ALIGN_SCRATCH),
            .num_layers        = LLM_DEFAULT_NUM_LAYERS,
            .num_heads         = LLM_DEFAULT_NUM_HEADS,
            .channels          = LLM_DEFAULT_CHANNELS
        };
    }
    if (train) {
        *train = (TrainConfig){
            .batch_size        = LLM_DEFAULT_BATCH_SIZE,
            .seq_len           = LLM_DEFAULT_SEQ_LEN,
            .grad_accum_steps  = LLM_DEFAULT_GRAD_ACCUM,
            .max_steps         = LLM_DEFAULT_MAX_STEPS,
            .learning_rate     = LLM_DEFAULT_LEARNING_RATE,
            .min_learning_rate = LLM_DEFAULT_MIN_LR,
            .warmup_steps      = LLM_DEFAULT_WARMUP_STEPS,
            .beta1             = LLM_DEFAULT_BETA1,
            .beta2             = LLM_DEFAULT_BETA2,
            .eps               = LLM_DEFAULT_ADAM_EPS,
            .weight_decay      = LLM_DEFAULT_WEIGHT_DECAY,
            .max_grad_norm     = LLM_DEFAULT_MAX_GRAD_NORM,
            .val_every         = LLM_DEFAULT_VAL_EVERY,
            .val_batches       = LLM_DEFAULT_VAL_BATCHES,
            .sample_every      = LLM_DEFAULT_SAMPLE_EVERY,
            .sample_tokens     = LLM_DEFAULT_SAMPLE_TOKENS,
            .save_every        = LLM_DEFAULT_SAVE_EVERY,
            .shuffle           = LLM_DEFAULT_SHUFFLE,
            .seed              = LLM_DEFAULT_TRAIN_SEED
        };
    }
    if (sample) {
        *sample = (SampleConfig){
            .max_new_tokens = LLM_DEFAULT_MAX_NEW_TOKENS,
            .temperature    = LLM_DEFAULT_TEMPERATURE,
            .top_k          = LLM_DEFAULT_TOP_K,
            .top_p          = LLM_DEFAULT_TOP_P,
            .seed           = LLM_DEFAULT_SAMPLE_SEED
        };
    }
    if (paths) {
        memset(paths, 0, sizeof(PathConfig));
        snprintf(paths->checkpoint_path, sizeof(paths->checkpoint_path), "%s", LLM_DEFAULT_CHECKPOINT_PATH);
        snprintf(paths->stop_file_path,  sizeof(paths->stop_file_path),  "%s", LLM_DEFAULT_STOP_FILE_PATH);
    }
}

static char *trim_whitespace(char *s) {
    while (*s && isspace((unsigned char)*s)) s++;
    size_t len = strlen(s);
    while (len > 0 && isspace((unsigned char)s[len - 1])) s[--len] = '\0';
    return s;
}

int config_load_file(const char *filepath, GPT2Config *model, TrainConfig *train,
                     SampleConfig *sample, PathConfig *paths) {
    if (!filepath || filepath[0] == '\0') return -1;
    FILE *fp = fopen(filepath, "r");
    if (!fp) {
        fprintf(stderr, "[ERROR] Could not open config file '%s'.\n", filepath);
        return -1;
    }

    GPT2Config   dummy_m = {0};
    TrainConfig  dummy_t = {0};
    SampleConfig dummy_s = {0};
    PathConfig   dummy_p = {0};
    GPT2Config   *m = model  ? model  : &dummy_m;
    TrainConfig  *t = train  ? train  : &dummy_t;
    SampleConfig *s = sample ? sample : &dummy_s;
    PathConfig   *p = paths  ? paths  : &dummy_p;

    const CfgEntry table[] = {
        /* Model architecture */
        {"max_seq_len",    CFG_INT,   &m->max_seq_len,       0},
        {"vocab_size",     CFG_INT,   &m->vocab_size,        0},
        {"layers",         CFG_INT,   &m->num_layers,        0},
        {"heads",          CFG_INT,   &m->num_heads,         0},
        {"channels",       CFG_INT,   &m->channels,          0},
        /* Training hyperparameters */
        {"batch_size",     CFG_INT,   &t->batch_size,        0},
        {"seq_len",        CFG_INT,   &t->seq_len,           0},
        {"grad_accum",     CFG_INT,   &t->grad_accum_steps,  0},
        {"steps",          CFG_INT,   &t->max_steps,         0},
        {"lr",             CFG_FLOAT, &t->learning_rate,     0},
        {"min_lr",         CFG_FLOAT, &t->min_learning_rate, 0},
        {"warmup",         CFG_INT,   &t->warmup_steps,      0},
        {"beta1",          CFG_FLOAT, &t->beta1,             0},
        {"beta2",          CFG_FLOAT, &t->beta2,             0},
        {"eps",            CFG_FLOAT, &t->eps,               0},
        {"weight_decay",   CFG_FLOAT, &t->weight_decay,      0},
        {"grad_clip",      CFG_FLOAT, &t->max_grad_norm,     0},
        {"val_every",      CFG_INT,   &t->val_every,         0},
        {"val_batches",    CFG_INT,   &t->val_batches,       0},
        {"sample_every",   CFG_INT,   &t->sample_every,      0},
        {"sample_tokens",  CFG_INT,   &t->sample_tokens,     0},
        {"save_every",     CFG_INT,   &t->save_every,        0},
        {"shuffle",        CFG_INT,   &t->shuffle,           0},
        {"seed",           CFG_U64,   &t->seed,              0},
        /* Sampling hyperparameters */
        {"max_tokens",     CFG_INT,   &s->max_new_tokens,    0},
        {"temperature",    CFG_FLOAT, &s->temperature,       0},
        {"top_k",          CFG_INT,   &s->top_k,             0},
        {"top_p",          CFG_FLOAT, &s->top_p,             0},
        {"sample_seed",    CFG_U64,   &s->seed,              0},
        /* Paths */
        {"model",          CFG_STR,   p->model_path,         sizeof(p->model_path)},
        {"resume",         CFG_STR,   p->resume_path,        sizeof(p->resume_path)},
        {"train_data",     CFG_STR,   p->train_data_path,    sizeof(p->train_data_path)},
        {"val_data",       CFG_STR,   p->val_data_path,      sizeof(p->val_data_path)},
        {"tokenizer",      CFG_STR,   p->tokenizer_path,     sizeof(p->tokenizer_path)},
        {"merges",         CFG_STR,   p->merges_path,        sizeof(p->merges_path)},
        {"checkpoint",     CFG_STR,   p->checkpoint_path,    sizeof(p->checkpoint_path)},
        {"export",         CFG_STR,   p->export_path,        sizeof(p->export_path)},
        {"stop_file",      CFG_STR,   p->stop_file_path,     sizeof(p->stop_file_path)},
        {"log_file",       CFG_STR,   p->log_file_path,      sizeof(p->log_file_path)}
    };
    const int n_entries = (int)(sizeof(table) / sizeof(table[0]));

    char line[LLM_MAX_CONFIG_LINE_LEN];
    int line_no = 0;
    int vocab_updated = 0;

    while (fgets(line, sizeof(line), fp) != NULL) {
        line_no++;
        size_t raw_len = strlen(line);
        if (raw_len == sizeof(line) - 1 && line[raw_len - 1] != '\n' && !feof(fp)) {
            fprintf(stderr, "[ERROR] %s:%d: line exceeds max length (%d)\n",
                    filepath, line_no, LLM_MAX_CONFIG_LINE_LEN - 1);
            fclose(fp);
            return -1;
        }
        char *comment = strchr(line, '#');
        if (comment) *comment = '\0';

        char *trimmed = trim_whitespace(line);
        if (trimmed[0] == '\0') continue;

        char *eq = strchr(trimmed, '=');
        if (!eq) {
            fprintf(stderr, "[ERROR] %s:%d: expected 'key = value'\n", filepath, line_no);
            fclose(fp);
            return -1;
        }
        *eq = '\0';
        char *key = trim_whitespace(trimmed);
        char *val = trim_whitespace(eq + 1);

        int found = 0;
        for (int i = 0; i < n_entries; i++) {
            if (strcmp(key, table[i].key) != 0) continue;
            int rc = 0;
            switch (table[i].kind) {
                case CFG_INT:   rc = llm_parse_int(val, (int *)table[i].dst); break;
                case CFG_FLOAT: rc = llm_parse_float(val, (float *)table[i].dst); break;
                case CFG_U64:   rc = llm_parse_u64(val, (uint64_t *)table[i].dst); break;
                case CFG_STR:   rc = llm_copy_str((char *)table[i].dst, table[i].dst_size, val); break;
            }
            if (rc != 0) {
                fprintf(stderr, "[ERROR] %s:%d: invalid value '%s' for key '%s'\n",
                        filepath, line_no, val, key);
                fclose(fp);
                return -1;
            }
            if (strcmp(key, "vocab_size") == 0) vocab_updated = 1;
            if (strcmp(key, "seed") == 0) s->seed = t->seed;
            found = 1;
            break;
        }
        if (!found) {
            fprintf(stderr, "[ERROR] %s:%d: unknown config key '%s'\n", filepath, line_no, key);
            fclose(fp);
            return -1;
        }
    }

    fclose(fp);
    if (vocab_updated && model) {
        model->padded_vocab_size = llm_pad_vocab_size(model->vocab_size, LLM_VOCAB_ALIGN_SCRATCH);
    }
    return 0;
}
