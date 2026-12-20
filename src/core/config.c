#include "config.h"
#include "utils.h"

#include <stddef.h>
#include <string.h>

typedef enum {
    CONFIG_TARGET_MODEL,
    CONFIG_TARGET_TRAIN,
    CONFIG_TARGET_SAMPLE,
    CONFIG_TARGET_PATHS
} ConfigTargetGroup;

typedef enum {
    CONFIG_VALUE_INT,
    CONFIG_VALUE_FLOAT,
    CONFIG_VALUE_U64,
    CONFIG_VALUE_BOOL,
    CONFIG_VALUE_STRING
} ConfigValueKind;

typedef enum {
    CONFIG_EFFECT_NONE,
    CONFIG_EFFECT_PAD_VOCAB,
    CONFIG_EFFECT_TRAIN_SEED,
    CONFIG_EFFECT_SAMPLE_SEED
} ConfigSideEffect;

typedef struct {
    const char       *key;
    const char       *alias;
    ConfigTargetGroup group;
    ConfigValueKind   kind;
    size_t            field_offset;
    size_t            field_size;
    ConfigSideEffect  effect;
} ConfigKeySpec;

/* Single source of truth mapping config file keys and CLI flags to struct fields. */
static const ConfigKeySpec CONFIG_KEY_SPECS[] = {
    {"max_seq_len",   NULL,                CONFIG_TARGET_MODEL,  CONFIG_VALUE_INT,
     offsetof(GPT2Config, max_seq_len),         0, CONFIG_EFFECT_NONE},
    {"vocab_size",    NULL,                CONFIG_TARGET_MODEL,  CONFIG_VALUE_INT,
     offsetof(GPT2Config, vocab_size),          0, CONFIG_EFFECT_PAD_VOCAB},
    {"layers",        "num_layers",        CONFIG_TARGET_MODEL,  CONFIG_VALUE_INT,
     offsetof(GPT2Config, num_layers),          0, CONFIG_EFFECT_NONE},
    {"heads",         "num_heads",         CONFIG_TARGET_MODEL,  CONFIG_VALUE_INT,
     offsetof(GPT2Config, num_heads),           0, CONFIG_EFFECT_NONE},
    {"channels",      NULL,                CONFIG_TARGET_MODEL,  CONFIG_VALUE_INT,
     offsetof(GPT2Config, channels),            0, CONFIG_EFFECT_NONE},

    {"batch_size",    NULL,                CONFIG_TARGET_TRAIN,  CONFIG_VALUE_INT,
     offsetof(TrainConfig, batch_size),         0, CONFIG_EFFECT_NONE},
    {"seq_len",       NULL,                CONFIG_TARGET_TRAIN,  CONFIG_VALUE_INT,
     offsetof(TrainConfig, seq_len),            0, CONFIG_EFFECT_NONE},
    {"grad_accum",    "grad_accum_steps",  CONFIG_TARGET_TRAIN,  CONFIG_VALUE_INT,
     offsetof(TrainConfig, grad_accum_steps),   0, CONFIG_EFFECT_NONE},
    {"steps",         "max_steps",         CONFIG_TARGET_TRAIN,  CONFIG_VALUE_INT,
     offsetof(TrainConfig, max_steps),          0, CONFIG_EFFECT_NONE},
    {"lr",            "learning_rate",     CONFIG_TARGET_TRAIN,  CONFIG_VALUE_FLOAT,
     offsetof(TrainConfig, learning_rate),      0, CONFIG_EFFECT_NONE},
    {"min_lr",        "min_learning_rate", CONFIG_TARGET_TRAIN,  CONFIG_VALUE_FLOAT,
     offsetof(TrainConfig, min_learning_rate),  0, CONFIG_EFFECT_NONE},
    {"warmup",        "warmup_steps",      CONFIG_TARGET_TRAIN,  CONFIG_VALUE_INT,
     offsetof(TrainConfig, warmup_steps),       0, CONFIG_EFFECT_NONE},
    {"beta1",         NULL,                CONFIG_TARGET_TRAIN,  CONFIG_VALUE_FLOAT,
     offsetof(TrainConfig, beta1),              0, CONFIG_EFFECT_NONE},
    {"beta2",         NULL,                CONFIG_TARGET_TRAIN,  CONFIG_VALUE_FLOAT,
     offsetof(TrainConfig, beta2),              0, CONFIG_EFFECT_NONE},
    {"eps",           "epsilon",           CONFIG_TARGET_TRAIN,  CONFIG_VALUE_FLOAT,
     offsetof(TrainConfig, epsilon),            0, CONFIG_EFFECT_NONE},
    {"weight_decay",  NULL,                CONFIG_TARGET_TRAIN,  CONFIG_VALUE_FLOAT,
     offsetof(TrainConfig, weight_decay),       0, CONFIG_EFFECT_NONE},
    {"grad_clip",     "max_grad_norm",     CONFIG_TARGET_TRAIN,  CONFIG_VALUE_FLOAT,
     offsetof(TrainConfig, max_grad_norm),      0, CONFIG_EFFECT_NONE},
    {"val_every",     NULL,                CONFIG_TARGET_TRAIN,  CONFIG_VALUE_INT,
     offsetof(TrainConfig, val_every),          0, CONFIG_EFFECT_NONE},
    {"val_batches",   NULL,                CONFIG_TARGET_TRAIN,  CONFIG_VALUE_INT,
     offsetof(TrainConfig, val_batches),        0, CONFIG_EFFECT_NONE},
    {"sample_every",  NULL,                CONFIG_TARGET_TRAIN,  CONFIG_VALUE_INT,
     offsetof(TrainConfig, sample_every),       0, CONFIG_EFFECT_NONE},
    {"sample_tokens", NULL,                CONFIG_TARGET_TRAIN,  CONFIG_VALUE_INT,
     offsetof(TrainConfig, sample_tokens),      0, CONFIG_EFFECT_NONE},
    {"save_every",    NULL,                CONFIG_TARGET_TRAIN,  CONFIG_VALUE_INT,
     offsetof(TrainConfig, save_every),         0, CONFIG_EFFECT_NONE},
    {"shuffle",       NULL,                CONFIG_TARGET_TRAIN,  CONFIG_VALUE_BOOL,
     offsetof(TrainConfig, shuffle),            0, CONFIG_EFFECT_NONE},
    {"seed",          NULL,                CONFIG_TARGET_TRAIN,  CONFIG_VALUE_U64,
     offsetof(TrainConfig, seed),               0, CONFIG_EFFECT_TRAIN_SEED},

    {"max_tokens",    "max_new_tokens",    CONFIG_TARGET_SAMPLE, CONFIG_VALUE_INT,
     offsetof(SampleConfig, max_new_tokens),    0, CONFIG_EFFECT_NONE},
    {"temperature",   NULL,                CONFIG_TARGET_SAMPLE, CONFIG_VALUE_FLOAT,
     offsetof(SampleConfig, temperature),       0, CONFIG_EFFECT_NONE},
    {"top_k",         NULL,                CONFIG_TARGET_SAMPLE, CONFIG_VALUE_INT,
     offsetof(SampleConfig, top_k),             0, CONFIG_EFFECT_NONE},
    {"top_p",         NULL,                CONFIG_TARGET_SAMPLE, CONFIG_VALUE_FLOAT,
     offsetof(SampleConfig, top_p),             0, CONFIG_EFFECT_NONE},
    {"sample_seed",   NULL,                CONFIG_TARGET_SAMPLE, CONFIG_VALUE_U64,
     offsetof(SampleConfig, seed),              0, CONFIG_EFFECT_SAMPLE_SEED},

    {"model",         "model_path",        CONFIG_TARGET_PATHS,  CONFIG_VALUE_STRING,
     offsetof(PathConfig, model_path),          LLM_MAX_PATH_LEN, CONFIG_EFFECT_NONE},
    {"resume",        "resume_path",       CONFIG_TARGET_PATHS,  CONFIG_VALUE_STRING,
     offsetof(PathConfig, resume_path),         LLM_MAX_PATH_LEN, CONFIG_EFFECT_NONE},
    {"train_data",    "train_data_path",   CONFIG_TARGET_PATHS,  CONFIG_VALUE_STRING,
     offsetof(PathConfig, train_data_path),     LLM_MAX_PATH_LEN, CONFIG_EFFECT_NONE},
    {"val_data",      "val_data_path",     CONFIG_TARGET_PATHS,  CONFIG_VALUE_STRING,
     offsetof(PathConfig, val_data_path),       LLM_MAX_PATH_LEN, CONFIG_EFFECT_NONE},
    {"tokenizer",     "tokenizer_path",    CONFIG_TARGET_PATHS,  CONFIG_VALUE_STRING,
     offsetof(PathConfig, tokenizer_path),      LLM_MAX_PATH_LEN, CONFIG_EFFECT_NONE},
    {"merges",        "merges_path",       CONFIG_TARGET_PATHS,  CONFIG_VALUE_STRING,
     offsetof(PathConfig, merges_path),         LLM_MAX_PATH_LEN, CONFIG_EFFECT_NONE},
    {"checkpoint",    "checkpoint_path",   CONFIG_TARGET_PATHS,  CONFIG_VALUE_STRING,
     offsetof(PathConfig, checkpoint_path),     LLM_MAX_PATH_LEN, CONFIG_EFFECT_NONE},
    {"export",        "export_path",       CONFIG_TARGET_PATHS,  CONFIG_VALUE_STRING,
     offsetof(PathConfig, export_path),         LLM_MAX_PATH_LEN, CONFIG_EFFECT_NONE},
    {"stop_file",     "stop_file_path",    CONFIG_TARGET_PATHS,  CONFIG_VALUE_STRING,
     offsetof(PathConfig, stop_file_path),      LLM_MAX_PATH_LEN, CONFIG_EFFECT_NONE},
    {"log_file",      "log_file_path",     CONFIG_TARGET_PATHS,  CONFIG_VALUE_STRING,
     offsetof(PathConfig, log_file_path),       LLM_MAX_PATH_LEN, CONFIG_EFFECT_NONE}
};

void config_init_defaults(GPT2Config *model, TrainConfig *train,
                          SampleConfig *sample, PathConfig *paths) {
    if (model) {
        *model = (GPT2Config){
            .max_seq_len       = LLM_DEFAULT_MAX_SEQ_LEN,
            .vocab_size        = LLM_DEFAULT_VOCAB_SIZE,
            .padded_vocab_size = llm_pad_vocab_size(LLM_DEFAULT_VOCAB_SIZE,
                                                    LLM_VOCAB_ALIGN_SCRATCH),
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
            .epsilon           = LLM_DEFAULT_ADAM_EPSILON,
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
            .max_new_tokens    = LLM_DEFAULT_MAX_NEW_TOKENS,
            .top_k             = LLM_DEFAULT_TOP_K,
            .temperature       = LLM_DEFAULT_TEMPERATURE,
            .top_p             = LLM_DEFAULT_TOP_P,
            .seed              = LLM_DEFAULT_SAMPLE_SEED,
            .has_explicit_seed = false
        };
    }
    if (paths) {
        memset(paths, 0, sizeof(PathConfig));
        (void)llm_copy_str(paths->checkpoint_path, sizeof(paths->checkpoint_path),
                           LLM_DEFAULT_CHECKPOINT_PATH);
        (void)llm_copy_str(paths->stop_file_path, sizeof(paths->stop_file_path),
                           LLM_DEFAULT_STOP_FILE_PATH);
    }
}

static const ConfigKeySpec *find_config_spec(const char *key) {
    if (!key || key[0] == '\0') return NULL;
    size_t spec_count = sizeof(CONFIG_KEY_SPECS) / sizeof(CONFIG_KEY_SPECS[0]);
    for (size_t index = 0; index < spec_count; index++) {
        const ConfigKeySpec *spec = &CONFIG_KEY_SPECS[index];
        if (strcmp(key, spec->key) == 0 ||
            (spec->alias != NULL && strcmp(key, spec->alias) == 0)) {
            return spec;
        }
    }
    return NULL;
}

bool config_has_key(const char *key) {
    return find_config_spec(key) != NULL;
}

static void *select_target_group(ConfigTargetGroup group, GPT2Config *model,
                                 TrainConfig *train, SampleConfig *sample,
                                 PathConfig *paths) {
    switch (group) {
        case CONFIG_TARGET_MODEL:  return model;
        case CONFIG_TARGET_TRAIN:  return train;
        case CONFIG_TARGET_SAMPLE: return sample;
        case CONFIG_TARGET_PATHS:  return paths;
    }
    return NULL;
}

static LlmStatus parse_and_store_value(const ConfigKeySpec *spec, const char *value,
                                       void *group_base, uint64_t *out_u64) {
    if (!value) return LLM_STATUS_ERROR;
    char *field_ptr = (group_base != NULL) ? ((char *)group_base + spec->field_offset) : NULL;

    switch (spec->kind) {
        case CONFIG_VALUE_INT: {
            int parsed = 0;
            if (llm_parse_int(value, &parsed) != LLM_STATUS_OK) return LLM_STATUS_ERROR;
            if (field_ptr) *(int *)field_ptr = parsed;
            return LLM_STATUS_OK;
        }
        case CONFIG_VALUE_FLOAT: {
            float parsed = 0.0f;
            if (llm_parse_float(value, &parsed) != LLM_STATUS_OK) return LLM_STATUS_ERROR;
            if (field_ptr) *(float *)field_ptr = parsed;
            return LLM_STATUS_OK;
        }
        case CONFIG_VALUE_U64: {
            uint64_t parsed = 0;
            if (llm_parse_u64(value, &parsed) != LLM_STATUS_OK) return LLM_STATUS_ERROR;
            if (field_ptr) *(uint64_t *)field_ptr = parsed;
            *out_u64 = parsed;
            return LLM_STATUS_OK;
        }
        case CONFIG_VALUE_BOOL: {
            bool parsed = false;
            if (llm_parse_bool(value, &parsed) != LLM_STATUS_OK) return LLM_STATUS_ERROR;
            if (field_ptr) *(bool *)field_ptr = parsed;
            return LLM_STATUS_OK;
        }
        case CONFIG_VALUE_STRING: {
            if (strlen(value) >= spec->field_size) return LLM_STATUS_ERROR;
            if (field_ptr) return llm_copy_str(field_ptr, spec->field_size, value);
            return LLM_STATUS_OK;
        }
    }
    return LLM_STATUS_ERROR;
}

static void apply_config_side_effect(ConfigSideEffect effect, uint64_t parsed_u64,
                                     GPT2Config *model, SampleConfig *sample) {
    if (effect == CONFIG_EFFECT_PAD_VOCAB && model != NULL) {
        model->padded_vocab_size =
            llm_pad_vocab_size(model->vocab_size, LLM_VOCAB_ALIGN_SCRATCH);
    } else if (effect == CONFIG_EFFECT_TRAIN_SEED && sample != NULL) {
        if (!sample->has_explicit_seed) {
            sample->seed = parsed_u64;
        }
    } else if (effect == CONFIG_EFFECT_SAMPLE_SEED && sample != NULL) {
        sample->has_explicit_seed = true;
    }
}

LlmConfigStatus config_set_kv(const char *key, const char *value,
                              GPT2Config *model, TrainConfig *train,
                              SampleConfig *sample, PathConfig *paths) {
    const ConfigKeySpec *spec = find_config_spec(key);
    if (!spec) return LLM_CONFIG_UNKNOWN_KEY;

    void *group_base    = select_target_group(spec->group, model, train, sample, paths);
    uint64_t parsed_u64 = 0;
    if (parse_and_store_value(spec, value, group_base, &parsed_u64) != LLM_STATUS_OK) {
        return LLM_CONFIG_INVALID_VALUE;
    }
    apply_config_side_effect(spec->effect, parsed_u64, model, sample);
    return LLM_CONFIG_OK;
}

static LlmStatus parse_config_line(char *line_buffer, const char *filepath, int line_number,
                                   GPT2Config *model, TrainConfig *train,
                                   SampleConfig *sample, PathConfig *paths) {
    char *comment = strchr(line_buffer, '#');
    if (comment) *comment = '\0';

    char *trimmed = llm_str_trim(line_buffer);
    if (!trimmed || trimmed[0] == '\0') return LLM_STATUS_OK;

    char *equals_sign = strchr(trimmed, '=');
    if (!equals_sign) {
        fprintf(stderr, "[ERROR] %s:%d: expected 'key = value'\n", filepath, line_number);
        return LLM_STATUS_ERROR;
    }
    *equals_sign = '\0';

    char *key   = llm_str_trim(trimmed);
    char *value = llm_str_trim(equals_sign + 1);
    LlmConfigStatus status = config_set_kv(key, value, model, train, sample, paths);
    if (status == LLM_CONFIG_UNKNOWN_KEY) {
        fprintf(stderr, "[ERROR] %s:%d: unknown config key '%s'\n",
                filepath, line_number, key);
        return LLM_STATUS_ERROR;
    }
    if (status != LLM_CONFIG_OK) {
        fprintf(stderr, "[ERROR] %s:%d: invalid value '%s' for key '%s'\n",
                filepath, line_number, value, key);
        return LLM_STATUS_ERROR;
    }
    return LLM_STATUS_OK;
}

LlmStatus config_load_file(const char *filepath,
                           GPT2Config *model, TrainConfig *train,
                           SampleConfig *sample, PathConfig *paths) {
    if (!filepath || filepath[0] == '\0') return LLM_STATUS_ERROR;
    FILE *file = fopen(filepath, "r");
    if (!file) {
        fprintf(stderr, "[ERROR] Could not open config file '%s'.\n", filepath);
        return LLM_STATUS_ERROR;
    }

    char line_buffer[LLM_MAX_CONFIG_LINE_LEN];
    int  line_number = 0;

    while (fgets(line_buffer, sizeof(line_buffer), file) != NULL) {
        line_number++;
        size_t raw_length = strlen(line_buffer);
        if (raw_length == sizeof(line_buffer) - 1 &&
            line_buffer[raw_length - 1] != '\n' && !feof(file)) {
            fprintf(stderr, "[ERROR] %s:%d: line exceeds max length (%d)\n",
                    filepath, line_number, LLM_MAX_CONFIG_LINE_LEN - 1);
            fclose(file);
            return LLM_STATUS_ERROR;
        }
        if (parse_config_line(line_buffer, filepath, line_number,
                              model, train, sample, paths) != LLM_STATUS_OK) {
            fclose(file);
            return LLM_STATUS_ERROR;
        }
    }

    fclose(file);
    return LLM_STATUS_OK;
}
