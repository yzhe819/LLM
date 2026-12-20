#ifndef LLM_CONFIG_H
#define LLM_CONFIG_H

#include <stddef.h>
#include <stdint.h>
#include "constants.h"

/*
 * Configuration Structs & Config File Loader (configs/default.conf)
 */

typedef struct {
    int max_seq_len;       /* Maximum context length (e.g. 1024 for GPT-2)       */
    int vocab_size;        /* True vocabulary size (e.g. 50257 for GPT-2)        */
    int padded_vocab_size; /* Padded vocabulary size (>= vocab_size, e.g. 50304) */
    int num_layers;        /* Number of transformer blocks (L)                   */
    int num_heads;         /* Number of attention heads per block (NH)           */
    int channels;          /* Embedding / hidden dimension (C); must div by NH   */
} GPT2Config;

typedef struct {
    int      batch_size;        /* Sequences per micro-batch (B)                 */
    int      seq_len;           /* Tokens per sequence (T <= max_seq_len)        */
    int      grad_accum_steps;  /* Micro-batches accumulated per optimizer step  */
    int      max_steps;         /* Total steps (0 = train until Ctrl+C)          */
    float    learning_rate;     /* Peak learning rate                            */
    float    min_learning_rate; /* Minimum LR at end of cosine decay             */
    int      warmup_steps;      /* Linear warmup steps (0 = constant LR)         */
    float    beta1;             /* AdamW beta1                                   */
    float    beta2;             /* AdamW beta2                                   */
    float    eps;               /* AdamW epsilon                                 */
    float    weight_decay;      /* Decoupled weight decay                        */
    float    max_grad_norm;     /* Global gradient norm clip (0 = disabled)      */
    int      val_every;         /* Run validation every N steps (0 = disabled)   */
    int      val_batches;       /* Batches averaged per validation run           */
    int      sample_every;      /* Sample text every N steps (0 = disabled)      */
    int      sample_tokens;     /* Tokens generated per periodic sample          */
    int      save_every;        /* Auto-save resumable .ckpt every N steps       */
    int      shuffle;           /* 1 = shuffle batches each epoch, 0 = sequential */
    uint64_t seed;              /* Random seed                                   */
} TrainConfig;

typedef struct {
    int      max_new_tokens;    /* Maximum tokens to generate                    */
    float    temperature;       /* 0.0 = greedy argmax, >0 = softmax temperature */
    int      top_k;             /* 0 = disabled, >0 = top-K truncation           */
    float    top_p;             /* 1.0 = disabled, (0,1) = nucleus truncation    */
    uint64_t seed;              /* Random seed                                   */
} SampleConfig;

typedef struct {
    char model_path[LLM_MAX_PATH_LEN];
    char resume_path[LLM_MAX_PATH_LEN];
    char train_data_path[LLM_MAX_PATH_LEN];
    char val_data_path[LLM_MAX_PATH_LEN];
    char tokenizer_path[LLM_MAX_PATH_LEN];
    char merges_path[LLM_MAX_PATH_LEN];
    char checkpoint_path[LLM_MAX_PATH_LEN];
    char export_path[LLM_MAX_PATH_LEN];
    char stop_file_path[LLM_MAX_PATH_LEN];
    char log_file_path[LLM_MAX_PATH_LEN];
} PathConfig;

/* Round vocab_size up to a multiple of `align`. */
static inline int llm_pad_vocab_size(int vocab_size, int align) {
    if (align <= 1) return vocab_size;
    return ((vocab_size + align - 1) / align) * align;
}

/* Returns 1 if model config is structurally valid and within safe bounds, 0 otherwise. */
static inline int gpt2_config_is_valid(const GPT2Config *cfg) {
    if (!cfg) return 0;
    if (cfg->max_seq_len <= 0 || cfg->max_seq_len > LLM_MAX_ALLOWED_SEQ_LEN) return 0;
    if (cfg->vocab_size <= 0 || cfg->vocab_size > LLM_MAX_ALLOWED_VOCAB) return 0;
    if (cfg->padded_vocab_size < cfg->vocab_size ||
        cfg->padded_vocab_size > LLM_MAX_ALLOWED_VOCAB + LLM_VOCAB_ALIGN_GPT2) return 0;
    if (cfg->num_layers <= 0 || cfg->num_layers > LLM_MAX_ALLOWED_LAYERS) return 0;
    if (cfg->num_heads <= 0 || cfg->channels <= 0 ||
        cfg->channels > LLM_MAX_ALLOWED_CHANNELS) return 0;
    if (cfg->channels % cfg->num_heads != 0) return 0;
    return 1;
}

/* Initialize all config structs from constants.h defaults (NULL pointers skipped). */
void config_init_defaults(GPT2Config *model, TrainConfig *train,
                          SampleConfig *sample, PathConfig *paths);

/*
 * Load key=value settings from a text config file (e.g. configs/default.conf).
 * Supports `#` comments and blank lines. Returns 0 on success, -1 on error.
 */
int config_load_file(const char *filepath, GPT2Config *model, TrainConfig *train,
                     SampleConfig *sample, PathConfig *paths);

#endif /* LLM_CONFIG_H */
