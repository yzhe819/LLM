#ifndef LLM_CONFIG_H
#define LLM_CONFIG_H

#include <stdint.h>
#include "constants.h"

/* Model architecture dimensions. */
typedef struct {
    int max_seq_len;        /* Maximum context length (maxT)              */
    int vocab_size;         /* Real vocabulary size (V)                   */
    int padded_vocab_size;  /* Aligned vocabulary size (Vp >= V)          */
    int num_layers;         /* Transformer block count (L)                */
    int num_heads;          /* Attention heads per block (NH)             */
    int channels;           /* Hidden width (C); must be divisible by NH  */
} GPT2Config;

/* Training & optimizer hyperparameters. */
typedef struct {
    int      batch_size;        /* Micro-batch sequences (B)              */
    int      seq_len;           /* Sequence length per step (T <= maxT)   */
    int      grad_accum_steps;  /* Micro-batches per optimizer update     */
    int      max_steps;         /* Total steps (0 = run until Ctrl+C)     */
    float    learning_rate;     /* Peak learning rate                     */
    float    min_learning_rate; /* Cosine-decay floor                     */
    int      warmup_steps;      /* Linear warmup steps                    */
    float    beta1;             /* AdamW first-moment decay               */
    float    beta2;             /* AdamW second-moment decay              */
    float    eps;               /* AdamW denominator epsilon              */
    float    weight_decay;      /* Decoupled weight decay (2D weights)    */
    float    max_grad_norm;     /* Global L2 clip norm (0 = off)          */
    int      val_every;         /* Validation interval (0 = off)          */
    int      val_batches;       /* Batches averaged per validation        */
    int      sample_every;      /* Sample text interval (0 = off)         */
    int      sample_tokens;     /* Tokens generated per sample            */
    int      save_every;        /* Auto-checkpoint interval               */
    int      shuffle;           /* 1 = epoch shuffle, 0 = sequential      */
    uint64_t seed;              /* Deterministic RNG seed                 */
} TrainConfig;

/* Autoregressive text generation hyperparameters. */
typedef struct {
    int      max_new_tokens;    /* Maximum tokens to generate             */
    int      top_k;             /* Top-K filter (0 = off)                 */
    float    temperature;       /* Softmax temperature (0 = greedy)       */
    float    top_p;             /* Nucleus cutoff in (0, 1) (1.0 = off)   */
    uint64_t seed;              /* Sampling RNG seed                      */
} SampleConfig;

/* File paths configured via configs/default.conf or CLI flags. */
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

static inline int llm_pad_vocab_size(int vocab_size, int align) {
    if (align <= 1) return vocab_size;
    return ((vocab_size + align - 1) / align) * align;
}

static inline int gpt2_config_is_valid(const GPT2Config *c) {
    if (!c) return 0;
    if (c->max_seq_len <= 0 || c->max_seq_len > LLM_MAX_ALLOWED_SEQ_LEN) return 0;
    if (c->vocab_size <= 0 || c->vocab_size > LLM_MAX_ALLOWED_VOCAB) return 0;
    if (c->padded_vocab_size < c->vocab_size) return 0;
    if (c->padded_vocab_size > LLM_MAX_ALLOWED_VOCAB + LLM_VOCAB_ALIGN_GPT2) return 0;
    if (c->num_layers <= 0 || c->num_layers > LLM_MAX_ALLOWED_LAYERS) return 0;
    if (c->num_heads <= 0 || c->channels <= 0 || c->channels > LLM_MAX_ALLOWED_CHANNELS) return 0;
    return (c->channels % c->num_heads) == 0;
}

void config_init_defaults(GPT2Config *model, TrainConfig *train,
                          SampleConfig *sample, PathConfig *paths);

/* Apply one key=value setting (val == NULL probes key existence): 0=ok, 1=unknown, -1=bad value. */
int  config_set_kv(const char *key, const char *val, GPT2Config *model,
                   TrainConfig *train, SampleConfig *sample, PathConfig *paths);

int  config_load_file(const char *filepath, GPT2Config *model, TrainConfig *train,
                      SampleConfig *sample, PathConfig *paths);

#endif /* LLM_CONFIG_H */
