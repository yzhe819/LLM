#ifndef LLM_CONFIG_H
#define LLM_CONFIG_H

#include <stdbool.h>
#include <stdint.h>
#include "constants.h"

/* Key-value configuration mutation status. */
typedef enum {
    LLM_CONFIG_OK            = 0,
    LLM_CONFIG_UNKNOWN_KEY   = 1,
    LLM_CONFIG_INVALID_VALUE = -1
} LlmConfigStatus;

/* GPT-2 model architecture dimensions. */
typedef struct {
    int max_seq_len;       /* Maximum context window length                        */
    int vocab_size;        /* Active vocabulary token count                        */
    int padded_vocab_size; /* SIMD/BLAS-aligned vocabulary size (>= vocab_size)    */
    int num_layers;        /* Transformer block count                              */
    int num_heads;         /* Attention heads per block                            */
    int channels;          /* Hidden embedding width (divisible by num_heads)      */
} GPT2Config;

/* Training & AdamW optimizer hyperparameters. */
typedef struct {
    int      batch_size;        /* Micro-batch sequence count                      */
    int      seq_len;           /* Tokens per sequence (<= max_seq_len)            */
    int      grad_accum_steps;  /* Micro-batches accumulated per optimizer update  */
    int      max_steps;         /* Total optimizer steps (0 = run until Ctrl+C)    */
    float    learning_rate;     /* Peak learning rate                              */
    float    min_learning_rate; /* Cosine-decay floor learning rate                */
    int      warmup_steps;      /* Linear warmup steps                             */
    float    beta1;             /* AdamW first-moment exponential decay            */
    float    beta2;             /* AdamW second-moment exponential decay           */
    float    epsilon;           /* AdamW denominator stability epsilon             */
    float    weight_decay;      /* Decoupled weight decay on 2D weights/embeddings */
    float    max_grad_norm;     /* Global L2 gradient clip threshold (0 = off)     */
    int      val_every;         /* Validation step interval (0 = off)              */
    int      val_batches;       /* Micro-batches averaged per validation           */
    int      sample_every;      /* Text generation step interval (0 = off)         */
    int      sample_tokens;     /* Tokens generated per training sample            */
    int      save_every;        /* Auto-checkpoint step interval (0 = off)         */
    bool     shuffle;           /* Deterministic per-epoch batch shuffling         */
    uint64_t seed;              /* Deterministic training RNG seed                 */
} TrainConfig;

/* Autoregressive text generation hyperparameters. */
typedef struct {
    int      max_new_tokens;    /* Maximum tokens to generate                      */
    int      top_k;             /* Top-K candidate filter (0 = off)                */
    float    temperature;       /* Softmax temperature (<= 0 = greedy argmax)      */
    float    top_p;             /* Nucleus probability cutoff in (0, 1) (1.0 = off)*/
    uint64_t seed;              /* Sampling RNG seed                               */
    bool     has_explicit_seed; /* Guards explicit sample_seed against train seed  */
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

static inline int llm_pad_vocab_size(int vocab_size, int alignment) {
    if (alignment <= 1) return vocab_size;
    return ((vocab_size + alignment - 1) / alignment) * alignment;
}

static inline bool gpt2_config_is_valid(const GPT2Config *config) {
    if (!config) return false;
    if (config->max_seq_len <= 0 || config->max_seq_len > LLM_MAX_ALLOWED_SEQ_LEN) {
        return false;
    }
    if (config->vocab_size <= 0 || config->vocab_size > LLM_MAX_ALLOWED_VOCAB) {
        return false;
    }
    if (config->padded_vocab_size < config->vocab_size) {
        return false;
    }
    if (config->padded_vocab_size > LLM_MAX_ALLOWED_VOCAB + LLM_VOCAB_ALIGN_GPT2) {
        return false;
    }
    if (config->num_layers <= 0 || config->num_layers > LLM_MAX_ALLOWED_LAYERS) {
        return false;
    }
    if (config->num_heads <= 0 || config->channels <= 0 ||
        config->channels > LLM_MAX_ALLOWED_CHANNELS) {
        return false;
    }
    return (config->channels % config->num_heads) == 0;
}

void            config_init_defaults(GPT2Config *model, TrainConfig *train,
                                     SampleConfig *sample, PathConfig *paths);
bool            config_has_key(const char *key);
LlmConfigStatus config_set_kv(const char *key, const char *value,
                              GPT2Config *model, TrainConfig *train,
                              SampleConfig *sample, PathConfig *paths);
LlmStatus       config_load_file(const char *filepath,
                                 GPT2Config *model, TrainConfig *train,
                                 SampleConfig *sample, PathConfig *paths);

#endif /* LLM_CONFIG_H */
