#ifndef LLM_CONFIG_H
#define LLM_CONFIG_H

#include <stdint.h>
#include "constants.h"

typedef struct {
    int max_seq_len, vocab_size, padded_vocab_size;
    int num_layers, num_heads, channels;
} GPT2Config;

typedef struct {
    int      batch_size, seq_len, grad_accum_steps, max_steps;
    float    learning_rate, min_learning_rate;
    int      warmup_steps;
    float    beta1, beta2, eps, weight_decay, max_grad_norm;
    int      val_every, val_batches, sample_every, sample_tokens, save_every, shuffle;
    uint64_t seed;
} TrainConfig;

typedef struct {
    int      max_new_tokens, top_k;
    float    temperature, top_p;
    uint64_t seed;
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

static inline int llm_pad_vocab_size(int vocab_size, int align) {
    return (align <= 1) ? vocab_size : ((vocab_size + align - 1) / align) * align;
}

static inline int gpt2_config_is_valid(const GPT2Config *c) {
    return c && c->max_seq_len > 0 && c->max_seq_len <= LLM_MAX_ALLOWED_SEQ_LEN &&
           c->vocab_size > 0 && c->vocab_size <= LLM_MAX_ALLOWED_VOCAB &&
           c->padded_vocab_size >= c->vocab_size &&
           c->padded_vocab_size <= LLM_MAX_ALLOWED_VOCAB + LLM_VOCAB_ALIGN_GPT2 &&
           c->num_layers > 0 && c->num_layers <= LLM_MAX_ALLOWED_LAYERS &&
           c->num_heads > 0 && c->channels > 0 && c->channels <= LLM_MAX_ALLOWED_CHANNELS &&
           (c->channels % c->num_heads == 0);
}

void config_init_defaults(GPT2Config *model, TrainConfig *train,
                          SampleConfig *sample, PathConfig *paths);
/* Apply one key=value setting (val==NULL probes key existence): 0=ok, 1=unknown key, -1=bad val. */
int  config_set_kv(const char *key, const char *val, GPT2Config *model,
                   TrainConfig *train, SampleConfig *sample, PathConfig *paths);
int  config_load_file(const char *filepath, GPT2Config *model, TrainConfig *train,
                      SampleConfig *sample, PathConfig *paths);

#endif /* LLM_CONFIG_H */
