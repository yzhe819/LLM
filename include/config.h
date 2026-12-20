#ifndef LLM_CONFIG_H
#define LLM_CONFIG_H

#include <stddef.h>
#include <stdint.h>

/*
 * Model hyperparameters matching karpathy/llm.c (GPT-2 architecture).
 *
 * Notice padded_vocab_size: GPT-2 has 50,257 real tokens, which is commonly
 * padded up to a multiple of 128 (50,304) for hardware-friendly matrix sizes.
 * Softmax and loss only ever touch [0, vocab_size), so padded slots never
 * affect model math or probabilities.
 */
typedef struct {
    int max_seq_len;       /* Maximum context length (e.g. 1024 for GPT-2)      */
    int vocab_size;        /* True vocabulary size (e.g. 50257 for GPT-2)       */
    int padded_vocab_size; /* Padded vocabulary size (>= vocab_size, e.g. 50304)*/
    int num_layers;        /* Number of transformer blocks (L)                  */
    int num_heads;         /* Number of attention heads per block (NH)          */
    int channels;          /* Embedding / hidden dimension (C); must div by NH  */
} GPT2Config;

/*
 * Training hyperparameters for AdamW and learning rate schedule.
 */
typedef struct {
    int   batch_size;       /* Sequences per step (B)                           */
    int   seq_len;          /* Tokens per sequence (T <= max_seq_len)           */
    int   max_steps;        /* Total training steps (0 = train until stopped)   */
    float learning_rate;    /* Peak learning rate                               */
    float min_learning_rate;/* Minimum LR at end of cosine decay                */
    int   warmup_steps;     /* Linear warmup steps (0 = constant LR)            */
    float beta1;            /* AdamW beta1 (default 0.9)                        */
    float beta2;            /* AdamW beta2 (default 0.999)                      */
    float eps;              /* AdamW numerical epsilon (default 1e-8)           */
    float weight_decay;     /* Decoupled weight decay (default 0.01)            */
    float max_grad_norm;    /* Global gradient norm clip (0 = disabled)         */
    int   val_every;        /* Run validation every N steps (0 = disabled)      */
    int   val_batches;      /* Number of batches to average for validation loss */
    int   sample_every;     /* Generate a sample every N steps (0 = disabled)   */
    int   sample_tokens;    /* Tokens to generate when sampling                 */
    int   save_every;       /* Auto-save resumable checkpoint every N steps     */
    uint64_t seed;          /* Random seed for weight init and sampling         */
} TrainConfig;

/*
 * Text generation (sampling) hyperparameters.
 */
typedef struct {
    int   max_new_tokens;   /* Maximum number of tokens to generate             */
    float temperature;      /* 0.0 = greedy argmax, 1.0 = unmodified softmax    */
    int   top_k;            /* 0 = disabled, >0 = sample from top K logits      */
    float top_p;            /* 1.0 = disabled, (0,1) = nucleus sampling         */
    uint64_t seed;          /* Random seed for reproducible sampling            */
} SampleConfig;

/* Helper to round vocab_size up to a multiple of `align` (e.g., 128). */
static inline int llm_pad_vocab_size(int vocab_size, int align) {
    if (align <= 1) return vocab_size;
    return ((vocab_size + align - 1) / align) * align;
}

/* Returns 1 if config is structurally valid, 0 otherwise. */
static inline int gpt2_config_is_valid(const GPT2Config *cfg) {
    if (!cfg) return 0;
    if (cfg->max_seq_len <= 0 || cfg->vocab_size <= 0) return 0;
    if (cfg->padded_vocab_size < cfg->vocab_size) return 0;
    if (cfg->num_layers <= 0 || cfg->num_heads <= 0 || cfg->channels <= 0) return 0;
    if (cfg->channels % cfg->num_heads != 0) return 0;
    return 1;
}

#endif /* LLM_CONFIG_H */
