#ifndef LLM_CONSTANTS_H
#define LLM_CONSTANTS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Central constants: wire protocol signatures, limits, math, and defaults. */
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
#error "Binary .bin/.ckpt I/O requires a little-endian host."
#endif

/* Unified engine return status across fallible C11 routines. */
typedef enum {
    LLM_STATUS_OK    = 0,
    LLM_STATUS_ERROR = -1
} LlmStatus;

/* Loss sentinel for evaluation-free forward passes or missing validation steps. */
#define LLM_LOSS_NONE                       (-1.0f)

static inline bool llm_loss_is_valid(float loss) {
    return loss >= 0.0f;
}

/* Filesystem, buffer limits, CLI formatting & physical units */
#define LLM_MAX_PATH_LEN                    1024
#define LLM_TEMP_FILE_SUFFIX                ".tmp"
#define LLM_TEMP_SUFFIX_MAX_LEN             16
#define LLM_MAX_TEMP_PATH_LEN               (LLM_MAX_PATH_LEN + LLM_TEMP_SUFFIX_MAX_LEN)
#define LLM_MAX_PROMPT_LEN                  2048
#define LLM_MAX_PROMPT_TOKENS               1024
#define LLM_MAX_CONFIG_LINE_LEN             1024
#define LLM_MAX_CONFIG_KEY_LEN              64
#define LLM_CLI_LONG_FLAG_PREFIX_LEN        2
#define LLM_CLI_SEPARATOR_LINE \
    "------------------------------------------------------------------------"
#define LLM_DIR_PERMISSIONS                 0755
#define LLM_PARSE_BASE_DECIMAL              10
#define LLM_BYTES_PER_MB                    (1024.0 * 1024.0)
#define LLM_MS_PER_SEC                      1000.0
#define LLM_NS_TO_SEC                       1e-9

/* Safety upper bounds */
#define LLM_MAX_ALLOWED_VOCAB               1000000
#define LLM_MAX_ALLOWED_SEQ_LEN             131072
#define LLM_MAX_ALLOWED_LAYERS              256
#define LLM_MAX_ALLOWED_CHANNELS            65536
#define LLM_MAX_ALLOWED_BATCH               65536
#define LLM_MAX_MERGES_PER_VOCAB            2
#define LLM_MAX_ALLOWED_MERGES              (LLM_MAX_MERGES_PER_VOCAB * LLM_MAX_ALLOWED_VOCAB)
#define LLM_CHECKPOINT_META_BYTES \
    (sizeof(float) + sizeof(uint32_t) + 2 * sizeof(uint64_t))

/* karpathy/llm.c binary wire protocol signatures (100% disk-compatible) */
#define LLM_HEADER_INTS                     256
#define LLMC_MODEL_MAGIC                    20240326
#define LLMC_MODEL_VERSION_V1               1
#define LLMC_MODEL_VERSION                  3
#define LLM_CKPT_MAGIC                      20240327
#define LLM_CKPT_VERSION                    1
#define LLMC_TOKENIZER_MAGIC                20240328
#define LLMC_TOKENIZER_VERSION_V1           1
#define LLMC_TOKENIZER_VERSION_V2           2
#define LLMC_GPT2_EOT_TOKEN                 50256
#define LLMC_DATA_MAGIC                     20240520
#define LLMC_DATA_VERSION                   1

/* Typed 256-int header slot indices per binary file format (zero slot collisions) */
typedef enum {
    LLM_MODEL_HDR_MAGIC        = 0,
    LLM_MODEL_HDR_VERSION      = 1,
    LLM_MODEL_HDR_MAX_SEQ_LEN  = 2,
    LLM_MODEL_HDR_VOCAB_SIZE   = 3,
    LLM_MODEL_HDR_NUM_LAYERS   = 4,
    LLM_MODEL_HDR_NUM_HEADS    = 5,
    LLM_MODEL_HDR_CHANNELS     = 6,
    LLM_MODEL_HDR_PADDED_VOCAB = 7
} LlmModelHeaderSlot;

typedef enum {
    LLM_CKPT_HDR_MAGIC         = 0,
    LLM_CKPT_HDR_VERSION       = 1,
    LLM_CKPT_HDR_MAX_SEQ_LEN   = 2,
    LLM_CKPT_HDR_VOCAB_SIZE    = 3,
    LLM_CKPT_HDR_NUM_LAYERS    = 4,
    LLM_CKPT_HDR_NUM_HEADS     = 5,
    LLM_CKPT_HDR_CHANNELS      = 6,
    LLM_CKPT_HDR_PADDED_VOCAB  = 7,
    LLM_CKPT_HDR_STEP          = 8,
    LLM_CKPT_HDR_HAS_OPTIMIZER = 9
} LlmCheckpointHeaderSlot;

typedef enum {
    LLM_DATA_HDR_MAGIC         = 0,
    LLM_DATA_HDR_VERSION       = 1,
    LLM_DATA_HDR_NUM_TOKENS    = 2
} LlmDatasetHeaderSlot;

typedef enum {
    LLM_TOK_HDR_MAGIC          = 0,
    LLM_TOK_HDR_VERSION        = 1,
    LLM_TOK_HDR_VOCAB_SIZE     = 2,
    LLM_TOK_HDR_EOT_TOKEN      = 3
} LlmTokenizerHeaderSlot;

/* GPT-2 tensor layout & interleaved QKV lanes */
#define LLM_QKV_FACTOR                      3
#define LLM_MLP_EXPANSION                   4
#define LLM_VOCAB_ALIGN_SCRATCH             64
#define LLM_VOCAB_ALIGN_GPT2                128
#define LLM_INFER_BATCH_ONE                 1
#define LLM_INFER_SEQ_ONE                   1
#define LLM_CAUSAL_TARGET_OFFSET            1

typedef enum {
    LLM_QKV_QUERY = 0,
    LLM_QKV_KEY   = 1,
    LLM_QKV_VALUE = 2
} LlmQkvPart;

/* Exact 16-slot parameter order matching karpathy/llm.c .bin v3 wire layout */
typedef enum {
    LLM_PARAM_TOKEN_EMBEDDING    = 0,
    LLM_PARAM_POSITION_EMBEDDING = 1,
    LLM_PARAM_ATTN_NORM_WEIGHT   = 2,
    LLM_PARAM_ATTN_NORM_BIAS     = 3,
    LLM_PARAM_QKV_WEIGHT         = 4,
    LLM_PARAM_QKV_BIAS           = 5,
    LLM_PARAM_ATTN_PROJ_WEIGHT   = 6,
    LLM_PARAM_ATTN_PROJ_BIAS     = 7,
    LLM_PARAM_MLP_NORM_WEIGHT    = 8,
    LLM_PARAM_MLP_NORM_BIAS      = 9,
    LLM_PARAM_MLP_UP_WEIGHT      = 10,
    LLM_PARAM_MLP_UP_BIAS        = 11,
    LLM_PARAM_MLP_DOWN_WEIGHT    = 12,
    LLM_PARAM_MLP_DOWN_BIAS      = 13,
    LLM_PARAM_FINAL_NORM_WEIGHT  = 14,
    LLM_PARAM_FINAL_NORM_BIAS    = 15,
    LLM_NUM_PARAMETER_TENSORS    = 16
} LlmParamSlot;

/* Math, initialization, numerical stability & PRNG constants */
#define LLM_PI                              3.14159265358979323846
#define LLM_TWO_PI                          (2.0 * LLM_PI)
#define LLM_LAYERNORM_EPSILON               1e-5f
#define LLM_GELU_HALF                       0.5f
#define LLM_GELU_SCALING_FACTOR             0.7978845608028654f
#define LLM_GELU_CUBIC_COEFF                0.044715f
#define LLM_CUBIC_DERIV_COEFF               3.0f
#define LLM_COSINE_HALF                     0.5f
#define LLM_RESIDUAL_PATHS_PER_BLOCK        2.0f
#define LLM_LOSS_PROB_EPSILON               1e-30f
#define LLM_GRAD_CLIP_EPSILON               1e-6f
#define LLM_INIT_WEIGHT_STD                 0.02f
#define LLM_INIT_POSITION_STD               0.01f
#define LLM_INIT_LAYERNORM_WEIGHT           1.0f

#define LLM_RNG_FALLBACK_SEED               0x9E3779B97F4A7C15ULL
#define LLM_RNG_MULTIPLIER                  0x2545F4914F6CDD1DULL
#define LLM_RNG_SHIFT_1                     12
#define LLM_RNG_SHIFT_2                     25
#define LLM_RNG_SHIFT_3                     27
#define LLM_RNG_OUT_SHIFT                   32
#define LLM_RNG_F32_SHIFT                   8
#define LLM_RNG_F32_SCALE                   16777216.0f
#define LLM_RNG_BOX_MULLER_EPSILON          1e-7f
#define LLM_RNG_BOX_MULLER_LOG_SCALE        (-2.0f)

#define LLM_SIGNAL_EXIT_BASE                128
#define LLM_RESUME_HINT_EXTRA_STEPS         100

/* Threading, kernel tiling, KV cache, sampler & tokenizer/BPE constants */
#define LLM_ENV_NUM_THREADS                 "LLM_NUM_THREADS"
#define LLM_PARALLEL_MAX_THREADS            16
#define LLM_PARALLEL_MIN_CHUNKS             2
#define LLM_PARALLEL_MIN_TOKENS             16
#define LLM_PARALLEL_MIN_ELEMENTS           8192
#define LLM_MATMUL_TILE_ROWS                8
#define LLM_MATMUL_BACKWARD_FALLBACK_GRAIN  8
#define LLM_VECTOR_TILE_SIZE                256
#define LLM_LAYERNORM_GRAD_VECS_PER_WORKER  2
#define LLM_LAYERNORM_STACK_MAX_CHANNELS    512
#define LLM_ATTENTION_BLAS_MIN_SEQ_LEN      32
#define LLM_ATTENTION_MIN_PARALLEL_HEADS    2
#define LLM_ATTENTION_MIN_PARALLEL_SEQ_LEN  32
#define LLM_KV_CACHE_NUM_SLICES             11
#define LLM_SAMPLER_FAST_TOPK_LIMIT         64

#define LLM_TOKEN_ID_NONE                   (-1)
#define LLM_FALLBACK_EOT_TOKEN              0
#define LLM_ASCII_CONTROL_LIMIT             0x20U
#define LLM_ASCII_DEL_BYTE                  0x7FU

#define LLM_BPE_BYTE_VOCAB                  256
#define LLM_BPE_UNICODE_TABLE_SIZE          (2 * LLM_BPE_BYTE_VOCAB)
#define LLM_BPE_HASH_MIN_CAPACITY           64
#define LLM_BPE_HASH_LOAD_SLACK             16
#define LLM_BPE_HASH_LOAD_FACTOR            2
#define LLM_BPE_HASH_EMPTY_VALUE            (-1)
#define LLM_BPE_PAIR_LEN_PREFIX_BYTES       1
#define LLM_BPE_MAX_SYMBOL_BYTES            255
#define LLM_BPE_PAIR_KEY_BUFFER_LEN \
    (LLM_BPE_PAIR_LEN_PREFIX_BYTES + 2 * LLM_BPE_MAX_SYMBOL_BYTES)
#define LLM_BPE_FNV1A_OFFSET_BASIS          14695981039346656037ULL
#define LLM_BPE_FNV1A_PRIME                 1099511628211ULL
#define LLM_BPE_MAX_WORD_BYTES              512
#define LLM_BPE_MAX_LINE_LEN                4096
#define LLM_BPE_RANK_NONE                   INT32_MAX

#define LLM_GPT2_PRINTABLE_ASCII_FIRST      0x21
#define LLM_GPT2_PRINTABLE_ASCII_LAST       0x7E
#define LLM_GPT2_PRINTABLE_LATIN1_A_FIRST   0xA1
#define LLM_GPT2_PRINTABLE_LATIN1_A_LAST    0xAC
#define LLM_GPT2_PRINTABLE_LATIN1_B_FIRST   0xAE
#define LLM_GPT2_PRINTABLE_LATIN1_B_LAST    0xFF

#define LLM_UTF8_ASCII_MASK                 0x80U
#define LLM_UTF8_2BYTE_MASK                 0xE0U
#define LLM_UTF8_2BYTE_PREFIX               0xC0U
#define LLM_UTF8_2BYTE_LEAD_VALUE_MASK      0x1FU
#define LLM_UTF8_CONT_MASK                  0xC0U
#define LLM_UTF8_CONT_PREFIX                0x80U
#define LLM_UTF8_CONT_VALUE_MASK            0x3FU
#define LLM_UTF8_CONT_SHIFT                 6

/* Default runtime paths & hyperparameters */
#define LLM_DEFAULT_CONFIG_PATH             "configs/default.conf"
#define LLM_DEFAULT_CHECKPOINT_PATH         "checkpoints/latest.ckpt"
#define LLM_DEFAULT_STOP_FILE_PATH          "checkpoints/STOP"

#define LLM_DEFAULT_MAX_SEQ_LEN             256
#define LLM_DEFAULT_VOCAB_SIZE              256
#define LLM_DEFAULT_NUM_LAYERS              4
#define LLM_DEFAULT_NUM_HEADS               4
#define LLM_DEFAULT_CHANNELS                128

#define LLM_DEFAULT_BATCH_SIZE              4
#define LLM_DEFAULT_SEQ_LEN                 64
#define LLM_DEFAULT_GRAD_ACCUM              1
#define LLM_DEFAULT_MAX_STEPS               100
#define LLM_DEFAULT_LEARNING_RATE           3e-4f
#define LLM_DEFAULT_MIN_LR                  3e-5f
#define LLM_DEFAULT_WARMUP_STEPS            10
#define LLM_DEFAULT_BETA1                   0.9f
#define LLM_DEFAULT_BETA2                   0.999f
#define LLM_DEFAULT_ADAM_EPSILON            1e-8f
#define LLM_DEFAULT_WEIGHT_DECAY            0.01f
#define LLM_DEFAULT_MAX_GRAD_NORM           1.0f
#define LLM_DEFAULT_VAL_EVERY               20
#define LLM_DEFAULT_VAL_BATCHES             4
#define LLM_DEFAULT_SAMPLE_EVERY            0
#define LLM_DEFAULT_SAMPLE_TOKENS           64
#define LLM_DEFAULT_SAVE_EVERY              25
#define LLM_DEFAULT_SHUFFLE                 false
#define LLM_DEFAULT_TRAIN_SEED              1337ULL

#define LLM_DEFAULT_MAX_NEW_TOKENS          128
#define LLM_DEFAULT_TEMPERATURE             0.8f
#define LLM_DEFAULT_TOP_K                   40
#define LLM_DEFAULT_TOP_P                   0.95f
#define LLM_DEFAULT_SAMPLE_SEED             42ULL

#endif /* LLM_CONSTANTS_H */
