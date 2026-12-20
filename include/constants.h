#ifndef LLM_CONSTANTS_H
#define LLM_CONSTANTS_H

/*
 * Central Constants File (Single Source of Truth)
 *
 * All binary protocol signatures, header field indices, buffer limits,
 * numerical constants, weight initialization scales, and default
 * hyperparameters live here so no magic numbers are hardcoded in src/.
 */

/* --------------------------------------------------------------------------
 * 1. Buffer Limits, Permissions & Units
 * -------------------------------------------------------------------------- */
#define LLM_MAX_PATH_LEN             1024
#define LLM_MAX_TMP_PATH_LEN         (LLM_MAX_PATH_LEN + 16)
#define LLM_MAX_PROMPT_LEN           2048
#define LLM_MAX_PROMPT_TOKENS        1024
#define LLM_MAX_CONFIG_LINE_LEN      1024
#define LLM_DIR_PERMS                0755
#define LLM_BYTES_PER_MB             (1024.0 * 1024.0)
#define LLM_MS_PER_SEC               1000.0
#define LLM_NS_TO_SEC                1e-9

#define LLM_MAX_ALLOWED_VOCAB        1000000
#define LLM_MAX_ALLOWED_SEQ_LEN      131072
#define LLM_MAX_ALLOWED_LAYERS       256
#define LLM_MAX_ALLOWED_CHANNELS     65536
#define LLM_CKPT_META_BYTES          24

/* --------------------------------------------------------------------------
 * 2. karpathy/llm.c Binary Format Protocol & Header Indices
 * -------------------------------------------------------------------------- */
#define LLM_HEADER_INTS              256

/* Pure weights (.bin) — compatible with karpathy/llm.c */
#define LLMC_MODEL_MAGIC             20240326
#define LLMC_MODEL_VERSION_V1        1
#define LLMC_MODEL_VERSION           3

/* Full resumable training checkpoint (.ckpt) */
#define LLM_CKPT_MAGIC               20240327
#define LLM_CKPT_VERSION             1

/* Binary tokenizer (tokenizer.bin) */
#define LLMC_TOKENIZER_MAGIC         20240328
#define LLMC_TOKENIZER_VERSION_V1    1
#define LLMC_TOKENIZER_VERSION_V2    2
#define LLMC_GPT2_EOT_TOKEN          50256

/* Binary token dataset shard (.bin) */
#define LLMC_DATA_MAGIC              20240520
#define LLMC_DATA_VERSION            1

/* Header array indices (shared across .bin, .ckpt, tokenizer, dataset) */
enum {
    HDR_MAGIC            = 0,
    HDR_VERSION          = 1,
    /* Model & Checkpoint header indices */
    HDR_MAX_SEQ_LEN      = 2,
    HDR_VOCAB_SIZE       = 3,
    HDR_NUM_LAYERS       = 4,
    HDR_NUM_HEADS        = 5,
    HDR_CHANNELS         = 6,
    HDR_PADDED_VOCAB     = 7,
    HDR_CKPT_STEP        = 8,
    HDR_CKPT_HAS_OPT     = 9,
    /* Dataset shard header indices */
    HDR_DATA_NUM_TOKENS  = 2,
    /* Tokenizer header indices */
    HDR_TOK_VOCAB_SIZE   = 2,
    HDR_TOK_EOT_TOKEN    = 3
};

/* --------------------------------------------------------------------------
 * 3. GPT-2 Architecture & Tensor Layout Constants
 * -------------------------------------------------------------------------- */
#define LLM_QKV_FACTOR               3
#define LLM_MLP_EXPANSION            4
#define LLM_VOCAB_ALIGN_SCRATCH      64
#define LLM_VOCAB_ALIGN_GPT2         128

typedef enum {
    PARAM_IDX_WTE      = 0,
    PARAM_IDX_WPE      = 1,
    PARAM_IDX_LN1W     = 2,
    PARAM_IDX_LN1B     = 3,
    PARAM_IDX_QKVW     = 4,
    PARAM_IDX_QKVB     = 5,
    PARAM_IDX_ATTPROJW = 6,
    PARAM_IDX_ATTPROJB = 7,
    PARAM_IDX_LN2W     = 8,
    PARAM_IDX_LN2B     = 9,
    PARAM_IDX_FCW      = 10,
    PARAM_IDX_FCB      = 11,
    PARAM_IDX_FCPROJW  = 12,
    PARAM_IDX_FCPROJB  = 13,
    PARAM_IDX_LNFW     = 14,
    PARAM_IDX_LNFB     = 15,
    NUM_PARAMETER_TENSORS = 16
} ParamTensorIndex;

/* --------------------------------------------------------------------------
 * 4. Mathematical, Numerical & PRNG Constants
 * -------------------------------------------------------------------------- */
#define LLM_PI                       3.14159265358979323846
#define LLM_LAYERNORM_EPS            1e-5f
#define LLM_GELU_SCALING_FACTOR      0.7978845608028654f  /* sqrt(2 / pi) */
#define LLM_GELU_CUBIC_COEFF         0.044715f
#define LLM_LOSS_PROB_EPS            1e-30f
#define LLM_LOSS_NONE                (-1.0f)
#define LLM_GRAD_CLIP_EPS            1e-6f
#define LLM_MATMUL_TILE              8
#define LLM_PARSE_BASE_DEC           10

/* GPT-2 weight initialization scales */
#define LLM_INIT_STD_BASE            0.02f
#define LLM_INIT_STD_POS             0.01f
#define LLM_INIT_LN_WEIGHT           1.0f

/* xorshift64* PRNG constants (identical to karpathy/llm.c) */
#define LLM_RNG_FALLBACK_SEED        0x9E3779B97F4A7C15ULL
#define LLM_RNG_MULTIPLIER           0x2545F4914F6CDD1DULL
#define LLM_RNG_SHIFT_1              12
#define LLM_RNG_SHIFT_2              25
#define LLM_RNG_SHIFT_3              27
#define LLM_RNG_OUT_SHIFT            32
#define LLM_RNG_F32_SHIFT            8
#define LLM_RNG_F32_SCALE            16777216.0f          /* 2^24 */
#define LLM_RNG_BOX_MULLER_EPS       1e-7f

/* POSIX signal exit offset & resume CLI hint */
#define LLM_SIGNAL_EXIT_BASE         128
#define LLM_RESUME_HINT_EXTRA_STEPS  100

/* Inference, Sampling, BPE & Multi-Threading Constants */
#define LLM_KV_CACHE_NUM_SLICES      11
#define LLM_SAMPLER_FAST_TOPK_LIMIT  64
#define LLM_ATTN_MAX_THREADS         8
#define LLM_ATTN_THREAD_MIN_JOBS     2
#define LLM_ATTN_THREAD_MIN_SEQ      32
#define LLM_BPE_BYTE_VOCAB           256
#define LLM_BPE_UNICODE_TABLE_SIZE   (2 * LLM_BPE_BYTE_VOCAB)
#define LLM_BPE_HT_MIN_CAP           64
#define LLM_BPE_HT_SLACK             16
#define LLM_BPE_MAX_SYMBOL_BYTES     255
#define LLM_BPE_PAIR_KEY_BUF_LEN     (1 + 2 * LLM_BPE_MAX_SYMBOL_BYTES)
#define LLM_BPE_FNV_OFFSET           14695981039346656037ULL
#define LLM_BPE_FNV_PRIME            1099511628211ULL
#define LLM_BPE_MAX_WORD_LEN         512
#define LLM_BPE_RANK_NONE            INT32_MAX

/* --------------------------------------------------------------------------
 * 5. Default Paths & Hyperparameters (Overridable via configs/default.conf and CLI)
 * -------------------------------------------------------------------------- */
#define LLM_DEFAULT_CONFIG_PATH      "configs/default.conf"
#define LLM_DEFAULT_CHECKPOINT_PATH  "checkpoints/latest.ckpt"
#define LLM_DEFAULT_STOP_FILE_PATH   "checkpoints/STOP"

/* Default scratch model architecture */
#define LLM_DEFAULT_MAX_SEQ_LEN      256
#define LLM_DEFAULT_VOCAB_SIZE       256
#define LLM_DEFAULT_NUM_LAYERS       4
#define LLM_DEFAULT_NUM_HEADS        4
#define LLM_DEFAULT_CHANNELS         128

/* Default training hyperparameters */
#define LLM_DEFAULT_BATCH_SIZE       4
#define LLM_DEFAULT_SEQ_LEN          64
#define LLM_DEFAULT_GRAD_ACCUM       1
#define LLM_DEFAULT_MAX_STEPS        100
#define LLM_DEFAULT_LEARNING_RATE    3e-4f
#define LLM_DEFAULT_MIN_LR           3e-5f
#define LLM_DEFAULT_WARMUP_STEPS     10
#define LLM_DEFAULT_BETA1            0.9f
#define LLM_DEFAULT_BETA2            0.999f
#define LLM_DEFAULT_ADAM_EPS         1e-8f
#define LLM_DEFAULT_WEIGHT_DECAY     0.01f
#define LLM_DEFAULT_MAX_GRAD_NORM    1.0f
#define LLM_DEFAULT_VAL_EVERY        20
#define LLM_DEFAULT_VAL_BATCHES      4
#define LLM_DEFAULT_SAMPLE_EVERY     0
#define LLM_DEFAULT_SAMPLE_TOKENS    64
#define LLM_DEFAULT_SAVE_EVERY       25
#define LLM_DEFAULT_SHUFFLE          0
#define LLM_DEFAULT_TRAIN_SEED       1337ULL

/* Default sampling hyperparameters */
#define LLM_DEFAULT_MAX_NEW_TOKENS   128
#define LLM_DEFAULT_TEMPERATURE      0.8f
#define LLM_DEFAULT_TOP_K            40
#define LLM_DEFAULT_TOP_P            0.95f
#define LLM_DEFAULT_SAMPLE_SEED      42ULL

#endif /* LLM_CONSTANTS_H */
