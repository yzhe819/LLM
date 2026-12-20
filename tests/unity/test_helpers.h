#ifndef LLM_TEST_HELPERS_H
#define LLM_TEST_HELPERS_H

#include "config.h"
#include "unity.h"
#include "utils.h"

#include <math.h>
#include <string.h>
#include <sys/stat.h>

/* Shared fixtures, filesystem helpers, and numerical gradient verifiers across C suites. */

#define TEST_ARRAY_LEN(arr) (sizeof(arr) / sizeof((arr)[0]))

enum {
    TEST_TINY_MAX_SEQ_LEN  = 8,
    TEST_TINY_VOCAB_SIZE   = 13,
    TEST_TINY_PADDED_VOCAB = 16,
    TEST_TINY_NUM_LAYERS   = 2,
    TEST_TINY_NUM_HEADS    = 2,
    TEST_TINY_CHANNELS     = 8
};

#define TEST_GRAD_EPSILON        1e-3f
#define TEST_GRAD_ABS_TOL        2e-3f
#define TEST_GRAD_REL_TOL        2e-2f
#define TEST_CENTRAL_DIFF_SCALE  2.0f

typedef float (*TestLossEvalFn)(void *context);

static inline void test_ensure_build_dir(void) {
    (void)mkdir("build", LLM_DIR_PERMISSIONS);
}

static inline void test_make_temp_dir(const char *dir_path) {
    test_ensure_build_dir();
    if (dir_path != NULL && dir_path[0] != '\0') {
        (void)mkdir(dir_path, LLM_DIR_PERMISSIONS);
    }
}

static inline GPT2Config test_make_tiny_gpt2_config(void) {
    GPT2Config config = {
        .max_seq_len       = TEST_TINY_MAX_SEQ_LEN,
        .vocab_size        = TEST_TINY_VOCAB_SIZE,
        .padded_vocab_size = TEST_TINY_PADDED_VOCAB,
        .num_layers        = TEST_TINY_NUM_LAYERS,
        .num_heads         = TEST_TINY_NUM_HEADS,
        .channels          = TEST_TINY_CHANNELS
    };
    return config;
}

static inline float test_dot_product_loss(const float *lhs, const float *rhs, size_t count) {
    double sum = 0.0;
    for (size_t idx = 0; idx < count; idx++) {
        sum += (double)lhs[idx] * (double)rhs[idx];
    }
    return (float)sum;
}

static inline void test_verify_finite_diff_grad(TestLossEvalFn eval_loss_fn,
                                                void *context,
                                                float *parameter,
                                                const float *analytic_grad,
                                                size_t count,
                                                size_t stride,
                                                float step_epsilon,
                                                float abs_tolerance,
                                                float rel_tolerance) {
    size_t step_stride = (stride > 0) ? stride : 1;
    for (size_t idx = 0; idx < count; idx += step_stride) {
        float original_val = parameter[idx];

        parameter[idx] = original_val + step_epsilon;
        float loss_plus = eval_loss_fn(context);

        parameter[idx] = original_val - step_epsilon;
        float loss_minus = eval_loss_fn(context);

        parameter[idx] = original_val;

        float numeric_grad = (loss_plus - loss_minus) / (TEST_CENTRAL_DIFF_SCALE * step_epsilon);
        float max_mag      = fmaxf(fabsf(numeric_grad), fabsf(analytic_grad[idx]));
        float tolerance    = fmaxf(abs_tolerance, rel_tolerance * max_mag);
        TEST_ASSERT_FLOAT_WITHIN(tolerance, numeric_grad, analytic_grad[idx]);
    }
}

static inline void test_read_file_to_buffer(const char *path, char *buffer, size_t buffer_size) {
    TEST_ASSERT_NOT_NULL(buffer);
    TEST_ASSERT_GREATER_THAN(0U, buffer_size);
    FILE *file = fopen(path, "rb");
    TEST_ASSERT_NOT_NULL(file);
    size_t bytes_read = fread(buffer, sizeof(char), buffer_size - 1, file);
    buffer[bytes_read] = '\0';
    fclose(file);
}

static inline void test_write_dataset_shard(const char *path, int version, int claimed_tokens,
                                            int actual_tokens, int start_token_id,
                                            int wrap_period) {
    test_ensure_build_dir();
    FILE *file = FOPEN_CHECK(path, "wb");
    int32_t header[LLM_HEADER_INTS] = {0};
    header[LLM_DATA_HDR_MAGIC]      = LLMC_DATA_MAGIC;
    header[LLM_DATA_HDR_VERSION]    = version;
    header[LLM_DATA_HDR_NUM_TOKENS] = claimed_tokens;
    FWRITE_CHECK(header, sizeof(int32_t), LLM_HEADER_INTS, file);

    for (int idx = 0; idx < actual_tokens; idx++) {
        int offset = (wrap_period > 0) ? (idx % wrap_period) : idx;
        uint16_t token_id = (uint16_t)(start_token_id + offset);
        FWRITE_CHECK(&token_id, sizeof(uint16_t), 1, file);
    }
    fclose(file);
}

static inline void test_write_tokenizer_header(FILE *file, uint32_t magic, uint32_t version,
                                               uint32_t vocab_size, uint32_t eot_token_id) {
    uint32_t header[LLM_HEADER_INTS] = {0};
    header[LLM_TOK_HDR_MAGIC]      = magic;
    header[LLM_TOK_HDR_VERSION]    = version;
    header[LLM_TOK_HDR_VOCAB_SIZE] = vocab_size;
    header[LLM_TOK_HDR_EOT_TOKEN]  = eot_token_id;
    FWRITE_CHECK(header, sizeof(uint32_t), LLM_HEADER_INTS, file);
}

static inline void test_write_tokenizer_with_header(const char *path, uint32_t magic,
                                                    uint32_t version,
                                                    const char *const *pieces,
                                                    uint32_t vocab_size,
                                                    uint32_t eot_token_id) {
    test_ensure_build_dir();
    FILE *file = FOPEN_CHECK(path, "wb");
    test_write_tokenizer_header(file, magic, version, vocab_size, eot_token_id);

    for (uint32_t idx = 0; idx < vocab_size; idx++) {
        uint8_t piece_len = (uint8_t)strlen(pieces[idx]);
        FWRITE_CHECK(&piece_len, sizeof(uint8_t), 1, file);
        if (piece_len > 0) {
            FWRITE_CHECK(pieces[idx], sizeof(char), piece_len, file);
        }
    }
    fclose(file);
}

static inline void test_write_dummy_tokenizer(const char *path, const char *const *pieces,
                                              uint32_t vocab_size, uint32_t eot_token_id) {
    test_write_tokenizer_with_header(path, LLMC_TOKENIZER_MAGIC, LLMC_TOKENIZER_VERSION_V2,
                                     pieces, vocab_size, eot_token_id);
}

static inline void test_write_byte_bpe_tokenizer(const char *path,
                                                 const char *const *extra_pieces,
                                                 uint32_t extra_count,
                                                 uint32_t eot_token_id) {
    test_ensure_build_dir();
    FILE *file = FOPEN_CHECK(path, "wb");
    uint32_t total_vocab = (uint32_t)LLM_BPE_BYTE_VOCAB + extra_count;
    test_write_tokenizer_header(file, LLMC_TOKENIZER_MAGIC, LLMC_TOKENIZER_VERSION_V2,
                                total_vocab, eot_token_id);

    for (int byte_val = 0; byte_val < LLM_BPE_BYTE_VOCAB; byte_val++) {
        uint8_t entry[2] = {1U, (uint8_t)byte_val};
        FWRITE_CHECK(entry, sizeof(uint8_t), TEST_ARRAY_LEN(entry), file);
    }
    for (uint32_t idx = 0; idx < extra_count; idx++) {
        uint8_t piece_len = (uint8_t)strlen(extra_pieces[idx]);
        FWRITE_CHECK(&piece_len, sizeof(uint8_t), 1, file);
        if (piece_len > 0) {
            FWRITE_CHECK(extra_pieces[idx], sizeof(char), piece_len, file);
        }
    }
    fclose(file);
}

#endif /* LLM_TEST_HELPERS_H */
