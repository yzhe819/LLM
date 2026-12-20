#ifndef LLM_TEST_HELPERS_H
#define LLM_TEST_HELPERS_H

#include "config.h"
#include "utils.h"

#include <string.h>

/* Shared helpers eliminating duplicate test fixture builders across C test suites. */

static inline float test_dot_loss(const float *a, const float *b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

static inline GPT2Config test_tiny_cfg(void) {
    GPT2Config cfg = {
        .max_seq_len       = 8,
        .vocab_size        = 13,
        .padded_vocab_size = 16,
        .num_layers        = 2,
        .num_heads         = 2,
        .channels          = 8
    };
    return cfg;
}

static inline void test_write_dataset(const char *path, int version, int claimed_n,
                                      int actual_n, int base, int mod) {
    FILE *fp = FOPEN_CHECK(path, "wb");
    int32_t hdr[LLM_HEADER_INTS] = {0};
    hdr[HDR_MAGIC]           = LLMC_DATA_MAGIC;
    hdr[HDR_VERSION]         = version;
    hdr[HDR_DATA_NUM_TOKENS] = claimed_n;
    FWRITE_CHECK(hdr, sizeof(int32_t), LLM_HEADER_INTS, fp);

    for (int i = 0; i < actual_n; i++) {
        uint16_t tok = (uint16_t)(base + (mod > 0 ? (i % mod) : i));
        FWRITE_CHECK(&tok, sizeof(uint16_t), 1, fp);
    }
    fclose(fp);
}

static inline void test_write_tokenizer(const char *path, uint32_t magic, uint32_t version,
                                        const char *const *pieces, uint32_t count, uint32_t eot) {
    FILE *fp = FOPEN_CHECK(path, "wb");
    uint32_t hdr[LLM_HEADER_INTS] = {0};
    hdr[HDR_MAGIC]          = magic;
    hdr[HDR_VERSION]        = version;
    hdr[HDR_TOK_VOCAB_SIZE] = count;
    hdr[HDR_TOK_EOT_TOKEN]  = eot;
    FWRITE_CHECK(hdr, sizeof(uint32_t), LLM_HEADER_INTS, fp);

    for (uint32_t i = 0; i < count; i++) {
        uint8_t len = (uint8_t)strlen(pieces[i]);
        FWRITE_CHECK(&len, 1, 1, fp);
        if (len > 0) {
            FWRITE_CHECK(pieces[i], 1, len, fp);
        }
    }
    fclose(fp);
}

#endif /* LLM_TEST_HELPERS_H */
