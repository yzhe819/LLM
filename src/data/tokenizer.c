#include "tokenizer.h"
#include "utils.h"

#include <stdlib.h>
#include <string.h>

/*
 * Binary Tokenizer Reader (compatible with karpathy/llm.c `tokenizer.bin`)
 *
 * File layout:
 *   Header: 256 x uint32_t
 *     [0] magic      = 20240328 (LLMC_TOKENIZER_MAGIC)
 *     [1] version    = 1 or 2
 *     [2] vocab_size = number of tokens
 *     [3] eot_token  = end-of-text ID (version 2 only; v1 defaults to 50256 or 0)
 *   Body: for each token 0..vocab_size-1:
 *     uint8_t length
 *     char    bytes[length]  (raw UTF-8 / byte piece, not null-terminated on disk)
 */

enum {
    UTF8_2BYTE_MIN_LEAD      = 0xC2U,
    UTF8_2BYTE_MAX_LEAD      = 0xDFU,
    UTF8_C1_CONTROL_LEAD     = 0xC2U,
    UTF8_C1_CONTROL_LIMIT    = 0xA0U,
    UTF8_3BYTE_MIN_LEAD      = 0xE0U,
    UTF8_3BYTE_SURROGATE     = 0xEDU,
    UTF8_3BYTE_MAX_LEAD      = 0xEFU,
    UTF8_3BYTE_OVERLONG_MIN  = 0xA0U,
    UTF8_3BYTE_SURROGATE_MIN = 0xA0U,
    UTF8_4BYTE_MIN_LEAD      = 0xF0U,
    UTF8_4BYTE_MAX_LEAD      = 0xF4U,
    UTF8_4BYTE_OVERLONG_MIN  = 0x90U,
    UTF8_4BYTE_MAX_SECOND    = 0x8FU,
    UTF8_WIDTH_2             = 2,
    UTF8_WIDTH_3             = 3,
    UTF8_WIDTH_4             = 4
};

static LlmStatus validate_tokenizer_header(FILE *file, const char *filepath,
                                           Tokenizer *tokenizer) {
    uint32_t header[LLM_HEADER_INTS];
    bool header_valid =
        (fread(header, sizeof(uint32_t), LLM_HEADER_INTS, file) == LLM_HEADER_INTS) &&
        (header[LLM_TOK_HDR_MAGIC] == LLMC_TOKENIZER_MAGIC) &&
        (header[LLM_TOK_HDR_VOCAB_SIZE] > 0 &&
         header[LLM_TOK_HDR_VOCAB_SIZE] <= LLM_MAX_ALLOWED_VOCAB) &&
        (header[LLM_TOK_HDR_VERSION] == LLMC_TOKENIZER_VERSION_V1 ||
         header[LLM_TOK_HDR_VERSION] == LLMC_TOKENIZER_VERSION_V2);
    if (!header_valid) {
        fprintf(stderr, "[ERROR] Invalid tokenizer header in '%s'.\n", filepath);
        return LLM_STATUS_ERROR;
    }

    tokenizer->vocab_size = header[LLM_TOK_HDR_VOCAB_SIZE];
    if (header[LLM_TOK_HDR_VERSION] == LLMC_TOKENIZER_VERSION_V1) {
        tokenizer->eot_token = (tokenizer->vocab_size > LLMC_GPT2_EOT_TOKEN)
                             ? LLMC_GPT2_EOT_TOKEN
                             : LLM_FALLBACK_EOT_TOKEN;
    } else if (header[LLM_TOK_HDR_EOT_TOKEN] < tokenizer->vocab_size) {
        tokenizer->eot_token = (int)header[LLM_TOK_HDR_EOT_TOKEN];
    }
    return LLM_STATUS_OK;
}

LlmStatus tokenizer_init(Tokenizer *tokenizer, const char *filepath) {
    if (!tokenizer) return LLM_STATUS_ERROR;
    memset(tokenizer, 0, sizeof(Tokenizer));
    tokenizer->eot_token = LLM_TOKEN_ID_NONE;
    if (!filepath || filepath[0] == '\0') return LLM_STATUS_ERROR;

    FILE *file = fopen(filepath, "rb");
    if (!file) {
        fprintf(stderr, "[ERROR] Could not open tokenizer file '%s'.\n", filepath);
        return LLM_STATUS_ERROR;
    }
    if (validate_tokenizer_header(file, filepath, tokenizer) != LLM_STATUS_OK) {
        fclose(file);
        return LLM_STATUS_ERROR;
    }

    tokenizer->token_table   = (char **)CALLOC_CHECK(tokenizer->vocab_size, sizeof(char *));
    tokenizer->token_lengths = (int *)CALLOC_CHECK(tokenizer->vocab_size, sizeof(int));

    for (uint32_t token_id = 0; token_id < tokenizer->vocab_size; token_id++) {
        uint8_t piece_length = 0;
        if (fread(&piece_length, sizeof(uint8_t), 1, file) != 1) {
            fclose(file);
            tokenizer_free(tokenizer);
            return LLM_STATUS_ERROR;
        }
        tokenizer->token_lengths[token_id] = (int)piece_length;
        tokenizer->token_table[token_id]   = (char *)MALLOC_CHECK((size_t)piece_length + 1);
        if (piece_length > 0 &&
            fread(tokenizer->token_table[token_id], sizeof(char),
                  piece_length, file) != piece_length) {
            fclose(file);
            tokenizer_free(tokenizer);
            return LLM_STATUS_ERROR;
        }
        tokenizer->token_table[token_id][piece_length] = '\0';
    }

    fclose(file);
    tokenizer->is_initialized = true;
    return LLM_STATUS_OK;
}

const char *tokenizer_decode(const Tokenizer *tokenizer, uint32_t token_id) {
    if (!tokenizer || !tokenizer->is_initialized || token_id >= tokenizer->vocab_size) {
        return NULL;
    }
    return tokenizer->token_table[token_id];
}

int tokenizer_encode_greedy(const Tokenizer *tokenizer, const char *text,
                            int *out_tokens, int max_tokens) {
    if (!tokenizer || !tokenizer->is_initialized ||
        !text || !out_tokens || max_tokens <= 0) {
        return 0;
    }

    int    written     = 0;
    size_t cursor      = 0;
    size_t text_length = strlen(text);

    while (cursor < text_length && written < max_tokens) {
        int    best_token_id = LLM_TOKEN_ID_NONE;
        int    best_length   = 0;
        size_t remaining     = text_length - cursor;

        for (uint32_t token_id = 0; token_id < tokenizer->vocab_size; token_id++) {
            int piece_length = tokenizer->token_lengths[token_id];
            if (piece_length > best_length && (size_t)piece_length <= remaining &&
                memcmp(text + cursor, tokenizer->token_table[token_id],
                       (size_t)piece_length) == 0) {
                best_length   = piece_length;
                best_token_id = (int)token_id;
            }
        }

        if (best_token_id != LLM_TOKEN_ID_NONE) {
            out_tokens[written++] = best_token_id;
            cursor += (size_t)best_length;
        } else {
            cursor++;
        }
    }
    return written;
}

static bool is_utf8_continuation(unsigned char byte_val) {
    return (byte_val & LLM_UTF8_CONT_MASK) == LLM_UTF8_CONT_PREFIX;
}

static bool is_safe_utf8_piece(const char *piece) {
    const unsigned char *cursor = (const unsigned char *)piece;
    while (*cursor != '\0') {
        unsigned char lead = cursor[0];
        if ((lead & LLM_UTF8_ASCII_MASK) == 0) {
            bool allowed_ascii = (lead == '\n' || lead == '\t' ||
                                  (lead >= LLM_ASCII_CONTROL_LIMIT &&
                                   lead != LLM_ASCII_DEL_BYTE));
            if (!allowed_ascii) return false;
            cursor += 1;
        } else if (lead >= UTF8_2BYTE_MIN_LEAD && lead <= UTF8_2BYTE_MAX_LEAD) {
            if (!is_utf8_continuation(cursor[1])) return false;
            if (lead == UTF8_C1_CONTROL_LEAD && cursor[1] < UTF8_C1_CONTROL_LIMIT) {
                return false;
            }
            cursor += UTF8_WIDTH_2;
        } else if (lead >= UTF8_3BYTE_MIN_LEAD && lead <= UTF8_3BYTE_MAX_LEAD) {
            if (!is_utf8_continuation(cursor[1]) || !is_utf8_continuation(cursor[2])) {
                return false;
            }
            if (lead == UTF8_3BYTE_MIN_LEAD && cursor[1] < UTF8_3BYTE_OVERLONG_MIN) {
                return false;
            }
            if (lead == UTF8_3BYTE_SURROGATE && cursor[1] >= UTF8_3BYTE_SURROGATE_MIN) {
                return false;
            }
            cursor += UTF8_WIDTH_3;
        } else if (lead >= UTF8_4BYTE_MIN_LEAD && lead <= UTF8_4BYTE_MAX_LEAD) {
            if (!is_utf8_continuation(cursor[1]) || !is_utf8_continuation(cursor[2]) ||
                !is_utf8_continuation(cursor[3])) {
                return false;
            }
            if (lead == UTF8_4BYTE_MIN_LEAD && cursor[1] < UTF8_4BYTE_OVERLONG_MIN) {
                return false;
            }
            if (lead == UTF8_4BYTE_MAX_LEAD && cursor[1] > UTF8_4BYTE_MAX_SECOND) {
                return false;
            }
            cursor += UTF8_WIDTH_4;
        } else {
            return false;
        }
    }
    return true;
}

void tokenizer_safe_print(const char *piece) {
    if (!piece || piece[0] == '\0' || !is_safe_utf8_piece(piece)) return;
    fputs(piece, stdout);
    fflush(stdout);
}

void tokenizer_free(Tokenizer *tokenizer) {
    if (!tokenizer) return;
    if (tokenizer->token_table) {
        for (uint32_t token_id = 0; token_id < tokenizer->vocab_size; token_id++) {
            free(tokenizer->token_table[token_id]);
        }
        free(tokenizer->token_table);
    }
    free(tokenizer->token_lengths);
    memset(tokenizer, 0, sizeof(Tokenizer));
}
