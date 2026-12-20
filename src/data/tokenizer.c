#include "tokenizer.h"
#include "utils.h"

#include <ctype.h>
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

int tokenizer_init(Tokenizer *tok, const char *filename) {
    if (!tok) return -1;
    memset(tok, 0, sizeof(Tokenizer));
    tok->eot_token = -1;
    if (!filename || !filename[0]) return -1;

    FILE *fp = fopen(filename, "rb");
    if (!fp) {
        fprintf(stderr, "[WARN] Could not open tokenizer file '%s'.\n", filename);
        return -1;
    }

    uint32_t h[LLM_HEADER_INTS];
    int header_ok = (fread(h, sizeof(uint32_t), LLM_HEADER_INTS, fp) == LLM_HEADER_INTS) &&
                    (h[HDR_MAGIC] == LLMC_TOKENIZER_MAGIC) &&
                    (h[HDR_TOK_VOCAB_SIZE] > 0 && h[HDR_TOK_VOCAB_SIZE] <= LLM_MAX_ALLOWED_VOCAB) &&
                    (h[HDR_VERSION] == LLMC_TOKENIZER_VERSION_V1 ||
                     h[HDR_VERSION] == LLMC_TOKENIZER_VERSION_V2);
    if (!header_ok) {
        fprintf(stderr, "[ERROR] Invalid tokenizer header in '%s'.\n", filename);
        fclose(fp);
        return -1;
    }

    tok->vocab_size = h[HDR_TOK_VOCAB_SIZE];
    if (h[HDR_VERSION] == LLMC_TOKENIZER_VERSION_V1) {
        tok->eot_token = (tok->vocab_size > LLMC_GPT2_EOT_TOKEN) ? LLMC_GPT2_EOT_TOKEN : 0;
    } else if (h[HDR_TOK_EOT_TOKEN] < tok->vocab_size) {
        tok->eot_token = (int)h[HDR_TOK_EOT_TOKEN];
    }

    tok->token_table   = (char **)CALLOC_CHECK(tok->vocab_size, sizeof(char *));
    tok->token_lengths = (int *)CALLOC_CHECK(tok->vocab_size, sizeof(int));

    for (uint32_t i = 0; i < tok->vocab_size; i++) {
        uint8_t len = 0;
        if (fread(&len, 1, 1, fp) != 1) {
            fclose(fp);
            tokenizer_free(tok);
            return -1;
        }
        tok->token_lengths[i] = (int)len;
        tok->token_table[i]   = (char *)MALLOC_CHECK((size_t)len + 1);
        if (len > 0 && fread(tok->token_table[i], 1, len, fp) != len) {
            fclose(fp);
            tokenizer_free(tok);
            return -1;
        }
        tok->token_table[i][len] = '\0';
    }

    fclose(fp);
    tok->init_ok = 1;
    return 0;
}

const char *tokenizer_decode(const Tokenizer *tok, uint32_t token_id) {
    if (!tok || !tok->init_ok || token_id >= tok->vocab_size) return NULL;
    return tok->token_table[token_id];
}

int tokenizer_encode_greedy(const Tokenizer *tok, const char *text,
                            int *out_tokens, int max_tokens) {
    if (!tok || !tok->init_ok || !text || !out_tokens || max_tokens <= 0) return 0;

    int count = 0;
    size_t pos = 0;
    size_t text_len = strlen(text);

    while (pos < text_len && count < max_tokens) {
        int best_id  = -1;
        int best_len = 0;
        size_t rem   = text_len - pos;

        for (uint32_t i = 0; i < tok->vocab_size; i++) {
            int len = tok->token_lengths[i];
            if (len > best_len && (size_t)len <= rem &&
                memcmp(text + pos, tok->token_table[i], (size_t)len) == 0) {
                best_len = len;
                best_id  = (int)i;
            }
        }

        if (best_id >= 0) {
            out_tokens[count++] = best_id;
            pos += (size_t)best_len;
        } else {
            pos++;
        }
    }
    return count;
}

void tokenizer_safe_print(const char *piece) {
    if (!piece || !piece[0]) return;
    if (!piece[1]) {
        unsigned char byte_val = (unsigned char)piece[0];
        if (!(isprint(byte_val) || isspace(byte_val))) return;
    }
    printf("%s", piece);
    fflush(stdout);
}

void tokenizer_free(Tokenizer *tok) {
    if (!tok) return;
    if (tok->token_table) {
        for (uint32_t i = 0; i < tok->vocab_size; i++) {
            free(tok->token_table[i]);
        }
        free(tok->token_table);
    }
    free(tok->token_lengths);
    memset(tok, 0, sizeof(Tokenizer));
}
