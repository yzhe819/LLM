#include "tokenizer.h"
#include "utils.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * llm.c Binary Tokenizer Reader
 *
 * Parses the exact `tokenizer.bin` format from karpathy/llm.c:
 *   - Header: 256 x uint32_t
 *       header[0] = 20240328 (magic)
 *       header[1] = 1 or 2 (version; version 2 adds header[3] = eot_token)
 *       header[2] = vocab_size
 *       header[3] = eot_token (version 2)
 *   - Body: for each token 0..vocab_size-1:
 *       uint8_t length
 *       char    bytes[length]
 */

int tokenizer_init(Tokenizer *tok, const char *filename) {
    memset(tok, 0, sizeof(Tokenizer));
    tok->eot_token = -1;

    FILE *fp = fopen(filename, "rb");
    if (!fp) {
        fprintf(stderr, "[WARN] Could not open tokenizer file '%s'.\n", filename);
        return -1;
    }

    uint32_t header[LLM_HEADER_INTS];
    if (fread(header, sizeof(uint32_t), LLM_HEADER_INTS, fp) != LLM_HEADER_INTS) {
        fprintf(stderr, "[ERROR] Truncated tokenizer header in '%s'.\n", filename);
        fclose(fp);
        return -1;
    }

    if (header[HDR_MAGIC] != LLMC_TOKENIZER_MAGIC) {
        fprintf(stderr, "[ERROR] Bad magic in tokenizer '%s' (got %u, expected %u).\n",
                filename, header[HDR_MAGIC], (unsigned)LLMC_TOKENIZER_MAGIC);
        fclose(fp);
        return -1;
    }

    uint32_t version = header[HDR_VERSION];
    tok->vocab_size = header[HDR_TOK_VOCAB_SIZE];
    if (tok->vocab_size == 0 || tok->vocab_size > LLM_MAX_ALLOWED_VOCAB) {
        fprintf(stderr, "[ERROR] Invalid tokenizer vocab_size %u in '%s'.\n",
                tok->vocab_size, filename);
        fclose(fp);
        return -1;
    }
    if (version == LLMC_TOKENIZER_VERSION_V1) {
        tok->eot_token = (tok->vocab_size > LLMC_GPT2_EOT_TOKEN) ? LLMC_GPT2_EOT_TOKEN : 0;
    } else if (version == LLMC_TOKENIZER_VERSION_V2) {
        tok->eot_token = (int)header[HDR_TOK_EOT_TOKEN];
    } else {
        fprintf(stderr, "[ERROR] Unsupported tokenizer version %u in '%s'.\n", version, filename);
        fclose(fp);
        return -1;
    }

    tok->token_table   = (char **)CALLOC_CHECK(tok->vocab_size, sizeof(char *));
    tok->token_lengths = (int *)CALLOC_CHECK(tok->vocab_size, sizeof(int));

    for (uint32_t i = 0; i < tok->vocab_size; i++) {
        uint8_t length = 0;
        if (fread(&length, sizeof(uint8_t), 1, fp) != 1) {
            fprintf(stderr, "[ERROR] Unexpected EOF reading token %u in '%s'.\n", i, filename);
            fclose(fp);
            tokenizer_free(tok);
            return -1;
        }
        tok->token_lengths[i] = (int)length;
        tok->token_table[i] = (char *)MALLOC_CHECK((size_t)length + 1);
        if (length > 0) {
            if (fread(tok->token_table[i], 1, length, fp) != length) {
                fprintf(stderr, "[ERROR] Unexpected EOF reading token bytes %u.\n", i);
                fclose(fp);
                tokenizer_free(tok);
                return -1;
            }
        }
        tok->token_table[i][length] = '\0';
    }

    fclose(fp);
    tok->init_ok = 1;
    return 0;
}

const char *tokenizer_decode(const Tokenizer *tok, uint32_t token_id) {
    if (!tok || !tok->init_ok) return NULL;
    if (token_id >= tok->vocab_size) return NULL;
    return tok->token_table[token_id];
}

int tokenizer_encode_greedy(const Tokenizer *tok, const char *text,
                            int *out_tokens, int max_tokens) {
    if (!tok || !tok->init_ok || !text || !out_tokens || max_tokens <= 0) {
        return 0;
    }

    int count = 0;
    size_t pos = 0;
    size_t text_len = strlen(text);

    while (pos < text_len && count < max_tokens) {
        int best_id = -1;
        int best_len = 0;
        size_t remaining = text_len - pos;

        /* Find the longest vocabulary token matching text[pos...] */
        for (uint32_t i = 0; i < tok->vocab_size; i++) {
            int len = tok->token_lengths[i];
            if (len <= best_len || (size_t)len > remaining) {
                continue;
            }
            if (memcmp(text + pos, tok->token_table[i], (size_t)len) == 0) {
                best_len = len;
                best_id = (int)i;
            }
        }

        if (best_id >= 0) {
            out_tokens[count++] = best_id;
            pos += (size_t)best_len;
        } else {
            /* Skip unknown byte if tokenizer lacks full byte fallback */
            pos++;
        }
    }

    return count;
}

void tokenizer_safe_print(const char *piece) {
    if (!piece || piece[0] == '\0') return;
    /* Filter single non-printable control characters (same safeguard as llm.c) */
    if (piece[1] == '\0') {
        unsigned char byte_val = (unsigned char)piece[0];
        if (!(isprint(byte_val) || isspace(byte_val))) {
            return;
        }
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
