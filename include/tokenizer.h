#ifndef LLM_TOKENIZER_H
#define LLM_TOKENIZER_H

#include <stdint.h>

/*
 * Binary tokenizer reader compatible with karpathy/llm.c `tokenizer.bin`
 * (magic = 20240328, version 1 or version 2 with EOT token).
 *
 * Supports:
 *   - Decoding token IDs to UTF-8 text pieces during generation
 *   - Simple greedy longest-match encoding of short prompts in pure C
 *     (for full-speed GPT-2 BPE encoding of large corpora, use tools/prepare_dataset.py)
 */
#define LLMC_TOKENIZER_MAGIC 20240328

typedef struct {
    uint32_t  vocab_size;
    char    **token_table;
    int      *token_lengths;
    int       init_ok;
    int       eot_token;
} Tokenizer;

/* Load tokenizer from a llm.c tokenizer.bin file. Returns 0 on success. */
int         tokenizer_init(Tokenizer *tok, const char *filename);

/* Decode a single token ID to a null-terminated string piece (or NULL if invalid). */
const char *tokenizer_decode(const Tokenizer *tok, uint32_t token_id);

/*
 * Encode a UTF-8 prompt string into token IDs using greedy longest-match over
 * the loaded vocabulary. Writes up to `max_tokens` IDs and returns count written.
 */
int         tokenizer_encode_greedy(const Tokenizer *tok, const char *text,
                                    int *out_tokens, int max_tokens);

/* Print a token piece safely to stdout (skips non-printable control bytes). */
void        tokenizer_safe_print(const char *piece);

/* Free all tokenizer memory. */
void        tokenizer_free(Tokenizer *tok);

#endif /* LLM_TOKENIZER_H */
