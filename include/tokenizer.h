#ifndef LLM_TOKENIZER_H
#define LLM_TOKENIZER_H

#include <stdbool.h>
#include <stdint.h>
#include "constants.h"

/* Binary tokenizer reader compatible with karpathy/llm.c tokenizer.bin (v1 & v2). */
typedef struct {
    uint32_t  vocab_size;
    char    **token_table;
    int      *token_lengths;
    bool      is_initialized;
    int       eot_token;
} Tokenizer;

LlmStatus   tokenizer_init(Tokenizer *tokenizer, const char *filepath);
const char *tokenizer_decode(const Tokenizer *tokenizer, uint32_t token_id);
int         tokenizer_encode_greedy(const Tokenizer *tokenizer, const char *text,
                                    int *out_tokens, int max_tokens);
void        tokenizer_safe_print(const char *piece);
void        tokenizer_free(Tokenizer *tokenizer);

#endif /* LLM_TOKENIZER_H */
