#ifndef LLM_TOKENIZER_H
#define LLM_TOKENIZER_H

#include <stdint.h>
#include "constants.h"

/* Binary tokenizer reader compatible with karpathy/llm.c tokenizer.bin (v1 & v2). */
typedef struct {
    uint32_t  vocab_size;
    char    **token_table;
    int      *token_lengths;
    int       init_ok;
    int       eot_token;
} Tokenizer;

int         tokenizer_init(Tokenizer *tok, const char *filename);
const char *tokenizer_decode(const Tokenizer *tok, uint32_t token_id);
int         tokenizer_encode_greedy(const Tokenizer *tok, const char *text,
                                    int *out_tokens, int max_tokens);
void        tokenizer_safe_print(const char *piece);
void        tokenizer_free(Tokenizer *tok);

#endif /* LLM_TOKENIZER_H */
