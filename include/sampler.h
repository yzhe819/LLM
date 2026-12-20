#ifndef LLM_SAMPLER_H
#define LLM_SAMPLER_H

#include <stdint.h>
#include "config.h"
#include "model.h"
#include "tokenizer.h"

/*
 * Token emission sink invoked during prompt prefill and autoregressive decoding.
 * `piece` points to the decoded token string when `tokenizer` is initialized,
 * or is NULL when running without a tokenizer (allowing callers to format `token_id`).
 */
typedef void (*SamplerTokenCallback)(const char *piece, int token_id, void *user_data);

/* Autoregressive KV-cached sampler with temperature, top-K, and top-P filtering. */
int  sampler_sample_token(const float *logits, int vocab_size,
                          const SampleConfig *config, uint64_t *rng_state);
void sampler_generate_with_callback(GPT2 *model, const Tokenizer *tokenizer,
                                    const int *prompt_tokens, int prompt_len,
                                    const SampleConfig *config,
                                    SamplerTokenCallback on_token, void *user_data);
void sampler_generate(GPT2 *model, const Tokenizer *tokenizer,
                      const int *prompt_tokens, int prompt_len,
                      const SampleConfig *config);

#endif /* LLM_SAMPLER_H */
