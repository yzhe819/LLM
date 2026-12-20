#ifndef LLM_SAMPLER_H
#define LLM_SAMPLER_H

#include <stdint.h>
#include "config.h"
#include "model.h"
#include "tokenizer.h"

/* Autoregressive KV-cached sampler with temperature, top-K, and top-P filtering. */
int  sampler_sample_token(const float *logits, int vocab_size,
                          const SampleConfig *cfg, uint64_t *rng_state);
void sampler_generate(GPT2 *model, const Tokenizer *tok,
                      const int *prompt_tokens, int prompt_len, const SampleConfig *cfg);

#endif /* LLM_SAMPLER_H */
