#ifndef LLM_SAMPLER_H
#define LLM_SAMPLER_H

#include <stdint.h>
#include "config.h"
#include "model.h"
#include "tokenizer.h"

/*
 * Sample one next token ID from a logit vector of length `vocab_size`
 * using temperature scaling, optional top-k filtering, and optional top-p
 * (nucleus) filtering.
 */
int sampler_sample_token(const float *logits, int vocab_size,
                         const SampleConfig *cfg, uint64_t *rng_state);

/*
 * Autoregressively generate text from `model`.
 *
 * - If `prompt_tokens` is provided (prompt_len > 0), conditions on that prompt.
 * - Otherwise starts from the tokenizer's EOT token (or token 0).
 * - Streams decoded tokens directly to stdout as they are generated.
 * - Stops early if EOT is generated (after at least 1 token) or Ctrl+C is pressed.
 */
void sampler_generate(GPT2 *model, const Tokenizer *tok,
                      const int *prompt_tokens, int prompt_len,
                      const SampleConfig *cfg);

#endif /* LLM_SAMPLER_H */
