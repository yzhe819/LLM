#ifndef LLM_LAYERS_H
#define LLM_LAYERS_H

#include <stddef.h>

/*
 * Modular GPT-2 Neural Network Layers (each pair lives in its own file under src/nn/).
 *
 * Gradient accumulation vs. overwrite contract:
 *   - All `*_backward` functions ACCUMULATE (`+=`) into their parameter and input
 *     gradient destinations (`grad_token_embedding`, `grad_position_embedding`,
 *     `grad_input`, `grad_weight`, `grad_bias`, `grad_input_a`, `grad_input_b`, and
 *     `cross_entropy_softmax_backward`'s `grad_logits` over `[0, vocab_size)`).
 *   - `attention_backward` uses `grad_attn_scores` and `grad_attn_weights` as
 *     overwritten per-layer scratch while accumulating (`+=`) into `grad_input`.
 *   - `cross_entropy_logits_backward` OVERWRITES (`=`) `grad_logits` across all
 *     `[0, padded_vocab_size)` columns (zeroing `[vocab_size, padded_vocab_size)`),
 *     eliminating a redundant full-vocabulary zeroing pass before backpropagation.
 *
 * Aliasing & nullable contracts:
 *   - `layernorm_forward` accepts `mean == NULL` and `inv_std == NULL` in inference.
 *   - `matmul_forward` accepts `bias == NULL`; `matmul_backward` accepts `grad_bias == NULL`.
 *   - `residual_forward` permits in-place aliasing (`output == input_a` or `input_b`).
 *   - `attention_kv_step` normalizes `attn_scores[0..cache_pos]` in-place.
 */

void        embedding_forward(float *output, const int *token_ids,
                              const float *token_embedding, const float *position_embedding,
                              int batch_size, int seq_len, int channels);
void        embedding_backward(float *grad_token_embedding, float *grad_position_embedding,
                               const float *grad_output, const int *token_ids,
                               int batch_size, int seq_len, int channels);

void        layernorm_forward(float *output, float *mean, float *inv_std,
                              const float *input, const float *weight, const float *bias,
                              int batch_size, int seq_len, int channels);
void        layernorm_backward(float *grad_input, float *grad_weight, float *grad_bias,
                               const float *grad_output, const float *input, const float *weight,
                               const float *mean, const float *inv_std,
                               int batch_size, int seq_len, int channels);

void        matmul_forward(float *output, const float *input,
                           const float *weight, const float *bias,
                           int batch_size, int seq_len, int channels, int out_channels);
void        matmul_backward(float *grad_input, float *grad_weight, float *grad_bias,
                            const float *grad_output, const float *input, const float *weight,
                            int batch_size, int seq_len, int channels, int out_channels);
const char *matmul_backend_name(void);

void        attention_forward(float *output, float *attn_scores, float *attn_weights,
                              const float *input,
                              int batch_size, int seq_len, int channels, int num_heads);
void        attention_backward(float *grad_input, float *grad_attn_scores,
                               float *grad_attn_weights, const float *grad_output,
                               const float *input, const float *attn_weights,
                               int batch_size, int seq_len, int channels, int num_heads);
void        attention_kv_step(float *output, float *layer_key_cache, float *layer_value_cache,
                              float *attn_scores, const float *qkv,
                              int max_seq_len, int cache_pos, int channels, int num_heads);

void        gelu_forward(float *output, const float *input, size_t num_elements);
void        gelu_backward(float *grad_input, const float *input, const float *grad_output,
                          size_t num_elements);

void        residual_forward(float *output, const float *input_a, const float *input_b,
                             size_t num_elements);
void        residual_backward(float *grad_input_a, float *grad_input_b, const float *grad_output,
                              size_t num_elements);

void        softmax_forward(float *probs, const float *logits,
                            int batch_size, int seq_len, int vocab_size, int padded_vocab_size);
void        cross_entropy_forward(float *losses, const float *probs, const int *targets,
                                  int batch_size, int seq_len, int padded_vocab_size);
void        cross_entropy_softmax_backward(float *grad_logits, const float *grad_losses,
                                           const float *probs, const int *targets,
                                           int batch_size, int seq_len,
                                           int vocab_size, int padded_vocab_size);

/* Memory-saving fused logits -> loss / grad_logits paths (no (B, T, Vp) probs buffer needed). */
void        cross_entropy_logits_forward(float *losses, const float *logits, const int *targets,
                                         int batch_size, int seq_len,
                                         int vocab_size, int padded_vocab_size);
void        cross_entropy_logits_backward(float *grad_logits, const float *grad_losses,
                                          const float *logits, const int *targets,
                                          int batch_size, int seq_len,
                                          int vocab_size, int padded_vocab_size);

#endif /* LLM_LAYERS_H */
