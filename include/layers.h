#ifndef LLM_LAYERS_H
#define LLM_LAYERS_H

#include <stddef.h>

/*
 * Neural network building blocks for GPT-2.
 * Each pair of (forward, backward) functions lives in its own dedicated .c file
 * inside src/ so every operation can be read, understood, and tested in isolation.
 */

/* 1. Embedding layer (src/layer_embedding.c) */
void encoder_forward(float *out, const int *inp, const float *wte, const float *wpe,
                     int B, int T, int C);
void encoder_backward(float *dwte, float *dwpe, const float *dout, const int *inp,
                      int B, int T, int C);

/* 2. Layer Normalization (src/layer_layernorm.c) */
void layernorm_forward(float *out, float *mean, float *rstd,
                       const float *inp, const float *weight, const float *bias,
                       int B, int T, int C);
void layernorm_backward(float *dinp, float *dweight, float *dbias,
                        const float *dout, const float *inp, const float *weight,
                        const float *mean, const float *rstd,
                        int B, int T, int C);

/* 3. Matrix Multiplication / Linear Projection (src/layer_matmul.c) */
void matmul_forward(float *out, const float *inp, const float *weight, const float *bias,
                    int B, int T, int C, int OC);
void matmul_backward(float *dinp, float *dweight, float *dbias,
                     const float *dout, const float *inp, const float *weight,
                     int B, int T, int C, int OC);
const char *matmul_backend_name(void);

/* 4. Multi-Head Causal Self-Attention (src/layer_attention.c) */
void attention_forward(float *out, float *preatt, float *att, const float *inp,
                       int B, int T, int C, int NH);
void attention_backward(float *dinp, float *dpreatt, float *datt,
                        const float *dout, const float *inp, const float *att,
                        int B, int T, int C, int NH);

/* 5. GELU Activation (src/layer_gelu.c) */
void gelu_forward(float *out, const float *inp, size_t N);
void gelu_backward(float *dinp, const float *inp, const float *dout, size_t N);

/* 6. Residual Skip Connection (src/layer_residual.c) */
void residual_forward(float *out, const float *inp1, const float *inp2, size_t N);
void residual_backward(float *dinp1, float *dinp2, const float *dout, size_t N);

/* 7. Softmax and Cross-Entropy Loss (src/layer_loss.c) */
void softmax_forward(float *probs, const float *logits, int B, int T, int V, int Vp);
void crossentropy_forward(float *losses, const float *probs, const int *targets,
                          int B, int T, int Vp);
void crossentropy_softmax_backward(float *dlogits, const float *dlosses,
                                   const float *probs, const int *targets,
                                   int B, int T, int V, int Vp);

#endif /* LLM_LAYERS_H */
