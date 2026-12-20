#ifndef LLM_LAYERS_H
#define LLM_LAYERS_H

#include <stddef.h>

/* Modular GPT-2 neural network layers (each pair lives in its own file under src/nn). */
void        encoder_forward(float *out, const int *inp, const float *wte, const float *wpe,
                            int B, int T, int C);
void        encoder_backward(float *dwte, float *dwpe, const float *dout, const int *inp,
                             int B, int T, int C);

void        layernorm_forward(float *out, float *mean, float *rstd,
                              const float *inp, const float *weight, const float *bias,
                              int B, int T, int C);
void        layernorm_backward(float *dinp, float *dweight, float *dbias,
                               const float *dout, const float *inp, const float *weight,
                               const float *mean, const float *rstd, int B, int T, int C);

void        matmul_forward(float *out, const float *inp, const float *weight, const float *bias,
                           int B, int T, int C, int OC);
void        matmul_backward(float *dinp, float *dweight, float *dbias,
                            const float *dout, const float *inp, const float *weight,
                            int B, int T, int C, int OC);
const char *matmul_backend_name(void);

void        attention_forward(float *out, float *preatt, float *att, const float *inp,
                              int B, int T, int C, int NH);
void        attention_backward(float *dinp, float *dpreatt, float *datt,
                               const float *dout, const float *inp, const float *att,
                               int B, int T, int C, int NH);
void        attention_kv_step(float *out, float *k_layer, float *v_layer,
                              float *scores, const float *qkv,
                              int maxT, int pos, int C, int NH);

void        gelu_forward(float *out, const float *inp, size_t N);
void        gelu_backward(float *dinp, const float *inp, const float *dout, size_t N);

void        residual_forward(float *out, const float *inp1, const float *inp2, size_t N);
void        residual_backward(float *dinp1, float *dinp2, const float *dout, size_t N);

void        softmax_forward(float *probs, const float *logits, int B, int T, int V, int Vp);
void        crossentropy_forward(float *losses, const float *probs, const int *targets,
                                 int B, int T, int Vp);
void        crossentropy_softmax_backward(float *dlogits, const float *dlosses,
                                          const float *probs, const int *targets,
                                          int B, int T, int V, int Vp);

/* Memory-saving fused logits -> loss / dlogits paths (no (B, T, Vp) probs buffer needed). */
void        crossentropy_logits_forward(float *losses, const float *logits, const int *targets,
                                        int B, int T, int V, int Vp);
void        crossentropy_logits_backward(float *dlogits, const float *dlosses,
                                         const float *logits, const int *targets,
                                         int B, int T, int V, int Vp);

#endif /* LLM_LAYERS_H */
