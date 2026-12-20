#include "layers.h"
#include "constants.h"
#include "parallel.h"

#include <float.h>
#include <math.h>
#include <string.h>

#if defined(USE_ACCELERATE)
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#define LLM_USE_CBLAS 1
#elif defined(USE_OPENBLAS)
#include <cblas.h>
#define LLM_USE_CBLAS 1
#endif

/*
 * Layer 4: Multi-Head Causal Self-Attention
 *
 * For each (b, h) independently with head_dim hs = C / NH, scale = 1 / sqrt(hs):
 *   preatt[t, t2] = (Q[t] . K[t2]) * scale   for t2 <= t  (causal mask: t2 > t -> 0)
 *   att[t, :]     = softmax(preatt[t, 0..t])
 *   out[t, h]     = sum_{t2 <= t} att[t, t2] * V[t2, h]
 *
 * Shapes: inp (B, T, 3*C) [Q|K|V], preatt/att (B, NH, T, T), out (B, T, C)
 * Acceleration:
 *   - Uses the persistent pthread pool across independent (b, h) heads.
 *   - When BLAS is enabled and T >= LLM_ATTN_BLAS_MIN_SEQ, executes Q@K^T,
 *     att@V, and the 4 backward GEMMs directly via strided cblas_sgemm (ld = 3*C).
 */

enum {
    QKV_Q = 0,
    QKV_K = 1,
    QKV_V = 2
};

static inline const float *qkv_ptr(const float *inp, int T, int C, int hs,
                                   int b, int t, int h, int part) {
    size_t token_base = ((size_t)b * (size_t)T + (size_t)t) * (size_t)(LLM_QKV_FACTOR * C);
    return inp + token_base + (size_t)part * (size_t)C + (size_t)(h * hs);
}

static inline float *qkv_ptr_mut(float *inp, int T, int C, int hs,
                                 int b, int t, int h, int part) {
    size_t token_base = ((size_t)b * (size_t)T + (size_t)t) * (size_t)(LLM_QKV_FACTOR * C);
    return inp + token_base + (size_t)part * (size_t)C + (size_t)(h * hs);
}

/* Row-wise causal softmax: normalizes scores[0..t] into weights[0..t], zeros [t+1..T). */
static void causal_softmax_row(float *weights, const float *scores, int t, int T) {
    int   len    = t + 1;
    float maxval = scores[0];
    for (int t2 = 1; t2 < len; t2++) {
        if (scores[t2] > maxval) maxval = scores[t2];
    }

    float expsum = 0.0f;
#if defined(USE_ACCELERATE)
    if (len >= LLM_ATTN_BLAS_MIN_SEQ) {
        for (int t2 = 0; t2 < len; t2++) {
            weights[t2] = scores[t2] - maxval;
        }
        vvexpf(weights, weights, &len);
        for (int t2 = 0; t2 < len; t2++) {
            expsum += weights[t2];
        }
    } else
#endif
    {
        for (int t2 = 0; t2 < len; t2++) {
            float e = expf(scores[t2] - maxval);
            weights[t2] = e;
            expsum += e;
        }
    }

    float inv_sum = (expsum > 0.0f) ? (1.0f / expsum) : 0.0f;
    for (int t2 = 0; t2 < len; t2++) {
        weights[t2] *= inv_sum;
    }
    if (len < T) {
        memset(weights + len, 0, (size_t)(T - len) * sizeof(float));
    }
}

/* Row-wise causal softmax backward: dpreatt[0..t] = att * (datt - dot), zeros [t+1..T). */
static void causal_softmax_backward_row(float *dscores, const float *weights,
                                        const float *dweights, int t, int T) {
    int   len = t + 1;
    float dot = 0.0f;
    for (int t2 = 0; t2 < len; t2++) {
        dot += weights[t2] * dweights[t2];
    }
    for (int t2 = 0; t2 < len; t2++) {
        dscores[t2] = weights[t2] * (dweights[t2] - dot);
    }
    if (len < T) {
        memset(dscores + len, 0, (size_t)(T - len) * sizeof(float));
    }
}

static void attention_forward_head(float *out, float *preatt, float *att, const float *inp,
                                   int T, int C, int NH, int b, int h) {
    int   hs    = C / NH;
    float scale = 1.0f / sqrtf((float)hs);
    size_t head_mat_off = ((size_t)b * (size_t)NH + (size_t)h) * (size_t)T * (size_t)T;
    float *preatt_head  = preatt + head_mat_off;
    float *att_head     = att + head_mat_off;

#ifdef LLM_USE_CBLAS
    if (T >= LLM_ATTN_BLAS_MIN_SEQ) {
        int ld_qkv = LLM_QKV_FACTOR * C;
        const float *q_head = qkv_ptr(inp, T, C, hs, b, 0, h, QKV_Q);
        const float *k_head = qkv_ptr(inp, T, C, hs, b, 0, h, QKV_K);
        const float *v_head = qkv_ptr(inp, T, C, hs, b, 0, h, QKV_V);
        float       *o_head = out + (size_t)b * (size_t)T * (size_t)C + (size_t)(h * hs);

        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    T, T, hs, scale, q_head, ld_qkv, k_head, ld_qkv, 0.0f, preatt_head, T);
        for (int t = 0; t < T; t++) {
            causal_softmax_row(att_head + (size_t)t * (size_t)T,
                               preatt_head + (size_t)t * (size_t)T, t, T);
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    T, hs, T, 1.0f, att_head, T, v_head, ld_qkv, 0.0f, o_head, C);
        return;
    }
#endif

    for (int t = 0; t < T; t++) {
        const float *query   = qkv_ptr(inp, T, C, hs, b, t, h, QKV_Q);
        float       *scores  = preatt_head + (size_t)t * (size_t)T;
        float       *weights = att_head + (size_t)t * (size_t)T;

        for (int t2 = 0; t2 <= t; t2++) {
            const float *key = qkv_ptr(inp, T, C, hs, b, t2, h, QKV_K);
            float dot = 0.0f;
            for (int i = 0; i < hs; i++) {
                dot += query[i] * key[i];
            }
            scores[t2] = dot * scale;
        }

        causal_softmax_row(weights, scores, t, T);

        float *out_head = out + ((size_t)b * (size_t)T + (size_t)t) * (size_t)C + (size_t)(h * hs);
        memset(out_head, 0, (size_t)hs * sizeof(float));
        for (int t2 = 0; t2 <= t; t2++) {
            const float *val = qkv_ptr(inp, T, C, hs, b, t2, h, QKV_V);
            float w = weights[t2];
            for (int i = 0; i < hs; i++) {
                out_head[i] += w * val[i];
            }
        }
    }
}

static void attention_backward_head(float *dinp, float *dpreatt, float *datt,
                                    const float *dout, const float *inp, const float *att,
                                    int T, int C, int NH, int b, int h) {
    int    hs           = C / NH;
    float  scale        = 1.0f / sqrtf((float)hs);
    size_t head_mat_off = ((size_t)b * (size_t)NH + (size_t)h) * (size_t)T * (size_t)T;
    const float *att_head     = att + head_mat_off;
    float       *datt_head    = datt + head_mat_off;
    float       *dpreatt_head = dpreatt + head_mat_off;

#ifdef LLM_USE_CBLAS
    if (T >= LLM_ATTN_BLAS_MIN_SEQ) {
        int ld_qkv = LLM_QKV_FACTOR * C;
        const float *q_head    = qkv_ptr(inp, T, C, hs, b, 0, h, QKV_Q);
        const float *k_head    = qkv_ptr(inp, T, C, hs, b, 0, h, QKV_K);
        const float *v_head    = qkv_ptr(inp, T, C, hs, b, 0, h, QKV_V);
        const float *dout_head = dout + (size_t)b * (size_t)T * (size_t)C + (size_t)(h * hs);
        float       *dq_head   = qkv_ptr_mut(dinp, T, C, hs, b, 0, h, QKV_Q);
        float       *dk_head   = qkv_ptr_mut(dinp, T, C, hs, b, 0, h, QKV_K);
        float       *dv_head   = qkv_ptr_mut(dinp, T, C, hs, b, 0, h, QKV_V);

        /* Stage 3 backward: datt = dout @ V^T, dV += att^T @ dout */
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    T, T, hs, 1.0f, dout_head, C, v_head, ld_qkv, 0.0f, datt_head, T);
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                    T, hs, T, 1.0f, att_head, T, dout_head, C, 1.0f, dv_head, ld_qkv);

        /* Stage 2 backward: causal softmax gradient (upper triangle strictly zeroed) */
        for (int t = 0; t < T; t++) {
            size_t row_off = (size_t)t * (size_t)T;
            causal_softmax_backward_row(dpreatt_head + row_off,
                                        att_head + row_off,
                                        datt_head + row_off, t, T);
        }

        /* Stage 1 backward: dQ += scale * dpreatt @ K, dK += scale * dpreatt^T @ Q */
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    T, hs, T, scale, dpreatt_head, T, k_head, ld_qkv, 1.0f, dq_head, ld_qkv);
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                    T, hs, T, scale, dpreatt_head, T, q_head, ld_qkv, 1.0f, dk_head, ld_qkv);
        return;
    }
#endif

    for (int t = 0; t < T; t++) {
        size_t       row_off  = (size_t)t * (size_t)T;
        const float *weights  = att_head + row_off;
        const float *dout_h   = dout + ((size_t)b * (size_t)T + (size_t)t) * (size_t)C + (size_t)(h * hs);
        float       *dweights = datt_head + row_off;
        float       *dscores  = dpreatt_head + row_off;

        for (int t2 = 0; t2 <= t; t2++) {
            const float *val  = qkv_ptr(inp, T, C, hs, b, t2, h, QKV_V);
            float       *dval = qkv_ptr_mut(dinp, T, C, hs, b, t2, h, QKV_V);
            float w  = weights[t2];
            float dw = 0.0f;
            for (int i = 0; i < hs; i++) {
                dw      += val[i] * dout_h[i];
                dval[i] += w * dout_h[i];
            }
            dweights[t2] = dw;
        }

        causal_softmax_backward_row(dscores, weights, dweights, t, T);

        const float *query  = qkv_ptr(inp, T, C, hs, b, t, h, QKV_Q);
        float       *dquery = qkv_ptr_mut(dinp, T, C, hs, b, t, h, QKV_Q);
        for (int t2 = 0; t2 <= t; t2++) {
            const float *key  = qkv_ptr(inp, T, C, hs, b, t2, h, QKV_K);
            float       *dkey = qkv_ptr_mut(dinp, T, C, hs, b, t2, h, QKV_K);
            float dp = dscores[t2] * scale;
            for (int i = 0; i < hs; i++) {
                dquery[i] += key[i] * dp;
                dkey[i]   += query[i] * dp;
            }
        }
    }
}

typedef struct {
    int          is_backward;
    int          T;
    int          C;
    int          NH;
    float       *out;
    float       *preatt;
    float       *att;
    float       *dinp;
    float       *dpreatt;
    float       *datt;
    const float *dout;
    const float *inp;
    const float *att_const;
} AttnCtx;

static void attention_range_worker(size_t start, size_t end, int worker_id, void *raw_ctx) {
    (void)worker_id;
    const AttnCtx *ctx = (const AttnCtx *)raw_ctx;
    for (size_t idx = start; idx < end; idx++) {
        int b = (int)(idx / (size_t)ctx->NH);
        int h = (int)(idx % (size_t)ctx->NH);
        if (ctx->is_backward) {
            attention_backward_head(ctx->dinp, ctx->dpreatt, ctx->datt,
                                    ctx->dout, ctx->inp, ctx->att_const,
                                    ctx->T, ctx->C, ctx->NH, b, h);
        } else {
            attention_forward_head(ctx->out, ctx->preatt, ctx->att, ctx->inp,
                                   ctx->T, ctx->C, ctx->NH, b, h);
        }
    }
}

static int should_parallelize_heads(int total_jobs, int T) {
#if defined(USE_OPENBLAS)
    /* Avoid nested thread oversubscription when OpenBLAS handles multi-threaded GEMM. */
    if (T >= LLM_ATTN_BLAS_MIN_SEQ) return 0;
#endif
    return total_jobs >= LLM_ATTN_THREAD_MIN_JOBS && T >= LLM_ATTN_THREAD_MIN_SEQ;
}

void attention_forward(float *out, float *preatt, float *att, const float *inp,
                       int B, int T, int C, int NH) {
    int total_jobs = B * NH;
    AttnCtx ctx = {
        .is_backward = 0, .T = T, .C = C, .NH = NH,
        .out = out, .preatt = preatt, .att = att, .inp = inp
    };
    if (should_parallelize_heads(total_jobs, T)) {
        llm_parallel_for((size_t)total_jobs, 1, attention_range_worker, &ctx);
    } else {
        attention_range_worker(0, (size_t)total_jobs, 0, &ctx);
    }
}

void attention_backward(float *dinp, float *dpreatt, float *datt,
                        const float *dout, const float *inp, const float *att,
                        int B, int T, int C, int NH) {
    int total_jobs = B * NH;
    AttnCtx ctx = {
        .is_backward = 1, .T = T, .C = C, .NH = NH,
        .dinp = dinp, .dpreatt = dpreatt, .datt = datt,
        .dout = dout, .inp = inp, .att_const = att
    };
    if (should_parallelize_heads(total_jobs, T)) {
        llm_parallel_for((size_t)total_jobs, 1, attention_range_worker, &ctx);
    } else {
        attention_range_worker(0, (size_t)total_jobs, 0, &ctx);
    }
}

/*
 * Single-token incremental causal attention against head-major KV buffers
 * k_layer, v_layer of shape (NH, maxT, hs). Appends K/V from qkv (3*C) at
 * index `pos` and writes output into `out` (C), reusing `scores` (maxT).
 */
void attention_kv_step(float *out, float *k_layer, float *v_layer,
                       float *scores, const float *qkv,
                       int maxT, int pos, int C, int NH) {
    int    hs          = C / NH;
    int    len         = pos + 1;
    float  scale       = 1.0f / sqrtf((float)hs);
    size_t head_stride = (size_t)maxT * (size_t)hs;

    for (int h = 0; h < NH; h++) {
        const float *query = qkv + (size_t)(h * hs);
        const float *k_new = qkv + (size_t)C + (size_t)(h * hs);
        const float *v_new = qkv + (size_t)(2 * C) + (size_t)(h * hs);

        float *k_head = k_layer + (size_t)h * head_stride;
        float *v_head = v_layer + (size_t)h * head_stride;
        memcpy(k_head + (size_t)pos * (size_t)hs, k_new, (size_t)hs * sizeof(float));
        memcpy(v_head + (size_t)pos * (size_t)hs, v_new, (size_t)hs * sizeof(float));

#ifdef LLM_USE_CBLAS
        cblas_sgemv(CblasRowMajor, CblasNoTrans,
                    len, hs, scale, k_head, hs, query, 1, 0.0f, scores, 1);
#else
        for (int t2 = 0; t2 < len; t2++) {
            const float *key = k_head + (size_t)t2 * (size_t)hs;
            float dot = 0.0f;
            for (int i = 0; i < hs; i++) {
                dot += query[i] * key[i];
            }
            scores[t2] = dot * scale;
        }
#endif

        causal_softmax_row(scores, scores, pos, len);

        float *out_head = out + (size_t)(h * hs);
#ifdef LLM_USE_CBLAS
        cblas_sgemv(CblasRowMajor, CblasTrans,
                    len, hs, 1.0f, v_head, hs, scores, 1, 0.0f, out_head, 1);
#else
        memset(out_head, 0, (size_t)hs * sizeof(float));
        for (int t2 = 0; t2 < len; t2++) {
            const float *val = v_head + (size_t)t2 * (size_t)hs;
            float w = scores[t2];
            for (int i = 0; i < hs; i++) {
                out_head[i] += w * val[i];
            }
        }
#endif
    }
}
