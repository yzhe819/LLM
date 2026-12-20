#include "layers.h"
#include "constants.h"
#include <float.h>
#include <math.h>
#ifdef USE_THREADS
#include <pthread.h>
#endif

/*
 * Layer 4: Multi-Head Causal Self-Attention (optional lock-free pthread head pool)
 *
 * For each (b, h) independently with head_dim hs = C / NH, scale = 1 / sqrt(hs):
 *   preatt[t, t2] = (Q[t] . K[t2]) * scale   for t2 <= t  (causal mask: t2 > t -> 0)
 *   att[t, :]     = softmax(preatt[t, 0..t])
 *   out[t, h]     = sum_{t2 <= t} att[t, t2] * V[t2, h]
 * Shapes: inp (B, T, 3*C) [Q|K|V], preatt/att (B, NH, T, T), out (B, T, C)
 */

enum {
    QKV_Q = 0,
    QKV_K = 1,
    QKV_V = 2
};

/* Pointer into packed QKV tensor for batch `b`, time `t`, head `h`, and Q/K/V part. */
static inline const float *qkv_ptr(const float *inp, int T, int C, int hs,
                                   int b, int t, int h, int part) {
    size_t token_base = ((size_t)b * T + t) * (size_t)(LLM_QKV_FACTOR * C);
    return inp + token_base + (size_t)part * C + (size_t)(h * hs);
}

static inline float *qkv_ptr_mut(float *inp, int T, int C, int hs,
                                 int b, int t, int h, int part) {
    size_t token_base = ((size_t)b * T + t) * (size_t)(LLM_QKV_FACTOR * C);
    return inp + token_base + (size_t)part * C + (size_t)(h * hs);
}

static void attention_forward_head(float *out, float *preatt, float *att, const float *inp,
                                   int T, int C, int NH, int b, int h) {
    int hs = C / NH;
    float scale = 1.0f / sqrtf((float)hs);

    for (int t = 0; t < T; t++) {
        const float *query = qkv_ptr(inp, T, C, hs, b, t, h, QKV_Q);
        size_t att_offset  = (((size_t)b * NH + h) * T + t) * T;
        float *scores      = preatt + att_offset;
        float *weights     = att + att_offset;

        /* 1. Scaled dot-product scores Q[t] · K[0..t] */
        float maxval = -FLT_MAX;
        for (int t2 = 0; t2 <= t; t2++) {
            const float *key = qkv_ptr(inp, T, C, hs, b, t2, h, QKV_K);
            float dot = 0.0f;
            for (int i = 0; i < hs; i++) {
                dot += query[i] * key[i];
            }
            scores[t2] = dot * scale;
            if (scores[t2] > maxval) maxval = scores[t2];
        }

        /* 2. Causal softmax over [0..t] (future positions strictly zero) */
        float expsum = 0.0f;
        for (int t2 = 0; t2 <= t; t2++) {
            weights[t2] = expf(scores[t2] - maxval);
            expsum += weights[t2];
        }
        float inv_sum = (expsum == 0.0f) ? 0.0f : (1.0f / expsum);
        for (int t2 = 0; t2 <= t; t2++) {
            weights[t2] *= inv_sum;
        }
        for (int t2 = t + 1; t2 < T; t2++) {
            weights[t2] = 0.0f;
        }

        /* 3. Weighted sum of values V[0..t] */
        float *out_head = out + ((size_t)b * T + t) * C + (size_t)(h * hs);
        for (int i = 0; i < hs; i++) {
            out_head[i] = 0.0f;
        }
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
    int hs = C / NH;
    float scale = 1.0f / sqrtf((float)hs);

    for (int t = 0; t < T; t++) {
        size_t att_offset     = (((size_t)b * NH + h) * T + t) * T;
        const float *weights  = att + att_offset;
        const float *dout_h   = dout + ((size_t)b * T + t) * C + (size_t)(h * hs);
        float       *dweights = datt + att_offset;
        float       *dscores  = dpreatt + att_offset;

        /* Stage 3 backward: weighted sum of values */
        for (int t2 = 0; t2 <= t; t2++) {
            const float *val  = qkv_ptr(inp, T, C, hs, b, t2, h, QKV_V);
            float       *dval = qkv_ptr_mut(dinp, T, C, hs, b, t2, h, QKV_V);
            float w = weights[t2];
            float dw = 0.0f;
            for (int i = 0; i < hs; i++) {
                dw      += val[i] * dout_h[i];
                dval[i] += w * dout_h[i];
            }
            dweights[t2] = dw;
        }

        /* Stage 2 backward: O(T) causal softmax gradient */
        float dot = 0.0f;
        for (int t2 = 0; t2 <= t; t2++) {
            dot += weights[t2] * dweights[t2];
        }
        for (int t2 = 0; t2 <= t; t2++) {
            dscores[t2] = weights[t2] * (dweights[t2] - dot);
        }

        /* Stage 1 backward: scaled Q · K^T */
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

#ifdef USE_THREADS
typedef struct {
    int is_backward;
    int start_job;
    int end_job;
    int T;
    int C;
    int NH;
    float *out;
    float *preatt;
    float *att;
    float *dinp;
    float *dpreatt;
    float *datt;
    const float *dout;
    const float *inp;
    const float *att_const;
} AttnJob;

static void *attention_worker(void *arg) {
    AttnJob *job = (AttnJob *)arg;
    for (int idx = job->start_job; idx < job->end_job; idx++) {
        int b = idx / job->NH;
        int h = idx % job->NH;
        if (job->is_backward) {
            attention_backward_head(job->dinp, job->dpreatt, job->datt,
                                    job->dout, job->inp, job->att_const,
                                    job->T, job->C, job->NH, b, h);
        } else {
            attention_forward_head(job->out, job->preatt, job->att, job->inp,
                                   job->T, job->C, job->NH, b, h);
        }
    }
    return NULL;
}

static void dispatch_attention(const AttnJob *proto, int total_jobs) {
    int n_threads = (total_jobs < LLM_ATTN_MAX_THREADS) ? total_jobs : LLM_ATTN_MAX_THREADS;
    int chunk = (total_jobs + n_threads - 1) / n_threads;

    pthread_t threads[LLM_ATTN_MAX_THREADS];
    AttnJob   args[LLM_ATTN_MAX_THREADS];

    /* Calling thread runs chunk 0; worker threads run remaining chunks. */
    AttnJob main_job = *proto;
    main_job.start_job = 0;
    main_job.end_job = (chunk < total_jobs) ? chunk : total_jobs;

    int spawned = 0;
    for (int i = 1; i < n_threads && i * chunk < total_jobs; i++) {
        int start = i * chunk;
        int end = start + chunk;
        if (end > total_jobs) end = total_jobs;

        args[spawned] = *proto;
        args[spawned].start_job = start;
        args[spawned].end_job = end;
        if (pthread_create(&threads[spawned], NULL, attention_worker, &args[spawned]) == 0) {
            spawned++;
        } else {
            attention_worker(&args[spawned]);
        }
    }

    attention_worker(&main_job);
    for (int i = 0; i < spawned; i++) {
        pthread_join(threads[i], NULL);
    }
}
#endif

void attention_forward(float *out, float *preatt, float *att, const float *inp,
                       int B, int T, int C, int NH) {
#ifdef USE_THREADS
    int total_jobs = B * NH;
    if (total_jobs >= LLM_ATTN_THREAD_MIN_JOBS && T >= LLM_ATTN_THREAD_MIN_SEQ) {
        AttnJob proto = {
            .is_backward = 0, .T = T, .C = C, .NH = NH,
            .out = out, .preatt = preatt, .att = att, .inp = inp
        };
        dispatch_attention(&proto, total_jobs);
        return;
    }
#endif
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < NH; h++) {
            attention_forward_head(out, preatt, att, inp, T, C, NH, b, h);
        }
    }
}

void attention_backward(float *dinp, float *dpreatt, float *datt,
                        const float *dout, const float *inp, const float *att,
                        int B, int T, int C, int NH) {
#ifdef USE_THREADS
    int total_jobs = B * NH;
    if (total_jobs >= LLM_ATTN_THREAD_MIN_JOBS && T >= LLM_ATTN_THREAD_MIN_SEQ) {
        AttnJob proto = {
            .is_backward = 1, .T = T, .C = C, .NH = NH,
            .dinp = dinp, .dpreatt = dpreatt, .datt = datt,
            .dout = dout, .inp = inp, .att_const = att
        };
        dispatch_attention(&proto, total_jobs);
        return;
    }
#endif
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < NH; h++) {
            attention_backward_head(dinp, dpreatt, datt, dout, inp, att, T, C, NH, b, h);
        }
    }
}
