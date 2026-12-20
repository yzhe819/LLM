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

static void attention_forward_head(float *out, float *preatt, float *att, const float *inp,
                                   int T, int C, int NH, int b, int h) {
    int C3 = LLM_QKV_FACTOR * C, hs = C / NH;
    float scale = 1.0f / sqrtf((float)hs);

    for (int t = 0; t < T; t++) {
        const float *q = inp + ((size_t)b * T + t) * C3 + h * hs;
        size_t off = (((size_t)b * NH + h) * T + t) * T;
        float *pre = preatt + off, *a = att + off;

        float maxval = -FLT_MAX;
        for (int t2 = 0; t2 <= t; t2++) {
            const float *k = inp + ((size_t)b * T + t2) * C3 + h * hs + C;
            float dot = 0.0f;
            for (int i = 0; i < hs; i++) dot += q[i] * k[i];
            pre[t2] = dot * scale;
            if (pre[t2] > maxval) maxval = pre[t2];
        }
        float expsum = 0.0f;
        for (int t2 = 0; t2 <= t; t2++) {
            a[t2] = expf(pre[t2] - maxval);
            expsum += a[t2];
        }
        float inv = (expsum == 0.0f) ? 0.0f : (1.0f / expsum);
        for (int t2 = 0; t2 <= t; t2++) a[t2] *= inv;
        for (int t2 = t + 1; t2 < T; t2++) a[t2] = 0.0f;

        float *out_bth = out + ((size_t)b * T + t) * C + h * hs;
        for (int i = 0; i < hs; i++) out_bth[i] = 0.0f;
        for (int t2 = 0; t2 <= t; t2++) {
            const float *v = inp + ((size_t)b * T + t2) * C3 + h * hs + 2 * C;
            for (int i = 0; i < hs; i++) out_bth[i] += a[t2] * v[i];
        }
    }
}

static void attention_backward_head(float *dinp, float *dpreatt, float *datt,
                                    const float *dout, const float *inp, const float *att,
                                    int T, int C, int NH, int b, int h) {
    int C3 = LLM_QKV_FACTOR * C, hs = C / NH;
    float scale = 1.0f / sqrtf((float)hs);

    for (int t = 0; t < T; t++) {
        size_t off = (((size_t)b * NH + h) * T + t) * T;
        const float *a = att + off, *dout_bth = dout + ((size_t)b * T + t) * C + h * hs;
        float *da = datt + off, *dpre = dpreatt + off;

        for (int t2 = 0; t2 <= t; t2++) {
            const float *v = inp + ((size_t)b * T + t2) * C3 + h * hs + 2 * C;
            float *dv = dinp + ((size_t)b * T + t2) * C3 + h * hs + 2 * C;
            float acc = 0.0f;
            for (int i = 0; i < hs; i++) {
                acc += v[i] * dout_bth[i];
                dv[i] += a[t2] * dout_bth[i];
            }
            da[t2] = acc;
        }

        float dot = 0.0f;
        for (int t2 = 0; t2 <= t; t2++) dot += a[t2] * da[t2];
        for (int t2 = 0; t2 <= t; t2++) dpre[t2] = a[t2] * (da[t2] - dot);

        const float *q = inp + ((size_t)b * T + t) * C3 + h * hs;
        float *dq = dinp + ((size_t)b * T + t) * C3 + h * hs;
        for (int t2 = 0; t2 <= t; t2++) {
            const float *k = inp + ((size_t)b * T + t2) * C3 + h * hs + C;
            float *dk = dinp + ((size_t)b * T + t2) * C3 + h * hs + C;
            float dp = dpre[t2] * scale;
            for (int i = 0; i < hs; i++) {
                dq[i] += k[i] * dp;
                dk[i] += q[i] * dp;
            }
        }
    }
}

#ifdef USE_THREADS
typedef struct {
    int is_backward, start_job, end_job, T, C, NH;
    float *out, *preatt, *att, *dinp, *dpreatt, *datt;
    const float *dout, *inp, *att_const;
} AttnJob;

static void *attention_worker(void *arg) {
    AttnJob *a = (AttnJob *)arg;
    for (int job = a->start_job; job < a->end_job; job++) {
        int b = job / a->NH, h = job % a->NH;
        if (a->is_backward) {
            attention_backward_head(a->dinp, a->dpreatt, a->datt, a->dout, a->inp, a->att_const,
                                    a->T, a->C, a->NH, b, h);
        } else {
            attention_forward_head(a->out, a->preatt, a->att, a->inp, a->T, a->C, a->NH, b, h);
        }
    }
    return NULL;
}

static void dispatch_attention(const AttnJob *proto, int total_jobs) {
    int n_threads = (total_jobs < LLM_ATTN_MAX_THREADS) ? total_jobs : LLM_ATTN_MAX_THREADS;
    int chunk = (total_jobs + n_threads - 1) / n_threads;
    pthread_t threads[LLM_ATTN_MAX_THREADS];
    AttnJob   args[LLM_ATTN_MAX_THREADS];
    AttnJob   main_arg = *proto;
    main_arg.start_job = 0;
    main_arg.end_job = (chunk < total_jobs) ? chunk : total_jobs;

    int spawned = 0;
    for (int i = 1; i < n_threads && i * chunk < total_jobs; i++) {
        int start = i * chunk, end = start + chunk;
        args[spawned] = *proto;
        args[spawned].start_job = start;
        args[spawned].end_job = (end < total_jobs) ? end : total_jobs;
        if (pthread_create(&threads[spawned], NULL, attention_worker, &args[spawned]) == 0) {
            spawned++;
        } else {
            attention_worker(&args[spawned]);
        }
    }
    attention_worker(&main_arg);
    for (int i = 0; i < spawned; i++) pthread_join(threads[i], NULL);
}
#endif

void attention_forward(float *out, float *preatt, float *att, const float *inp,
                       int B, int T, int C, int NH) {
#ifdef USE_THREADS
    if (B * NH >= LLM_ATTN_THREAD_MIN_JOBS && T >= LLM_ATTN_THREAD_MIN_SEQ) {
        AttnJob p = {.T = T, .C = C, .NH = NH, .out = out, .preatt = preatt, .att = att, .inp = inp};
        dispatch_attention(&p, B * NH);
        return;
    }
#endif
    for (int b = 0; b < B; b++)
        for (int h = 0; h < NH; h++)
            attention_forward_head(out, preatt, att, inp, T, C, NH, b, h);
}

void attention_backward(float *dinp, float *dpreatt, float *datt,
                        const float *dout, const float *inp, const float *att,
                        int B, int T, int C, int NH) {
#ifdef USE_THREADS
    if (B * NH >= LLM_ATTN_THREAD_MIN_JOBS && T >= LLM_ATTN_THREAD_MIN_SEQ) {
        AttnJob p = {.is_backward = 1, .T = T, .C = C, .NH = NH, .dinp = dinp, .dpreatt = dpreatt,
                     .datt = datt, .dout = dout, .inp = inp, .att_const = att};
        dispatch_attention(&p, B * NH);
        return;
    }
#endif
    for (int b = 0; b < B; b++)
        for (int h = 0; h < NH; h++)
            attention_backward_head(dinp, dpreatt, datt, dout, inp, att, T, C, NH, b, h);
}
