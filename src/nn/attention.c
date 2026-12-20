#include "layers.h"
#include "constants.h"
#include <float.h>
#include <math.h>
#include <stddef.h>

#ifdef USE_THREADS
#include <pthread.h>
#endif

/*
 * Layer 4: Multi-Head Causal Self-Attention (with optional POSIX pthread parallelism)
 *
 * Each (batch, head) slice operates on completely disjoint slices of `out`,
 * `preatt`, `att`, and `dinp`, so parallelizing across (B * NH) heads requires
 * zero locks and produces bit-identical results to single-threaded execution.
 */

static void attention_forward_head(float *out, float *preatt, float *att, const float *inp,
                                   int T, int C, int NH, int b, int h) {
    int C3 = LLM_QKV_FACTOR * C;
    int hs = C / NH;
    float scale = 1.0f / sqrtf((float)hs);

    for (int t = 0; t < T; t++) {
        const float *query_t = inp + ((size_t)b * T + t) * C3 + h * hs;
        size_t att_offset = (((size_t)b * NH + h) * T + t) * T;
        float *preatt_bth = preatt + att_offset;
        float *att_bth    = att    + att_offset;

        float maxval = -FLT_MAX;
        for (int t2 = 0; t2 <= t; t2++) {
            const float *key_t2 = inp + ((size_t)b * T + t2) * C3 + h * hs + C;
            float dot = 0.0f;
            for (int i = 0; i < hs; i++) dot += query_t[i] * key_t2[i];
            dot *= scale;
            if (dot > maxval) maxval = dot;
            preatt_bth[t2] = dot;
        }

        float expsum = 0.0f;
        for (int t2 = 0; t2 <= t; t2++) {
            float expv = expf(preatt_bth[t2] - maxval);
            expsum += expv;
            att_bth[t2] = expv;
        }
        float inv_expsum = (expsum == 0.0f) ? 0.0f : (1.0f / expsum);
        for (int t2 = 0; t2 <= t; t2++) att_bth[t2] *= inv_expsum;
        for (int t2 = t + 1; t2 < T; t2++) att_bth[t2] = 0.0f;

        float *out_bth = out + ((size_t)b * T + t) * C + h * hs;
        for (int i = 0; i < hs; i++) out_bth[i] = 0.0f;
        for (int t2 = 0; t2 <= t; t2++) {
            const float *value_t2 = inp + ((size_t)b * T + t2) * C3 + h * hs + 2 * C;
            float a = att_bth[t2];
            for (int i = 0; i < hs; i++) out_bth[i] += a * value_t2[i];
        }
    }
}

static void attention_backward_head(float *dinp, float *dpreatt, float *datt,
                                    const float *dout, const float *inp, const float *att,
                                    int T, int C, int NH, int b, int h) {
    int C3 = LLM_QKV_FACTOR * C;
    int hs = C / NH;
    float scale = 1.0f / sqrtf((float)hs);

    for (int t = 0; t < T; t++) {
        size_t att_offset = (((size_t)b * NH + h) * T + t) * T;
        const float *att_bth     = att     + att_offset;
        float       *datt_bth    = datt    + att_offset;
        float       *dpreatt_bth = dpreatt + att_offset;
        const float *dout_bth    = dout    + ((size_t)b * T + t) * C + h * hs;

        for (int t2 = 0; t2 <= t; t2++) {
            datt_bth[t2] = 0.0f;
            dpreatt_bth[t2] = 0.0f;
        }

        /* Stage 3 backward: weighted sum of values */
        for (int t2 = 0; t2 <= t; t2++) {
            const float *value_t2  = inp  + ((size_t)b * T + t2) * C3 + h * hs + 2 * C;
            float       *dvalue_t2 = dinp + ((size_t)b * T + t2) * C3 + h * hs + 2 * C;
            float a = att_bth[t2];
            float da = 0.0f;
            for (int i = 0; i < hs; i++) {
                da += value_t2[i] * dout_bth[i];
                dvalue_t2[i] += a * dout_bth[i];
            }
            datt_bth[t2] = da;
        }

        /* Stage 2 backward: O(T) causal softmax */
        float dot_att_datt = 0.0f;
        for (int t2 = 0; t2 <= t; t2++) dot_att_datt += att_bth[t2] * datt_bth[t2];
        for (int t2 = 0; t2 <= t; t2++) dpreatt_bth[t2] = att_bth[t2] * (datt_bth[t2] - dot_att_datt);

        /* Stage 1 backward: scaled Q · K^T */
        const float *query_t  = inp  + ((size_t)b * T + t) * C3 + h * hs;
        float       *dquery_t = dinp + ((size_t)b * T + t) * C3 + h * hs;
        for (int t2 = 0; t2 <= t; t2++) {
            const float *key_t2  = inp  + ((size_t)b * T + t2) * C3 + h * hs + C;
            float       *dkey_t2 = dinp + ((size_t)b * T + t2) * C3 + h * hs + C;
            float dp = dpreatt_bth[t2] * scale;
            for (int i = 0; i < hs; i++) {
                dquery_t[i] += key_t2[i] * dp;
                dkey_t2[i]  += query_t[i] * dp;
            }
        }
    }
}

#ifdef USE_THREADS
typedef struct {
    int is_backward;
    int start_job, end_job;
    int T, C, NH;
    float *out, *preatt, *att;
    float *dinp, *dpreatt, *datt;
    const float *dout, *inp, *att_const;
} AttnThreadArgs;

static void *attention_worker(void *arg) {
    AttnThreadArgs *a = (AttnThreadArgs *)arg;
    for (int job = a->start_job; job < a->end_job; job++) {
        int b = job / a->NH;
        int h = job % a->NH;
        if (a->is_backward) {
            attention_backward_head(a->dinp, a->dpreatt, a->datt,
                                    a->dout, a->inp, a->att_const,
                                    a->T, a->C, a->NH, b, h);
        } else {
            attention_forward_head(a->out, a->preatt, a->att, a->inp,
                                   a->T, a->C, a->NH, b, h);
        }
    }
    return NULL;
}

static void dispatch_attention(const AttnThreadArgs *proto, int total_jobs) {
    int n_threads = (total_jobs < LLM_ATTN_MAX_THREADS) ? total_jobs : LLM_ATTN_MAX_THREADS;
    pthread_t      threads[LLM_ATTN_MAX_THREADS];
    AttnThreadArgs args[LLM_ATTN_MAX_THREADS];
    int chunk = (total_jobs + n_threads - 1) / n_threads;

    /* Run chunk 0 on the calling thread; spawn workers only for remaining chunks */
    AttnThreadArgs main_arg = *proto;
    main_arg.start_job = 0;
    main_arg.end_job   = (chunk < total_jobs) ? chunk : total_jobs;

    int spawned = 0;
    for (int i = 1; i < n_threads; i++) {
        int start = i * chunk;
        if (start >= total_jobs) break;
        int end = start + chunk;
        if (end > total_jobs) end = total_jobs;

        args[spawned] = *proto;
        args[spawned].start_job = start;
        args[spawned].end_job   = end;
        if (pthread_create(&threads[spawned], NULL, attention_worker, &args[spawned]) == 0) {
            spawned++;
        } else {
            attention_worker(&args[spawned]); /* Graceful inline fallback */
        }
    }
    attention_worker(&main_arg);
    for (int i = 0; i < spawned; i++) pthread_join(threads[i], NULL);
}
#endif

void attention_forward(float *out, float *preatt, float *att, const float *inp,
                       int B, int T, int C, int NH) {
#ifdef USE_THREADS
    int total_jobs = B * NH;
    if (total_jobs >= LLM_ATTN_THREAD_MIN_JOBS && T >= LLM_ATTN_THREAD_MIN_SEQ) {
        AttnThreadArgs proto = {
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
        AttnThreadArgs proto = {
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
