#include "layers.h"
#include "constants.h"
#include "parallel.h"
#include "utils.h"

#include <math.h>
#include <stdlib.h>

/*
 * Layer 2: Pre-LN Layer Normalization
 *
 * Forward : norm = (x - mean) * rstd,  rstd = 1 / sqrt(var + eps),  out = norm * w + b
 * Backward: dnorm = dout * w,  dx += rstd * (dnorm - mean(dnorm) - norm * mean(dnorm * norm))
 * Shapes  : inp, out (B, T, C); mean, rstd (B, T) [nullable in inference]; w, b (C)
 */

typedef struct {
    float       *out;
    float       *mean;
    float       *rstd;
    const float *inp;
    const float *weight;
    const float *bias;
    int          C;
} LayerNormFwdCtx;

static void layernorm_fwd_worker(size_t start, size_t end, int worker_id, void *raw_ctx) {
    (void)worker_id;
    const LayerNormFwdCtx *ctx = (const LayerNormFwdCtx *)raw_ctx;
    int   C     = ctx->C;
    float inv_c = 1.0f / (float)C;

    for (size_t bt = start; bt < end; bt++) {
        const float *x = ctx->inp + bt * (size_t)C;
        float       *y = ctx->out + bt * (size_t)C;

        float m = 0.0f;
        for (int i = 0; i < C; i++) {
            m += x[i];
        }
        m *= inv_c;

        float var = 0.0f;
        for (int i = 0; i < C; i++) {
            float diff = x[i] - m;
            var += diff * diff;
        }
        var *= inv_c;

        float s = 1.0f / sqrtf(var + LLM_LAYERNORM_EPS);
        for (int i = 0; i < C; i++) {
            float norm = (x[i] - m) * s;
            y[i] = norm * ctx->weight[i] + ctx->bias[i];
        }

        if (ctx->mean) ctx->mean[bt] = m;
        if (ctx->rstd) ctx->rstd[bt] = s;
    }
}

void layernorm_forward(float *out, float *mean, float *rstd,
                       const float *inp, const float *weight, const float *bias,
                       int B, int T, int C) {
    size_t num_tokens = (size_t)B * (size_t)T;
    LayerNormFwdCtx ctx = {
        .out = out, .mean = mean, .rstd = rstd,
        .inp = inp, .weight = weight, .bias = bias, .C = C
    };
    llm_parallel_for(num_tokens, LLM_PARALLEL_MIN_TOKENS, layernorm_fwd_worker, &ctx);
}

typedef struct {
    float       *dinp;
    float       *dweight;
    float       *dbias;
    float       *partial_buf; /* Per-worker [dw_w(C), db_w(C)] when parallel, else NULL */
    const float *dout;
    const float *inp;
    const float *weight;
    const float *mean;
    const float *rstd;
    int          C;
} LayerNormBwdCtx;

static void layernorm_bwd_worker(size_t start, size_t end, int worker_id, void *raw_ctx) {
    const LayerNormBwdCtx *ctx = (const LayerNormBwdCtx *)raw_ctx;
    int   C     = ctx->C;
    float inv_c = 1.0f / (float)C;

    float *dw_dst = ctx->partial_buf
                  ? (ctx->partial_buf + (size_t)worker_id * 2 * (size_t)C)
                  : ctx->dweight;
    float *db_dst = ctx->partial_buf
                  ? (dw_dst + (size_t)C)
                  : ctx->dbias;

    for (size_t bt = start; bt < end; bt++) {
        const float *dout_bt = ctx->dout + bt * (size_t)C;
        const float *inp_bt  = ctx->inp + bt * (size_t)C;
        float       *dinp_bt = ctx->dinp + bt * (size_t)C;
        float m = ctx->mean[bt];
        float s = ctx->rstd[bt];

        /* Pass 1: channel-wise reductions */
        float dnorm_mean      = 0.0f;
        float dnorm_norm_mean = 0.0f;
        for (int i = 0; i < C; i++) {
            float norm  = (inp_bt[i] - m) * s;
            float dnorm = ctx->weight[i] * dout_bt[i];
            dnorm_mean      += dnorm;
            dnorm_norm_mean += dnorm * norm;
        }
        dnorm_mean      *= inv_c;
        dnorm_norm_mean *= inv_c;

        /* Pass 2: accumulate into per-worker dbias, dweight, and disjoint dinp_bt */
        for (int i = 0; i < C; i++) {
            float norm  = (inp_bt[i] - m) * s;
            float dnorm = ctx->weight[i] * dout_bt[i];
            db_dst[i]  += dout_bt[i];
            dw_dst[i]  += norm * dout_bt[i];
            dinp_bt[i] += (dnorm - dnorm_mean - norm * dnorm_norm_mean) * s;
        }
    }
}

void layernorm_backward(float *dinp, float *dweight, float *dbias,
                        const float *dout, const float *inp, const float *weight,
                        const float *mean, const float *rstd, int B, int T, int C) {
    size_t num_tokens = (size_t)B * (size_t)T;
    int    n_threads  = llm_parallel_num_threads();
    int    use_par    = (n_threads > 1 && num_tokens >= 2 * LLM_PARALLEL_MIN_TOKENS);

    float *partial_buf = NULL;
    if (use_par) {
        partial_buf = (float *)CALLOC_CHECK((size_t)n_threads * 2 * (size_t)C, sizeof(float));
    }

    LayerNormBwdCtx ctx = {
        .dinp = dinp, .dweight = dweight, .dbias = dbias,
        .partial_buf = partial_buf,
        .dout = dout, .inp = inp, .weight = weight,
        .mean = mean, .rstd = rstd, .C = C
    };

    if (use_par) {
        llm_parallel_for(num_tokens, LLM_PARALLEL_MIN_TOKENS, layernorm_bwd_worker, &ctx);
        for (int w = 0; w < n_threads; w++) {
            const float *dw_w = partial_buf + (size_t)w * 2 * (size_t)C;
            const float *db_w = dw_w + (size_t)C;
            for (int i = 0; i < C; i++) {
                dweight[i] += dw_w[i];
                dbias[i]   += db_w[i];
            }
        }
        free(partial_buf);
    } else {
        layernorm_bwd_worker(0, num_tokens, 0, &ctx);
    }
}
