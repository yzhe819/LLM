#include "layers.h"
#include "constants.h"
#include "parallel.h"

#if defined(USE_ACCELERATE)
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#define LLM_USE_CBLAS 1
#elif defined(USE_OPENBLAS)
#include <cblas.h>
#define LLM_USE_CBLAS 1
#endif

/*
 * Layer 3: Linear Projection (Matrix Multiplication)
 *
 * Forward : out = inp @ weight^T + bias     (M = B * T)
 * Backward: dinp += dout @ weight,  dweight += dout^T @ inp,  dbias += sum_m dout[m, :]
 * Shapes  : inp (M, C), weight (OC, C), bias (OC, nullable), out (M, OC)
 * Backends: Accelerate BLAS (macOS), OpenBLAS (Linux), or parallel 8-wide tiled C11.
 */

const char *matmul_backend_name(void) {
#if defined(USE_ACCELERATE)
    return "Apple Accelerate BLAS (cblas_sgemm)";
#elif defined(USE_OPENBLAS)
    return "OpenBLAS (cblas_sgemm)";
#else
    return "Pure C11 Reference";
#endif
}

#ifdef LLM_USE_CBLAS

typedef struct {
    float       *out;
    const float *bias;
    int          OC;
} BiasAddCtx;

static void bias_add_worker(size_t start, size_t end, int worker_id, void *raw_ctx) {
    (void)worker_id;
    const BiasAddCtx *ctx = (const BiasAddCtx *)raw_ctx;
    int OC = ctx->OC;
    for (size_t m = start; m < end; m++) {
        float *row = ctx->out + m * (size_t)OC;
        for (int o = 0; o < OC; o++) {
            row[o] += ctx->bias[o];
        }
    }
}

typedef struct {
    float       *dbias;
    const float *dout;
    int          M;
    int          OC;
} DbBiasCtx;

static void dbias_worker(size_t start, size_t end, int worker_id, void *raw_ctx) {
    (void)worker_id;
    const DbBiasCtx *ctx = (const DbBiasCtx *)raw_ctx;
    int M  = ctx->M;
    int OC = ctx->OC;

    for (size_t o_base = start; o_base < end; o_base++) {
        int o0 = (int)(o_base * LLM_VEC_BLOCK_SIZE);
        int o1 = o0 + LLM_VEC_BLOCK_SIZE;
        if (o1 > OC) o1 = OC;

        for (int m = 0; m < M; m++) {
            const float *row = ctx->dout + (size_t)m * (size_t)OC;
            for (int o = o0; o < o1; o++) {
                ctx->dbias[o] += row[o];
            }
        }
    }
}

#else /* Pure C11 Reference */

typedef struct {
    float       *out;
    const float *inp;
    const float *weight;
    const float *bias;
    int          M;
    int          C;
    int          OC;
} MatmulFwdCtx;

static void matmul_fwd_tile_worker(size_t start, size_t end, int worker_id, void *raw_ctx) {
    (void)worker_id;
    const MatmulFwdCtx *ctx = (const MatmulFwdCtx *)raw_ctx;
    int M  = ctx->M;
    int C  = ctx->C;
    int OC = ctx->OC;

    for (size_t tile_idx = start; tile_idx < end; tile_idx++) {
        int m0   = (int)(tile_idx * LLM_MATMUL_TILE);
        int tile = (M - m0 < LLM_MATMUL_TILE) ? (M - m0) : LLM_MATMUL_TILE;

        for (int o = 0; o < OC; o++) {
            const float *w_row = ctx->weight + (size_t)o * (size_t)C;
            float acc[LLM_MATMUL_TILE];
            float bval = ctx->bias ? ctx->bias[o] : 0.0f;

            for (int t = 0; t < tile; t++) {
                acc[t] = bval;
            }
            for (int i = 0; i < C; i++) {
                float w = w_row[i];
                for (int t = 0; t < tile; t++) {
                    acc[t] += ctx->inp[(size_t)(m0 + t) * (size_t)C + (size_t)i] * w;
                }
            }
            for (int t = 0; t < tile; t++) {
                ctx->out[(size_t)(m0 + t) * (size_t)OC + (size_t)o] = acc[t];
            }
        }
    }
}

typedef struct {
    float       *dinp;
    float       *dweight;
    float       *dbias;
    const float *dout;
    const float *inp;
    const float *weight;
    int          M;
    int          C;
    int          OC;
} MatmulBwdCtx;

static void matmul_bwd_dinp_worker(size_t start, size_t end, int worker_id, void *raw_ctx) {
    (void)worker_id;
    const MatmulBwdCtx *ctx = (const MatmulBwdCtx *)raw_ctx;
    int C  = ctx->C;
    int OC = ctx->OC;

    for (size_t m = start; m < end; m++) {
        const float *dout_row = ctx->dout + m * (size_t)OC;
        float       *dinp_row = ctx->dinp + m * (size_t)C;
        for (int o = 0; o < OC; o++) {
            const float *w_row = ctx->weight + (size_t)o * (size_t)C;
            float d = dout_row[o];
            for (int i = 0; i < C; i++) {
                dinp_row[i] += w_row[i] * d;
            }
        }
    }
}

static void matmul_bwd_dweight_worker(size_t start, size_t end, int worker_id, void *raw_ctx) {
    (void)worker_id;
    const MatmulBwdCtx *ctx = (const MatmulBwdCtx *)raw_ctx;
    int M  = ctx->M;
    int C  = ctx->C;
    int OC = ctx->OC;

    for (size_t o = start; o < end; o++) {
        float *dw_row = ctx->dweight + o * (size_t)C;
        float  db_acc = 0.0f;
        for (int m = 0; m < M; m++) {
            const float *inp_row = ctx->inp + (size_t)m * (size_t)C;
            float d = ctx->dout[(size_t)m * (size_t)OC + o];
            db_acc += d;
            for (int i = 0; i < C; i++) {
                dw_row[i] += inp_row[i] * d;
            }
        }
        if (ctx->dbias) ctx->dbias[o] += db_acc;
    }
}

#endif /* LLM_USE_CBLAS */

void matmul_forward(float *out, const float *inp, const float *weight, const float *bias,
                    int B, int T, int C, int OC) {
    int M = B * T;
#ifdef LLM_USE_CBLAS
    if (M == 1) {
        cblas_sgemv(CblasRowMajor, CblasNoTrans,
                    OC, C, 1.0f, weight, C, inp, 1, 0.0f, out, 1);
    } else {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    M, OC, C, 1.0f, inp, C, weight, C, 0.0f, out, OC);
    }
    if (bias) {
        size_t min_rows = (OC > 0 && OC < LLM_PARALLEL_MIN_ELEMS)
                        ? ((size_t)(LLM_PARALLEL_MIN_ELEMS / OC) + 1)
                        : 1;
        BiasAddCtx ctx = {.out = out, .bias = bias, .OC = OC};
        llm_parallel_for((size_t)M, min_rows, bias_add_worker, &ctx);
    }
#else
    size_t num_tiles = ((size_t)M + LLM_MATMUL_TILE - 1) / LLM_MATMUL_TILE;
    MatmulFwdCtx ctx = {
        .out = out, .inp = inp, .weight = weight, .bias = bias,
        .M = M, .C = C, .OC = OC
    };
    llm_parallel_for(num_tiles, 1, matmul_fwd_tile_worker, &ctx);
#endif
}

void matmul_backward(float *dinp, float *dweight, float *dbias,
                     const float *dout, const float *inp, const float *weight,
                     int B, int T, int C, int OC) {
    int M = B * T;
#ifdef LLM_USE_CBLAS
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                M, C, OC, 1.0f, dout, OC, weight, C, 1.0f, dinp, C);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                OC, C, M, 1.0f, dout, OC, inp, C, 1.0f, dweight, C);
    if (dbias) {
        size_t num_blocks = ((size_t)OC + LLM_VEC_BLOCK_SIZE - 1) / LLM_VEC_BLOCK_SIZE;
        DbBiasCtx ctx = {.dbias = dbias, .dout = dout, .M = M, .OC = OC};
        if ((size_t)M * (size_t)OC >= 2 * LLM_PARALLEL_MIN_ELEMS && num_blocks > 1) {
            llm_parallel_for(num_blocks, 1, dbias_worker, &ctx);
        } else {
            dbias_worker(0, num_blocks, 0, &ctx);
        }
    }
#else
    MatmulBwdCtx ctx = {
        .dinp = dinp, .dweight = dweight, .dbias = dbias,
        .dout = dout, .inp = inp, .weight = weight,
        .M = M, .C = C, .OC = OC
    };
    size_t min_m = ((size_t)C * (size_t)OC >= LLM_PARALLEL_MIN_ELEMS) ? 1 : 8;
    size_t min_o = ((size_t)M * (size_t)C  >= LLM_PARALLEL_MIN_ELEMS) ? 1 : 8;
    llm_parallel_for((size_t)M,  min_m, matmul_bwd_dinp_worker,    &ctx);
    llm_parallel_for((size_t)OC, min_o, matmul_bwd_dweight_worker, &ctx);
#endif
}
