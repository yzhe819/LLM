#include "layers.h"
#include "constants.h"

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
 * Backends: Accelerate BLAS (macOS), OpenBLAS (Linux), or 8-wide tiled pure C11.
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
        for (int m = 0; m < M; m++) {
            float *row = out + (size_t)m * OC;
            for (int o = 0; o < OC; o++) {
                row[o] += bias[o];
            }
        }
    }
#else
    /* Process LLM_MATMUL_TILE tokens at a time to reuse each loaded weight value. */
    for (int m0 = 0; m0 < M; m0 += LLM_MATMUL_TILE) {
        int tile = (M - m0 < LLM_MATMUL_TILE) ? (M - m0) : LLM_MATMUL_TILE;
        for (int o = 0; o < OC; o++) {
            const float *w_row = weight + (size_t)o * C;
            float acc[LLM_MATMUL_TILE];
            float bval = bias ? bias[o] : 0.0f;

            for (int t = 0; t < tile; t++) {
                acc[t] = bval;
            }
            for (int i = 0; i < C; i++) {
                float w = w_row[i];
                for (int t = 0; t < tile; t++) {
                    acc[t] += inp[(size_t)(m0 + t) * C + i] * w;
                }
            }
            for (int t = 0; t < tile; t++) {
                out[(size_t)(m0 + t) * OC + o] = acc[t];
            }
        }
    }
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
        for (int m = 0; m < M; m++) {
            const float *row = dout + (size_t)m * OC;
            for (int o = 0; o < OC; o++) {
                dbias[o] += row[o];
            }
        }
    }
#else
    /* 1. Gradient w.r.t. input: dinp += dout @ weight */
    for (int m = 0; m < M; m++) {
        const float *dout_row = dout + (size_t)m * OC;
        float       *dinp_row = dinp + (size_t)m * C;
        for (int o = 0; o < OC; o++) {
            const float *w_row = weight + (size_t)o * C;
            float d = dout_row[o];
            for (int i = 0; i < C; i++) {
                dinp_row[i] += w_row[i] * d;
            }
        }
    }

    /* 2. Gradient w.r.t. weight & bias: dweight += dout^T @ inp */
    for (int o = 0; o < OC; o++) {
        float *dw_row = dweight + (size_t)o * C;
        float db_acc = 0.0f;
        for (int m = 0; m < M; m++) {
            const float *inp_row = inp + (size_t)m * C;
            float d = dout[(size_t)m * OC + o];
            db_acc += d;
            for (int i = 0; i < C; i++) {
                dw_row[i] += inp_row[i] * d;
            }
        }
        if (dbias) dbias[o] += db_acc;
    }
#endif
}
