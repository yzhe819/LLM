#include "layers.h"
#include <stddef.h>

#if defined(USE_ACCELERATE)
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#define LLM_USE_CBLAS 1
#elif defined(USE_OPENBLAS)
#include <cblas.h>
#define LLM_USE_CBLAS 1
#endif

/*
 * Layer 3: Matrix Multiplication / Linear Projection
 *
 * Computes the batched linear projection:
 *   out = inp @ weight^T + bias
 *
 * Shapes (flattened over M = B * T tokens):
 *   inp    : (M, C)
 *   weight : (OC, C)   row-major, matching PyTorch nn.Linear & karpathy/llm.c
 *   bias   : (OC)      optional (may be NULL, e.g. for output lm_head)
 *   out    : (M, OC)
 *
 * Build modes:
 *   - macOS (`USE_ACCELERATE=1`): Apple Accelerate cblas_sgemm
 *   - Linux (`USE_OPENBLAS=1`)  : OpenBLAS cblas_sgemm
 *   - Portable pure C11         : textbook C loops (all flags 0)
 * All backends produce mathematically identical results (verified in tests/).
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
    /* out (M x OC) = inp (M x C) * weight^T (C x OC) */
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                M, OC, C,
                1.0f, inp, C, weight, C,
                0.0f, out, OC);

    if (bias != NULL) {
        for (int m = 0; m < M; m++) {
            float *out_row = out + (size_t)m * OC;
            for (int o = 0; o < OC; o++) {
                out_row[o] += bias[o];
            }
        }
    }
#else
    for (int m = 0; m < M; m++) {
        const float *inp_row = inp + (size_t)m * C;
        float       *out_row = out + (size_t)m * OC;
        for (int o = 0; o < OC; o++) {
            const float *w_row = weight + (size_t)o * C;
            float acc = (bias != NULL) ? bias[o] : 0.0f;
            for (int i = 0; i < C; i++) {
                acc += inp_row[i] * w_row[i];
            }
            out_row[o] = acc;
        }
    }
#endif
}

void matmul_backward(float *dinp, float *dweight, float *dbias,
                     const float *dout, const float *inp, const float *weight,
                     int B, int T, int C, int OC) {
    /*
     * Backward equations (all accumulate via `+=`):
     *   dinp    += dout @ weight      -> (M, OC) @ (OC, C) = (M, C)
     *   dweight += dout^T @ inp       -> (OC, M) @ (M, C)  = (OC, C)
     *   dbias   += sum_m dout[m, :]   -> (OC,)
     */
    int M = B * T;

#ifdef LLM_USE_CBLAS
    /* 1. Gradient w.r.t. input: dinp += dout * weight */
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                M, C, OC,
                1.0f, dout, OC, weight, C,
                1.0f, dinp, C);

    /* 2. Gradient w.r.t. weight: dweight += dout^T * inp */
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                OC, C, M,
                1.0f, dout, OC, inp, C,
                1.0f, dweight, C);

    /* 3. Gradient w.r.t. bias */
    if (dbias != NULL) {
        for (int m = 0; m < M; m++) {
            const float *dout_row = dout + (size_t)m * OC;
            for (int o = 0; o < OC; o++) {
                dbias[o] += dout_row[o];
            }
        }
    }
#else
    /* 1. Gradient w.r.t. input */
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

    /* 2. Gradient w.r.t. weight and bias */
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
        if (dbias != NULL) {
            dbias[o] += db_acc;
        }
    }
#endif
}
