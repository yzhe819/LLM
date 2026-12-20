#include "unity.h"
#include "test_helpers.h"
#include "layers.h"

#include <stdlib.h>

static void test_layernorm_forward_and_backward(void) {
    const float x[4]  = {1.0f, 3.0f, 5.0f, 7.0f};
    const float w0[4] = {2.0f, 2.0f, 2.0f, 2.0f};
    const float b0[4] = {0.5f, -0.5f, 0.5f, -0.5f};
    float y[4];
    float y2[4];
    float mean0[1];
    float rstd0[1];

    layernorm_forward(y, mean0, rstd0, x, w0, b0, 1, 1, 4);
    layernorm_forward(y2, NULL, NULL, x, w0, b0, 1, 1, 4);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 4.0f, mean0[0]);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 1.0f / sqrtf(5.0f + 1e-5f), rstd0[0]);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(y, y2, 4, 1e-6f);

    const int B = 2;
    const int T = 2;
    const int C = 4;
    const int N = B * T * C;

    float inp[16] = {
        0.5f, -1.2f, 2.3f, 0.1f, -0.4f, 0.9f, -1.5f, 1.8f,
        1.1f,  0.3f, -0.7f, 2.0f, -2.1f, 0.4f,  0.8f, -0.2f
    };
    float w[4] = {1.2f, 0.8f, -0.5f, 1.5f};
    float b[4] = {0.1f, -0.2f, 0.3f, -0.4f};
    const float dout[16] = {
        0.3f, -0.7f,  0.5f, 1.1f, -0.2f, 0.4f,  0.9f, -0.6f,
        0.8f,  0.1f, -0.3f, 0.2f, -0.5f, 0.7f, -0.9f,  0.6f
    };

    float out[16];
    float mean[4];
    float rstd[4];
    float tmp[16];
    float tmp_mean[4];
    float tmp_rstd[4];
    float dinp[16] = {0};
    float dw[4]    = {0};
    float db[4]    = {0};

    layernorm_forward(out, mean, rstd, inp, w, b, B, T, C);
    layernorm_backward(dinp, dw, db, dout, inp, w, mean, rstd, B, T, C);

    const float  eps        = 1e-3f;
    float       *targets[3] = {inp, w, b};
    const float *grads[3]   = {dinp, dw, db};
    const int    lens[3]    = {N, C, C};

    for (int k = 0; k < 3; k++) {
        for (int i = 0; i < lens[k]; i++) {
            float orig = targets[k][i];

            targets[k][i] = orig + eps;
            layernorm_forward(tmp, tmp_mean, tmp_rstd, inp, w, b, B, T, C);
            float loss_plus = test_dot_loss(tmp, dout, N);

            targets[k][i] = orig - eps;
            layernorm_forward(tmp, tmp_mean, tmp_rstd, inp, w, b, B, T, C);
            float loss_minus = test_dot_loss(tmp, dout, N);

            targets[k][i] = orig;
            float numeric_grad = (loss_plus - loss_minus) / (2.0f * eps);
            TEST_ASSERT_FLOAT_WITHIN(2e-3f, numeric_grad, grads[k][i]);
        }
    }
}

static void test_layernorm_parallel_matches_single_token_reference(void) {
    const int B  = 2;
    const int T  = 32; /* B*T = 64 >= 2 * LLM_PARALLEL_MIN_TOKENS -> triggers parallel path */
    const int C  = 16;
    const int BT = B * T;
    const int N  = BT * C;

    float *inp      = MALLOC_CHECK((size_t)N * sizeof(float));
    float *dout     = MALLOC_CHECK((size_t)N * sizeof(float));
    float *out_par  = MALLOC_CHECK((size_t)N * sizeof(float));
    float *out_ref  = MALLOC_CHECK((size_t)N * sizeof(float));
    float *mean_par = MALLOC_CHECK((size_t)BT * sizeof(float));
    float *rstd_par = MALLOC_CHECK((size_t)BT * sizeof(float));
    float *mean_ref = MALLOC_CHECK((size_t)BT * sizeof(float));
    float *rstd_ref = MALLOC_CHECK((size_t)BT * sizeof(float));
    float *dinp_par = CALLOC_CHECK((size_t)N, sizeof(float));
    float *dinp_ref = CALLOC_CHECK((size_t)N, sizeof(float));
    float  w[16];
    float  b[16];
    float  dw_par[16] = {0};
    float  db_par[16] = {0};
    float  dw_ref[16] = {0};
    float  db_ref[16] = {0};

    uint64_t rng = 7777ULL;
    for (int i = 0; i < N; i++) {
        inp[i]  = llm_rand_normal(&rng);
        dout[i] = llm_rand_normal(&rng);
    }
    for (int i = 0; i < C; i++) {
        w[i] = 1.0f + 0.1f * llm_rand_normal(&rng);
        b[i] = 0.1f * llm_rand_normal(&rng);
    }

    layernorm_forward(out_par, mean_par, rstd_par, inp, w, b, B, T, C);
    layernorm_backward(dinp_par, dw_par, db_par, dout, inp, w, mean_par, rstd_par, B, T, C);

    /* Run token-by-token (B=1, T=1) reference to verify parallel reduction matches identically. */
    for (int bt = 0; bt < BT; bt++) {
        size_t off = (size_t)bt * (size_t)C;
        layernorm_forward(out_ref + off, mean_ref + bt, rstd_ref + bt, inp + off, w, b, 1, 1, C);
        layernorm_backward(dinp_ref + off, dw_ref, db_ref, dout + off, inp + off, w,
                           mean_ref + bt, rstd_ref + bt, 1, 1, C);
    }

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(out_ref,  out_par,  (size_t)N, 1e-5f);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(dinp_ref, dinp_par, (size_t)N, 1e-5f);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(dw_ref,   dw_par,   (size_t)C, 1e-4f);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(db_ref,   db_par,   (size_t)C, 1e-4f);

    free(inp);
    free(dout);
    free(out_par);
    free(out_ref);
    free(mean_par);
    free(rstd_par);
    free(mean_ref);
    free(rstd_ref);
    free(dinp_par);
    free(dinp_ref);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_layernorm_forward_and_backward);
    RUN_TEST(test_layernorm_parallel_matches_single_token_reference);
    return UNITY_END();
}
