#include "unity.h"
#include "layers.h"
#include "utils.h"

#include <stdlib.h>
#include <string.h>

/* Unit tests covering src/layer_attention.c (causal masking + backward finite-diff) */

static float dot_loss(const float *out, const float *dout, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += out[i] * dout[i];
    return s;
}

static void test_attention_forward_is_strictly_causal(void) {
    const int B = 1, T = 4, C = 4, NH = 2;
    uint64_t rng = 99ULL;

    float inp[4 * 12];
    for (int i = 0; i < 4 * 12; i++) inp[i] = llm_rand_normal(&rng) * 0.5f;

    float out1[16], preatt1[2 * 16], att1[2 * 16];
    attention_forward(out1, preatt1, att1, inp, B, T, C, NH);

    /* Verify softmax weights sum to 1 and strictly mask t2 > t to 0 */
    for (int h = 0; h < NH; h++) {
        for (int t = 0; t < T; t++) {
            float row_sum = 0.0f;
            for (int t2 = 0; t2 < T; t2++) {
                float a = att1[(h * T + t) * T + t2];
                if (t2 > t) {
                    TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, a);
                } else {
                    TEST_ASSERT_GREATER_OR_EQUAL(0.0f, a);
                    row_sum += a;
                }
            }
            TEST_ASSERT_FLOAT_WITHIN(1e-5f, 1.0f, row_sum);
        }
    }

    /* Perturb future token t=3 drastically; outputs for t=0,1,2 MUST NOT change! */
    float inp2[4 * 12];
    memcpy(inp2, inp, sizeof(inp));
    for (int i = 0; i < 3 * C; i++) {
        inp2[3 * (3 * C) + i] += 10.0f;
    }

    float out2[16], preatt2[2 * 16], att2[2 * 16];
    attention_forward(out2, preatt2, att2, inp2, B, T, C, NH);

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(out1, out2, 3 * C, 1e-6f);
}

static void test_attention_backward_matches_finite_differences(void) {
    const int B = 2, T = 3, C = 4, NH = 2;
    const int INP_N = B * T * 3 * C;
    const int OUT_N = B * T * C;

    uint64_t rng = 321ULL;
    float inp[72], dout[24];
    for (int i = 0; i < INP_N; i++) inp[i] = llm_rand_normal(&rng) * 0.4f;
    for (int i = 0; i < OUT_N; i++) dout[i] = llm_rand_normal(&rng) * 0.5f;

    float out[24], preatt[36], att[36];
    float dinp[72] = {0}, dpreatt[36] = {0}, datt[36] = {0};

    attention_forward(out, preatt, att, inp, B, T, C, NH);
    attention_backward(dinp, dpreatt, datt, dout, inp, att, B, T, C, NH);

    const float eps = 1e-3f;
    float tmp_out[24], tmp_pre[36], tmp_att[36];

    for (int i = 0; i < INP_N; i++) {
        float orig = inp[i];
        inp[i] = orig + eps;
        attention_forward(tmp_out, tmp_pre, tmp_att, inp, B, T, C, NH);
        float lp = dot_loss(tmp_out, dout, OUT_N);

        inp[i] = orig - eps;
        attention_forward(tmp_out, tmp_pre, tmp_att, inp, B, T, C, NH);
        float lm = dot_loss(tmp_out, dout, OUT_N);

        inp[i] = orig;
        TEST_ASSERT_FLOAT_WITHIN(2e-3f, (lp - lm) / (2.0f * eps), dinp[i]);
    }
}

static void test_attention_multithreaded_path_forward_and_backward(void) {
    /* B=2, T=36 (>= LLM_ATTN_THREAD_MIN_SEQ=32), C=16, NH=4 -> exercises pthread pool! */
    const int B = 2, T = 36, C = 16, NH = 4;
    size_t inp_n = (size_t)B * T * LLM_QKV_FACTOR * C;
    size_t out_n = (size_t)B * T * C;
    size_t att_n = (size_t)B * NH * T * T;

    float *inp     = (float *)MALLOC_CHECK(inp_n * sizeof(float));
    float *out     = (float *)CALLOC_CHECK(out_n, sizeof(float));
    float *preatt  = (float *)CALLOC_CHECK(att_n, sizeof(float));
    float *att     = (float *)CALLOC_CHECK(att_n, sizeof(float));
    float *dout    = (float *)MALLOC_CHECK(out_n * sizeof(float));
    float *dinp    = (float *)CALLOC_CHECK(inp_n, sizeof(float));
    float *dpreatt = (float *)CALLOC_CHECK(att_n, sizeof(float));
    float *datt    = (float *)CALLOC_CHECK(att_n, sizeof(float));

    uint64_t rng = 54321ULL;
    for (size_t i = 0; i < inp_n; i++) inp[i]  = llm_rand_normal(&rng) * 0.3f;
    for (size_t i = 0; i < out_n; i++) dout[i] = llm_rand_normal(&rng) * 0.3f;

    attention_forward(out, preatt, att, inp, B, T, C, NH);
    attention_backward(dinp, dpreatt, datt, dout, inp, att, B, T, C, NH);

    /* Verify strict causality, softmax row sums == 1, and finite gradients */
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < NH; h++) {
            float sum_last = 0.0f;
            for (int t2 = 0; t2 < T; t2++) {
                sum_last += att[(((size_t)b * NH + h) * T + (T - 1)) * T + t2];
            }
            TEST_ASSERT_FLOAT_WITHIN(1e-4f, 1.0f, sum_last);
            /* Position t=0 must strictly mask t2=1..T-1 to 0 */
            TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, att[(((size_t)b * NH + h) * T + 0) * T + 1]);
        }
    }
    for (size_t i = 0; i < inp_n; i++) TEST_ASSERT_FLOAT_IS_FINITE(dinp[i]);

    free(inp); free(out); free(preatt); free(att);
    free(dout); free(dinp); free(dpreatt); free(datt);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_attention_forward_is_strictly_causal);
    RUN_TEST(test_attention_backward_matches_finite_differences);
    RUN_TEST(test_attention_multithreaded_path_forward_and_backward);
    return UNITY_END();
}
