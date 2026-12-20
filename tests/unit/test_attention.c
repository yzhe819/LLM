#include "unity.h"
#include "test_helpers.h"
#include "layers.h"
#include <stdlib.h>

static void test_attention_forward_is_strictly_causal(void) {
    const int B = 1, T = 4, C = 4, NH = 2;
    uint64_t rng = 99ULL;
    float inp[48], inp2[48], out1[16], out2[16], pre[32], att[32];
    for (int i = 0; i < 48; i++) inp[i] = llm_rand_normal(&rng) * 0.5f;
    attention_forward(out1, pre, att, inp, B, T, C, NH);

    for (int h = 0; h < NH; h++) {
        for (int t = 0; t < T; t++) {
            float sum = 0.0f;
            for (int t2 = 0; t2 < T; t2++) {
                float a = att[(h * T + t) * T + t2];
                if (t2 > t) TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, a);
                else { TEST_ASSERT_GREATER_OR_EQUAL(0.0f, a); sum += a; }
            }
            TEST_ASSERT_FLOAT_WITHIN(1e-5f, 1.0f, sum);
        }
    }
    memcpy(inp2, inp, sizeof(inp));
    for (int i = 0; i < 3 * C; i++) inp2[3 * (3 * C) + i] += 10.0f;
    attention_forward(out2, pre, att, inp2, B, T, C, NH);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(out1, out2, 3 * C, 1e-6f);
}

static void test_attention_backward_matches_finite_differences(void) {
    const int B = 2, T = 3, C = 4, NH = 2, IN_N = 72, OUT_N = 24;
    uint64_t rng = 321ULL;
    float inp[72], dout[24], out[24], pre[36], att[36], tmp_o[24], tmp_p[36], tmp_a[36];
    float dinp[72] = {0}, dpre[36] = {0}, datt[36] = {0};
    for (int i = 0; i < IN_N; i++) inp[i] = llm_rand_normal(&rng) * 0.4f;
    for (int i = 0; i < OUT_N; i++) dout[i] = llm_rand_normal(&rng) * 0.5f;
    attention_forward(out, pre, att, inp, B, T, C, NH);
    attention_backward(dinp, dpre, datt, dout, inp, att, B, T, C, NH);

    const float eps = 1e-3f;
    for (int i = 0; i < IN_N; i++) {
        float orig = inp[i];
        inp[i] = orig + eps; attention_forward(tmp_o, tmp_p, tmp_a, inp, B, T, C, NH);
        float lp = test_dot_loss(tmp_o, dout, OUT_N);
        inp[i] = orig - eps; attention_forward(tmp_o, tmp_p, tmp_a, inp, B, T, C, NH);
        float lm = test_dot_loss(tmp_o, dout, OUT_N);
        inp[i] = orig;
        TEST_ASSERT_FLOAT_WITHIN(2e-3f, (lp - lm) / (2.0f * eps), dinp[i]);
    }
}

static void test_attention_multithreaded_path_forward_and_backward(void) {
    const int B = 2, T = 36, C = 16, NH = 4;
    size_t in_n = (size_t)B * T * LLM_QKV_FACTOR * C, out_n = (size_t)B * T * C;
    size_t att_n = (size_t)B * NH * T * T;
    float *inp = MALLOC_CHECK(in_n * sizeof(float)), *out = CALLOC_CHECK(out_n, sizeof(float));
    float *pre = CALLOC_CHECK(att_n, sizeof(float)), *att = CALLOC_CHECK(att_n, sizeof(float));
    float *dout = MALLOC_CHECK(out_n * sizeof(float)), *dinp = CALLOC_CHECK(in_n, sizeof(float));
    float *dpre = CALLOC_CHECK(att_n, sizeof(float)), *datt = CALLOC_CHECK(att_n, sizeof(float));
    uint64_t rng = 54321ULL;
    for (size_t i = 0; i < in_n; i++) inp[i] = llm_rand_normal(&rng) * 0.3f;
    for (size_t i = 0; i < out_n; i++) dout[i] = llm_rand_normal(&rng) * 0.3f;

    attention_forward(out, pre, att, inp, B, T, C, NH);
    attention_backward(dinp, dpre, datt, dout, inp, att, B, T, C, NH);
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < NH; h++) {
            float sum = 0.0f;
            for (int t2 = 0; t2 < T; t2++) sum += att[(((size_t)b * NH + h) * T + T - 1) * T + t2];
            TEST_ASSERT_FLOAT_WITHIN(1e-4f, 1.0f, sum);
            TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, att[(((size_t)b * NH + h) * T) * T + 1]);
        }
    }
    for (size_t i = 0; i < in_n; i++) TEST_ASSERT_FLOAT_IS_FINITE(dinp[i]);
    free(inp); free(out); free(pre); free(att); free(dout); free(dinp); free(dpre); free(datt);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_attention_forward_is_strictly_causal);
    RUN_TEST(test_attention_backward_matches_finite_differences);
    RUN_TEST(test_attention_multithreaded_path_forward_and_backward);
    return UNITY_END();
}
