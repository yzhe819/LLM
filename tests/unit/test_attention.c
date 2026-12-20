#include "unity.h"
#include "test_helpers.h"
#include "layers.h"

#include <stdlib.h>

static void test_attention_forward_is_strictly_causal(void) {
    const int B  = 1;
    const int T  = 4;
    const int C  = 4;
    const int NH = 2;

    uint64_t rng = 99ULL;
    float inp[48];
    float inp_perturbed[48];
    float out1[16];
    float out2[16];
    float preatt[32];
    float att[32];

    for (int i = 0; i < 48; i++) {
        inp[i] = llm_rand_normal(&rng) * 0.5f;
    }
    attention_forward(out1, preatt, att, inp, B, T, C, NH);

    for (int h = 0; h < NH; h++) {
        for (int t = 0; t < T; t++) {
            float row_sum = 0.0f;
            for (int t2 = 0; t2 < T; t2++) {
                float weight = att[(h * T + t) * T + t2];
                if (t2 > t) {
                    TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, weight);
                } else {
                    TEST_ASSERT_GREATER_OR_EQUAL(0.0f, weight);
                    row_sum += weight;
                }
            }
            TEST_ASSERT_FLOAT_WITHIN(1e-5f, 1.0f, row_sum);
        }
    }

    /* Perturbing the final token must not affect any earlier position's output. */
    memcpy(inp_perturbed, inp, sizeof(inp));
    for (int i = 0; i < 3 * C; i++) {
        inp_perturbed[3 * (3 * C) + i] += 10.0f;
    }
    attention_forward(out2, preatt, att, inp_perturbed, B, T, C, NH);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(out1, out2, (size_t)(3 * C), 1e-6f);
}

static void test_attention_backward_matches_finite_differences(void) {
    const int B     = 2;
    const int T     = 3;
    const int C     = 4;
    const int NH    = 2;
    const int IN_N  = B * T * 3 * C;
    const int OUT_N = B * T * C;

    uint64_t rng = 321ULL;
    float inp[72];
    float dout[24];
    float out[24];
    float preatt[36];
    float att[36];
    float tmp_out[24];
    float tmp_pre[36];
    float tmp_att[36];
    float dinp[72] = {0};
    float dpre[36] = {0};
    float datt[36] = {0};

    for (int i = 0; i < IN_N; i++) {
        inp[i] = llm_rand_normal(&rng) * 0.4f;
    }
    for (int i = 0; i < OUT_N; i++) {
        dout[i] = llm_rand_normal(&rng) * 0.5f;
    }

    attention_forward(out, preatt, att, inp, B, T, C, NH);
    attention_backward(dinp, dpre, datt, dout, inp, att, B, T, C, NH);

    const float eps = 1e-3f;
    for (int i = 0; i < IN_N; i++) {
        float orig = inp[i];

        inp[i] = orig + eps;
        attention_forward(tmp_out, tmp_pre, tmp_att, inp, B, T, C, NH);
        float loss_plus = test_dot_loss(tmp_out, dout, OUT_N);

        inp[i] = orig - eps;
        attention_forward(tmp_out, tmp_pre, tmp_att, inp, B, T, C, NH);
        float loss_minus = test_dot_loss(tmp_out, dout, OUT_N);

        inp[i] = orig;
        float numeric_grad = (loss_plus - loss_minus) / (2.0f * eps);
        TEST_ASSERT_FLOAT_WITHIN(2e-3f, numeric_grad, dinp[i]);
    }
}

static void test_attention_multithreaded_path_forward_and_backward(void) {
    const int B  = 2;
    const int T  = 36;
    const int C  = 16;
    const int NH = 4;

    size_t in_n  = (size_t)B * (size_t)T * LLM_QKV_FACTOR * (size_t)C;
    size_t out_n = (size_t)B * (size_t)T * (size_t)C;
    size_t att_n = (size_t)B * (size_t)NH * (size_t)T * (size_t)T;

    float *inp  = MALLOC_CHECK(in_n * sizeof(float));
    float *out  = CALLOC_CHECK(out_n, sizeof(float));
    float *pre  = CALLOC_CHECK(att_n, sizeof(float));
    float *att  = CALLOC_CHECK(att_n, sizeof(float));
    float *dout = MALLOC_CHECK(out_n * sizeof(float));
    float *dinp = CALLOC_CHECK(in_n, sizeof(float));
    float *dpre = CALLOC_CHECK(att_n, sizeof(float));
    float *datt = CALLOC_CHECK(att_n, sizeof(float));

    uint64_t rng = 54321ULL;
    for (size_t i = 0; i < in_n; i++) {
        inp[i] = llm_rand_normal(&rng) * 0.3f;
    }
    for (size_t i = 0; i < out_n; i++) {
        dout[i] = llm_rand_normal(&rng) * 0.3f;
    }

    attention_forward(out, pre, att, inp, B, T, C, NH);
    attention_backward(dinp, dpre, datt, dout, inp, att, B, T, C, NH);

    for (int b = 0; b < B; b++) {
        for (int h = 0; h < NH; h++) {
            float last_row_sum = 0.0f;
            size_t head_base = ((size_t)b * (size_t)NH + (size_t)h) * (size_t)T * (size_t)T;
            for (int t2 = 0; t2 < T; t2++) {
                last_row_sum += att[head_base + (size_t)(T - 1) * (size_t)T + (size_t)t2];
            }
            TEST_ASSERT_FLOAT_WITHIN(1e-4f, 1.0f, last_row_sum);
            TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, att[head_base + 1]);
        }
    }
    for (size_t i = 0; i < in_n; i++) {
        TEST_ASSERT_FLOAT_IS_FINITE(dinp[i]);
    }

    /* Spot-check BLAS + parallel backward gradients against central finite differences. */
    float *tmp_out = CALLOC_CHECK(out_n, sizeof(float));
    float *tmp_pre = CALLOC_CHECK(att_n, sizeof(float));
    float *tmp_att = CALLOC_CHECK(att_n, sizeof(float));
    const float eps = 1e-3f;
    size_t step = in_n / 8;
    for (size_t idx = 0; idx < in_n; idx += step) {
        float orig = inp[idx];

        inp[idx] = orig + eps;
        attention_forward(tmp_out, tmp_pre, tmp_att, inp, B, T, C, NH);
        float lp = test_dot_loss(tmp_out, dout, (int)out_n);

        inp[idx] = orig - eps;
        attention_forward(tmp_out, tmp_pre, tmp_att, inp, B, T, C, NH);
        float lm = test_dot_loss(tmp_out, dout, (int)out_n);

        inp[idx] = orig;
        float num = (lp - lm) / (2.0f * eps);
        TEST_ASSERT_FLOAT_WITHIN(3e-3f, num, dinp[idx]);
    }

    free(tmp_out);
    free(tmp_pre);
    free(tmp_att);
    free(inp);
    free(out);
    free(pre);
    free(att);
    free(dout);
    free(dinp);
    free(dpre);
    free(datt);
}

static void test_attention_kv_step_matches_batched_forward(void) {
    const int T  = 6;
    const int C  = 8;
    const int NH = 2;

    float inp[144]; /* T * 3 * C */
    float out_full[48];
    float preatt[72];
    float att[72];

    uint64_t rng = 8080ULL;
    for (int i = 0; i < 144; i++) {
        inp[i] = llm_rand_normal(&rng) * 0.5f;
    }
    attention_forward(out_full, preatt, att, inp, 1, T, C, NH);

    float k_layer[48] = {0};
    float v_layer[48] = {0};
    float scores[6]   = {0};
    float out_step[8] = {0};

    for (int pos = 0; pos < T; pos++) {
        attention_kv_step(out_step, k_layer, v_layer, scores,
                          inp + (size_t)pos * (size_t)(3 * C), T, pos, C, NH);
        TEST_ASSERT_EQUAL_FLOAT_ARRAY(out_full + (size_t)pos * (size_t)C,
                                      out_step, (size_t)C, 1e-5f);
    }
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_attention_forward_is_strictly_causal);
    RUN_TEST(test_attention_backward_matches_finite_differences);
    RUN_TEST(test_attention_multithreaded_path_forward_and_backward);
    RUN_TEST(test_attention_kv_step_matches_batched_forward);
    return UNITY_END();
}
