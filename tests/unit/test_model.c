#include "unity.h"
#include "test_helpers.h"
#include "model.h"
#include <stdlib.h>

static void test_model_lifecycle_invariants_and_guards(void) {
    GPT2Config cfg = test_tiny_cfg();
    GPT2 m1, m2; uint64_t r1 = 2026ULL, r2 = 2026ULL;
    gpt2_alloc_empty(&m1, cfg);
    TEST_ASSERT_NOT_NULL(m1.params_memory);
    TEST_ASSERT_FLOAT_WITHIN(0.0f, -1.0f, m1.mean_loss);
    gpt2_zero_grad(&m1); gpt2_zero_grad(NULL);
    gpt2_ensure_optimizer_state(&m1);
    float *orig_m = m1.m_memory; orig_m[0] = 3.14f;
    gpt2_ensure_optimizer_state(&m1);
    TEST_ASSERT_EQUAL_PTR(orig_m, m1.m_memory);
    gpt2_free(&m1); gpt2_free(NULL); gpt2_free(&m1);

    gpt2_init_random(&m1, cfg, &r1);
    gpt2_init_random(&m2, cfg, &r2);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(m1.params_memory, m2.params_memory, m1.num_parameters, 0.0f);
    for (int i = 0; i < cfg.num_layers * cfg.channels; i++) {
        TEST_ASSERT_FLOAT_WITHIN(0.0f, 1.0f, m1.params.ln1w[i]);
        TEST_ASSERT_FLOAT_WITHIN(0.0f, 1.0f, m1.params.ln2w[i]);
    }
    for (size_t i = (size_t)cfg.vocab_size * cfg.channels; i < (size_t)cfg.padded_vocab_size * cfg.channels; i++) {
        TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, m1.params.wte[i]);
    }
    gpt2_print_summary(&m1); gpt2_print_summary(NULL);

    int inp1[10] = {0,1,2,3,4, 5,6,7,8,9}, tgt1[10] = {1,2,3,4,5, 6,7,8,9,10};
    int inp2[3] = {1, 2, 3}, bad[3] = {0, 999, 1};
    TEST_ASSERT_EQUAL_INT(0, gpt2_forward(&m1, inp1, tgt1, 2, 5));
    TEST_ASSERT_GREATER_THAN(0.0f, m1.mean_loss);
    TEST_ASSERT_EQUAL_INT(0, gpt2_forward(&m1, inp2, NULL, 1, 3));
    TEST_ASSERT_FLOAT_WITHIN(0.0f, -1.0f, m1.mean_loss);
    TEST_ASSERT_EQUAL_INT(-1, gpt2_backward(&m1));
    TEST_ASSERT_EQUAL_INT(-1, gpt2_forward(&m1, bad, NULL, 1, 3));
    TEST_ASSERT_EQUAL_INT(-1, gpt2_forward(&m1, inp2, NULL, 0, 3));
    TEST_ASSERT_EQUAL_INT(-1, gpt2_forward(&m1, inp2, NULL, LLM_MAX_ALLOWED_BATCH + 1, 3));
    TEST_ASSERT_EQUAL_INT(-1, gpt2_forward(&m1, inp2, NULL, 1, 999));
    TEST_ASSERT_EQUAL_INT(-1, gpt2_forward(NULL, inp2, NULL, 1, 3));
    gpt2_free(&m1); gpt2_free(&m2);
}

static void test_full_16_tensor_finite_difference_gradient_check(void) {
    GPT2Config cfg = test_tiny_cfg();
    uint64_t rng = 42ULL;
    GPT2 m;
    gpt2_init_random(&m, cfg, &rng);
    size_t wte_real = (size_t)cfg.vocab_size * cfg.channels;
    size_t wte_pad  = (size_t)cfg.padded_vocab_size * cfg.channels;
    for (size_t i = 0; i < m.num_parameters; i++) {
        if ((i < wte_real || i >= wte_pad) && m.params_memory[i] == 0.0f) {
            m.params_memory[i] = 0.05f * llm_rand_normal(&rng);
        }
    }

    int inputs[10] = {1,5,2,12,0, 3,7,7,1,9}, targets[10] = {5,2,12,0,4, 7,7,1,9,6};
    gpt2_forward(&m, inputs, targets, 2, 5);
    gpt2_zero_grad(&m);
    gpt2_backward(&m);
    for (size_t i = wte_real; i < wte_pad; i++) TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, m.grads.wte[i]);

    float *ana = MALLOC_CHECK(m.num_parameters * sizeof(float));
    memcpy(ana, m.grads_memory, m.num_parameters * sizeof(float));
    float *ptrs[NUM_PARAMETER_TENSORS] = {
        m.params.wte, m.params.wpe, m.params.ln1w, m.params.ln1b, m.params.qkvw, m.params.qkvb,
        m.params.attprojw, m.params.attprojb, m.params.ln2w, m.params.ln2b, m.params.fcw,
        m.params.fcb, m.params.fcprojw, m.params.fcprojb, m.params.lnfw, m.params.lnfb
    };
    const float eps = 1e-3f;
    for (int t = 0; t < NUM_PARAMETER_TENSORS; t++) {
        size_t limit = (t == 0) ? wte_real : m.param_sizes[t];
        size_t stride = (limit > 12) ? (limit / 12) : 1;
        size_t base = (size_t)(ptrs[t] - m.params_memory);
        for (size_t idx = 0; idx < limit; idx += stride) {
            float orig = ptrs[t][idx];
            ptrs[t][idx] = orig + eps; gpt2_forward(&m, inputs, targets, 2, 5); float lp = m.mean_loss;
            ptrs[t][idx] = orig - eps; gpt2_forward(&m, inputs, targets, 2, 5); float lm = m.mean_loss;
            ptrs[t][idx] = orig;
            float num = (lp - lm) / (2.0f * eps), g = ana[base + idx];
            TEST_ASSERT_FLOAT_WITHIN(fmaxf(2e-3f, 2e-2f * fmaxf(fabsf(num), fabsf(g))), num, g);
        }
    }
    gpt2_zero_grad(&m);
    for (size_t i = 0; i < m.num_parameters; i++) TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, m.grads_memory[i]);
    free(ana); gpt2_free(&m);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_model_lifecycle_invariants_and_guards);
    RUN_TEST(test_full_16_tensor_finite_difference_gradient_check);
    return UNITY_END();
}
