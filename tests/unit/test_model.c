#include "unity.h"
#include "test_helpers.h"
#include "model.h"

#include <stdlib.h>

static void test_model_lifecycle_invariants_and_guards(void) {
    GPT2Config cfg = test_tiny_cfg();
    GPT2       m1;
    GPT2       m2;
    uint64_t   r1 = 2026ULL;
    uint64_t   r2 = 2026ULL;

    gpt2_alloc_empty(&m1, cfg);
    TEST_ASSERT_NOT_NULL(m1.params_memory);
    TEST_ASSERT_FLOAT_WITHIN(0.0f, -1.0f, m1.mean_loss);

    gpt2_zero_grad(&m1);
    gpt2_zero_grad(NULL);

    gpt2_ensure_optimizer_state(&m1);
    float *orig_m = m1.m_memory;
    orig_m[0] = 3.14f;
    gpt2_ensure_optimizer_state(&m1);
    TEST_ASSERT_EQUAL_PTR(orig_m, m1.m_memory);

    gpt2_free(&m1);
    gpt2_free(NULL);
    gpt2_free(&m1);

    gpt2_init_random(&m1, cfg, &r1);
    gpt2_init_random(&m2, cfg, &r2);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(m1.params_memory, m2.params_memory, m1.num_parameters, 0.0f);

    for (int i = 0; i < cfg.num_layers * cfg.channels; i++) {
        TEST_ASSERT_FLOAT_WITHIN(0.0f, 1.0f, m1.params.ln1w[i]);
        TEST_ASSERT_FLOAT_WITHIN(0.0f, 1.0f, m1.params.ln2w[i]);
    }

    size_t wte_real = (size_t)cfg.vocab_size * (size_t)cfg.channels;
    size_t wte_pad  = (size_t)cfg.padded_vocab_size * (size_t)cfg.channels;
    for (size_t i = wte_real; i < wte_pad; i++) {
        TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, m1.params.wte[i]);
    }

    gpt2_print_summary(&m1);
    gpt2_print_summary(NULL);

    int inp1[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    int tgt1[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    int inp2[3]  = {1, 2, 3};
    int bad[3]   = {0, 999, 1};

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

    gpt2_free(&m1);
    gpt2_free(&m2);
}

static void test_full_16_tensor_finite_difference_gradient_check(void) {
    GPT2Config cfg = test_tiny_cfg();
    uint64_t   rng = 42ULL;
    GPT2       model;
    gpt2_init_random(&model, cfg, &rng);

    size_t wte_real = (size_t)cfg.vocab_size * (size_t)cfg.channels;
    size_t wte_pad  = (size_t)cfg.padded_vocab_size * (size_t)cfg.channels;
    for (size_t i = 0; i < model.num_parameters; i++) {
        if ((i < wte_real || i >= wte_pad) && model.params_memory[i] == 0.0f) {
            model.params_memory[i] = 0.05f * llm_rand_normal(&rng);
        }
    }

    int inputs[10]  = {1, 5, 2, 12, 0, 3, 7, 7, 1, 9};
    int targets[10] = {5, 2, 12, 0, 4, 7, 7, 1, 9, 6};

    gpt2_forward(&model, inputs, targets, 2, 5);
    gpt2_zero_grad(&model);
    gpt2_backward(&model);

    for (size_t i = wte_real; i < wte_pad; i++) {
        TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, model.grads.wte[i]);
    }

    float *analytic = MALLOC_CHECK(model.num_parameters * sizeof(float));
    memcpy(analytic, model.grads_memory, model.num_parameters * sizeof(float));

    float *ptrs[NUM_PARAMETER_TENSORS] = {
        model.params.wte,      model.params.wpe,
        model.params.ln1w,     model.params.ln1b,
        model.params.qkvw,     model.params.qkvb,
        model.params.attprojw, model.params.attprojb,
        model.params.ln2w,     model.params.ln2b,
        model.params.fcw,      model.params.fcb,
        model.params.fcprojw,  model.params.fcprojb,
        model.params.lnfw,     model.params.lnfb
    };

    const float eps = 1e-3f;
    for (int t = 0; t < NUM_PARAMETER_TENSORS; t++) {
        size_t limit  = (t == 0) ? wte_real : model.param_sizes[t];
        size_t stride = (limit > 12) ? (limit / 12) : 1;
        size_t base   = (size_t)(ptrs[t] - model.params_memory);

        for (size_t idx = 0; idx < limit; idx += stride) {
            float orig = ptrs[t][idx];

            ptrs[t][idx] = orig + eps;
            gpt2_forward(&model, inputs, targets, 2, 5);
            float loss_plus = model.mean_loss;

            ptrs[t][idx] = orig - eps;
            gpt2_forward(&model, inputs, targets, 2, 5);
            float loss_minus = model.mean_loss;

            ptrs[t][idx] = orig;

            float numeric = (loss_plus - loss_minus) / (2.0f * eps);
            float grad    = analytic[base + idx];
            float tol     = fmaxf(2e-3f, 2e-2f * fmaxf(fabsf(numeric), fabsf(grad)));
            TEST_ASSERT_FLOAT_WITHIN(tol, numeric, grad);
        }
    }

    gpt2_zero_grad(&model);
    for (size_t i = 0; i < model.num_parameters; i++) {
        TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, model.grads_memory[i]);
    }

    free(analytic);
    gpt2_free(&model);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_model_lifecycle_invariants_and_guards);
    RUN_TEST(test_full_16_tensor_finite_difference_gradient_check);
    return UNITY_END();
}
