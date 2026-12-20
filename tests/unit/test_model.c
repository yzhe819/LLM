#include "unity.h"
#include "model.h"
#include "utils.h"

#include <math.h>
#include <stdlib.h>

/* Unit tests covering every function in src/model/model.c */

static GPT2Config tiny_cfg(void) {
    GPT2Config cfg = {
        .max_seq_len       = 8,
        .vocab_size        = 13,
        .padded_vocab_size = 16,
        .num_layers        = 2,
        .num_heads         = 2,
        .channels          = 8
    };
    return cfg;
}

static void test_alloc_empty_and_free(void) {
    GPT2 model;
    gpt2_alloc_empty(&model, tiny_cfg());

    TEST_ASSERT_NOT_NULL(model.params_memory);
    TEST_ASSERT_GREATER_THAN(0U, model.num_parameters);
    TEST_ASSERT_FLOAT_WITHIN(0.0f, -1.0f, model.mean_loss);
    TEST_ASSERT_NULL(model.grads_memory);
    TEST_ASSERT_NULL(model.m_memory);
    TEST_ASSERT_NULL(model.v_memory);

    /* Ensure zero_grad is safe even before backward allocates grads */
    gpt2_zero_grad(&model);

    gpt2_free(&model);
    TEST_ASSERT_NULL(model.params_memory);
    TEST_ASSERT_EQUAL_SIZE_T(0, model.num_parameters);

    /* Freeing NULL or an already-freed model must be safe */
    gpt2_free(NULL);
    gpt2_free(&model);
}

static void test_init_random_invariants_and_reproducibility(void) {
    GPT2 m1, m2;
    uint64_t r1 = 2026ULL, r2 = 2026ULL;
    GPT2Config cfg = tiny_cfg();

    gpt2_init_random(&m1, cfg, &r1);
    gpt2_init_random(&m2, cfg, &r2);

    /* Same seed produces bit-identical weights */
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(m1.params_memory, m2.params_memory, m1.num_parameters, 0.0f);

    /* LayerNorm weights start at 1.0, biases at 0.0 */
    for (int i = 0; i < cfg.num_layers * cfg.channels; i++) {
        TEST_ASSERT_FLOAT_WITHIN(0.0f, 1.0f, m1.params.ln1w[i]);
        TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, m1.params.ln1b[i]);
        TEST_ASSERT_FLOAT_WITHIN(0.0f, 1.0f, m1.params.ln2w[i]);
        TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, m1.params.ln2b[i]);
    }
    for (int i = 0; i < cfg.channels; i++) {
        TEST_ASSERT_FLOAT_WITHIN(0.0f, 1.0f, m1.params.lnfw[i]);
        TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, m1.params.lnfb[i]);
    }

    /* Padded wte rows [V, Vp) must remain strictly 0 */
    size_t real_wte = (size_t)cfg.vocab_size * (size_t)cfg.channels;
    size_t pad_wte  = (size_t)cfg.padded_vocab_size * (size_t)cfg.channels;
    for (size_t i = real_wte; i < pad_wte; i++) {
        TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, m1.params.wte[i]);
    }

    gpt2_print_summary(&m1);
    gpt2_free(&m1);
    gpt2_free(&m2);
}

static void test_ensure_optimizer_state_is_lazy_and_idempotent(void) {
    GPT2 model;
    gpt2_alloc_empty(&model, tiny_cfg());

    gpt2_ensure_optimizer_state(&model);
    TEST_ASSERT_NOT_NULL(model.m_memory);
    TEST_ASSERT_NOT_NULL(model.v_memory);

    float *orig_m = model.m_memory;
    orig_m[0] = 3.14f;
    gpt2_ensure_optimizer_state(&model);
    TEST_ASSERT_EQUAL_PTR(orig_m, model.m_memory);
    TEST_ASSERT_FLOAT_WITHIN(0.0f, 3.14f, model.m_memory[0]);

    gpt2_free(&model);
}

static void test_forward_inference_training_and_dynamic_resize(void) {
    GPT2 model;
    uint64_t rng = 77ULL;
    gpt2_init_random(&model, tiny_cfg(), &rng);

    int inp1[10] = {0, 1, 2, 3, 4,  5, 6, 7, 8, 9};
    int tgt1[10] = {1, 2, 3, 4, 5,  6, 7, 8, 9, 10};

    /* Forward with targets computes finite positive cross-entropy loss */
    gpt2_forward(&model, inp1, tgt1, 2, 5);
    TEST_ASSERT_FLOAT_IS_FINITE(model.mean_loss);
    TEST_ASSERT_GREATER_THAN(0.0f, model.mean_loss);
    TEST_ASSERT_EQUAL_INT(2, model.batch_size);
    TEST_ASSERT_EQUAL_INT(5, model.seq_len);

    /* Switch to inference shape (B=1, T=3, targets=NULL): auto-resizes activations */
    int inp2[3] = {1, 2, 3};
    gpt2_forward(&model, inp2, NULL, 1, 3);
    TEST_ASSERT_FLOAT_WITHIN(0.0f, -1.0f, model.mean_loss);
    TEST_ASSERT_EQUAL_INT(1, model.batch_size);
    TEST_ASSERT_EQUAL_INT(3, model.seq_len);

    /* Switch back to (B=2, T=5) */
    TEST_ASSERT_EQUAL_INT(0, gpt2_forward(&model, inp1, tgt1, 2, 5));
    TEST_ASSERT_GREATER_THAN(0.0f, model.mean_loss);

    /* Error returns (never exit) on invalid dimensions, out-of-range tokens, or backward without targets */
    int bad_tok[3] = {0, 999, 1};
    TEST_ASSERT_EQUAL_INT(-1, gpt2_forward(&model, bad_tok, NULL, 1, 3));
    TEST_ASSERT_EQUAL_INT(-1, gpt2_forward(&model, inp2, NULL, 0, 3));
    TEST_ASSERT_EQUAL_INT(-1, gpt2_forward(&model, inp2, NULL, 1, 999));
    TEST_ASSERT_EQUAL_INT(-1, gpt2_forward(NULL, inp2, NULL, 1, 3));
    TEST_ASSERT_EQUAL_INT(0,  gpt2_forward(&model, inp2, NULL, 1, 3));
    TEST_ASSERT_EQUAL_INT(-1, gpt2_backward(&model)); /* mean_loss < 0 after inference */

    gpt2_free(&model);
}

static void test_full_16_tensor_finite_difference_gradient_check(void) {
    GPT2Config cfg = tiny_cfg();
    uint64_t rng = 42ULL;
    GPT2 model;
    gpt2_init_random(&model, cfg, &rng);

    /* Perturb zero biases so every gradient path is non-trivial */
    size_t wte_real = (size_t)cfg.vocab_size * (size_t)cfg.channels;
    size_t wte_pad  = (size_t)cfg.padded_vocab_size * (size_t)cfg.channels;
    for (size_t i = 0; i < model.num_parameters; i++) {
        if (i >= wte_real && i < wte_pad) continue;
        if (model.params_memory[i] == 0.0f) {
            model.params_memory[i] = 0.05f * llm_rand_normal(&rng);
        }
    }

    int B = 2, T = 5;
    int inputs[10]  = {1, 5, 2, 12, 0,  3, 7, 7, 1, 9};
    int targets[10] = {5, 2, 12, 0, 4,  7, 7, 1, 9, 6};

    gpt2_forward(&model, inputs, targets, B, T);
    gpt2_zero_grad(&model);
    gpt2_backward(&model);

    /* Padded vocab gradient slots must remain strictly zero */
    for (size_t i = wte_real; i < wte_pad; i++) {
        TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, model.grads.wte[i]);
    }

    float *ana = (float *)MALLOC_CHECK(model.num_parameters * sizeof(float));
    memcpy(ana, model.grads_memory, model.num_parameters * sizeof(float));

    float *ptrs[NUM_PARAMETER_TENSORS] = {
        model.params.wte, model.params.wpe, model.params.ln1w, model.params.ln1b,
        model.params.qkvw, model.params.qkvb, model.params.attprojw, model.params.attprojb,
        model.params.ln2w, model.params.ln2b, model.params.fcw, model.params.fcb,
        model.params.fcprojw, model.params.fcprojb, model.params.lnfw, model.params.lnfb
    };

    const float eps = 1e-3f;
    for (int t = 0; t < NUM_PARAMETER_TENSORS; t++) {
        size_t limit = (t == 0) ? wte_real : model.param_sizes[t];
        size_t stride = (limit > 12) ? (limit / 12) : 1;
        size_t base_offset = (size_t)(ptrs[t] - model.params_memory);

        for (size_t idx = 0; idx < limit; idx += stride) {
            float orig = ptrs[t][idx];

            ptrs[t][idx] = orig + eps;
            gpt2_forward(&model, inputs, targets, B, T);
            float lp = model.mean_loss;

            ptrs[t][idx] = orig - eps;
            gpt2_forward(&model, inputs, targets, B, T);
            float lm = model.mean_loss;

            ptrs[t][idx] = orig;

            float num_g = (lp - lm) / (2.0f * eps);
            float ana_g = ana[base_offset + idx];
            float tol = fmaxf(2e-3f, 2e-2f * fmaxf(fabsf(num_g), fabsf(ana_g)));
            TEST_ASSERT_FLOAT_WITHIN(tol, num_g, ana_g);
        }
    }

    /* Verify gpt2_zero_grad zeroes every gradient cleanly */
    gpt2_zero_grad(&model);
    for (size_t i = 0; i < model.num_parameters; i++) {
        TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, model.grads_memory[i]);
    }

    free(ana);
    gpt2_free(&model);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_alloc_empty_and_free);
    RUN_TEST(test_init_random_invariants_and_reproducibility);
    RUN_TEST(test_ensure_optimizer_state_is_lazy_and_idempotent);
    RUN_TEST(test_forward_inference_training_and_dynamic_resize);
    RUN_TEST(test_full_16_tensor_finite_difference_gradient_check);
    return UNITY_END();
}
