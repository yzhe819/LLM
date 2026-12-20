#include "unity.h"
#include "optimizer.h"

#include <math.h>
#include <string.h>

/* Unit tests covering every function in src/train/optimizer.c */

static void test_optimizer_get_lr_warmup_cosine_and_edge_cases(void) {
    TrainConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.learning_rate     = 1e-3f;
    cfg.min_learning_rate = 1e-4f;
    cfg.warmup_steps      = 10;
    cfg.max_steps         = 110;

    /* Linear warmup */
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, 1e-4f,  optimizer_get_lr(&cfg, 1));
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, 5e-4f,  optimizer_get_lr(&cfg, 5));
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, 1e-3f,  optimizer_get_lr(&cfg, 10));

    /* Cosine midpoint (step 60 -> progress 0.5 -> exact midpoint 5.5e-4) */
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 5.5e-4f, optimizer_get_lr(&cfg, 60));

    /* End and beyond max_steps -> floor at min_learning_rate */
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, 1e-4f,  optimizer_get_lr(&cfg, 110));
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, 1e-4f,  optimizer_get_lr(&cfg, 500));

    /* Indefinite training (max_steps == 0) holds peak LR after warmup */
    cfg.max_steps = 0;
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, 1e-3f, optimizer_get_lr(&cfg, 50));

    /* Invalid min_lr > max_lr clamps cleanly to max_lr */
    cfg.max_steps = 100;
    cfg.min_learning_rate = 5e-3f;
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, 1e-3f, optimizer_get_lr(&cfg, 100));
}

static void test_optimizer_clip_grad_norm(void) {
    GPT2Config mcfg = {4, 4, 4, 1, 1, 2};
    GPT2 model;
    gpt2_alloc_empty(&model, mcfg);

    /* Before grads_memory is allocated, norm is 0 */
    TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, optimizer_clip_grad_norm(&model, 1.0f));

    model.grads_memory = tensor_alloc_params(&model.grads, model.param_sizes);
    /* Set a 3-4-5 vector in the first two elements -> exact L2 norm = 5.0 */
    model.grads_memory[0] = 3.0f;
    model.grads_memory[1] = 4.0f;

    /* Clip disabled (max_grad_norm == 0): reports 5.0 without modifying grads */
    float pre_norm = optimizer_clip_grad_norm(&model, 0.0f);
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, 5.0f, pre_norm);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 3.0f, model.grads_memory[0]);

    /* Below threshold (max_grad_norm == 10.0): no scaling */
    pre_norm = optimizer_clip_grad_norm(&model, 10.0f);
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, 5.0f, pre_norm);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 3.0f, model.grads_memory[0]);

    /* Above threshold (max_grad_norm == 1.0): rescales norm down to 1.0 */
    pre_norm = optimizer_clip_grad_norm(&model, 1.0f);
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, 5.0f, pre_norm);
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, 0.6f, model.grads_memory[0]);
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, 0.8f, model.grads_memory[1]);

    gpt2_free(&model);
}

static void test_optimizer_adamw_step_matches_analytical_formula(void) {
    GPT2Config mcfg = {4, 4, 4, 1, 1, 2};
    GPT2 model;
    gpt2_alloc_empty(&model, mcfg);
    model.grads_memory = tensor_alloc_params(&model.grads, model.param_sizes);

    float p0 = 2.0f;
    float g0 = 0.5f;
    model.params_memory[0] = p0;
    model.grads_memory[0]  = g0;

    float lr = 0.1f, b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, wd = 0.05f;

    /* Step 1 analytical check */
    optimizer_adamw_step(&model, lr, b1, b2, eps, wd, 1);

    float m1 = (1.0f - b1) * g0;
    float v1 = (1.0f - b2) * g0 * g0;
    float m1_hat = m1 / (1.0f - b1);
    float v1_hat = v1 / (1.0f - b2);
    float exp_p1 = p0 - lr * (m1_hat / (sqrtf(v1_hat) + eps) + wd * p0);

    TEST_ASSERT_FLOAT_WITHIN(1e-6f, m1,     model.m_memory[0]);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, v1,     model.v_memory[0]);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, exp_p1, model.params_memory[0]);

    /* Step 2 with a different gradient */
    float g1 = -0.25f;
    model.grads_memory[0] = g1;
    optimizer_adamw_step(&model, lr, b1, b2, eps, wd, 2);

    float m2 = b1 * m1 + (1.0f - b1) * g1;
    float v2 = b2 * v1 + (1.0f - b2) * g1 * g1;
    float m2_hat = m2 / (1.0f - b1 * b1);
    float v2_hat = v2 / (1.0f - b2 * b2);
    float exp_p2 = exp_p1 - lr * (m2_hat / (sqrtf(v2_hat) + eps) + wd * exp_p1);

    TEST_ASSERT_FLOAT_WITHIN(1e-6f, exp_p2, model.params_memory[0]);

    /* 1D LayerNorm weights (ln1w) must NOT receive weight decay! */
    model.params.ln1w[0] = 1.0f;
    model.grads.ln1w[0]  = 0.0f;
    optimizer_adamw_step(&model, lr, b1, b2, eps, 0.5f, 3);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 1.0f, model.params.ln1w[0]);

    /* step <= 0 guard must not produce NaN */
    optimizer_adamw_step(&model, lr, b1, b2, eps, wd, 0);
    TEST_ASSERT_FLOAT_IS_FINITE(model.params_memory[0]);

    gpt2_free(&model);
}

static void test_grad_accumulation_matches_large_batch(void) {
    GPT2Config mcfg = {8, 13, 16, 2, 2, 8};
    GPT2 m_large, m_accum;
    uint64_t s1 = 42ULL, s2 = 42ULL;
    gpt2_init_random(&m_large, mcfg, &s1);
    gpt2_init_random(&m_accum, mcfg, &s2);

    /* 4 sequences of length 6 */
    int inputs[24], targets[24];
    for (int i = 0; i < 24; i++) {
        inputs[i]  = (i * 3 + 1) % mcfg.vocab_size;
        targets[i] = (i * 5 + 2) % mcfg.vocab_size;
    }

    /* Reference: single full batch (B=4, T=6) */
    gpt2_zero_grad(&m_large);
    TEST_ASSERT_EQUAL_INT(0, gpt2_forward(&m_large, inputs, targets, 4, 6));
    TEST_ASSERT_EQUAL_INT(0, gpt2_backward(&m_large));

    /* Accumulated: two micro-batches (B=2, T=6 each) scaled by 1/2 */
    gpt2_zero_grad(&m_accum);
    TEST_ASSERT_EQUAL_INT(0, gpt2_forward(&m_accum, inputs, targets, 2, 6));
    TEST_ASSERT_EQUAL_INT(0, gpt2_backward(&m_accum));
    float loss0 = m_accum.mean_loss;

    TEST_ASSERT_EQUAL_INT(0, gpt2_forward(&m_accum, inputs + 12, targets + 12, 2, 6));
    TEST_ASSERT_EQUAL_INT(0, gpt2_backward(&m_accum));
    float avg_loss = 0.5f * (loss0 + m_accum.mean_loss);

    optimizer_scale_grads(&m_accum, 0.5f);
    optimizer_scale_grads(&m_accum, 1.0f); /* no-op path */
    optimizer_scale_grads(NULL, 0.5f);     /* NULL guard */

    TEST_ASSERT_FLOAT_WITHIN(1e-5f, m_large.mean_loss, avg_loss);
    for (size_t i = 0; i < m_large.num_parameters; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-5f, m_large.grads_memory[i], m_accum.grads_memory[i]);
    }

    /* Updated weights after AdamW must also match */
    optimizer_adamw_step(&m_large, 1e-3f, 0.9f, 0.999f, 1e-8f, 0.01f, 1);
    optimizer_adamw_step(&m_accum, 1e-3f, 0.9f, 0.999f, 1e-8f, 0.01f, 1);
    for (size_t i = 0; i < m_large.num_parameters; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-5f, m_large.params_memory[i], m_accum.params_memory[i]);
    }

    gpt2_free(&m_large);
    gpt2_free(&m_accum);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_optimizer_get_lr_warmup_cosine_and_edge_cases);
    RUN_TEST(test_optimizer_clip_grad_norm);
    RUN_TEST(test_optimizer_adamw_step_matches_analytical_formula);
    RUN_TEST(test_grad_accumulation_matches_large_batch);
    return UNITY_END();
}
