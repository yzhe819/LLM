#include "unity.h"
#include "optimizer.h"

static void test_optimizer_lr_clip_and_adamw(void) {
    TrainConfig cfg = {.learning_rate = 1e-3f, .min_learning_rate = 1e-4f, .warmup_steps = 10, .max_steps = 110};
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, 1e-4f,  optimizer_get_lr(&cfg, 1));
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, 1e-3f,  optimizer_get_lr(&cfg, 10));
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 5.5e-4f, optimizer_get_lr(&cfg, 60));
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, 1e-4f,  optimizer_get_lr(&cfg, 500));
    cfg.max_steps = 0;
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, 1e-3f,  optimizer_get_lr(&cfg, 50));
    cfg.max_steps = 100; cfg.min_learning_rate = 5e-3f;
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, 1e-3f,  optimizer_get_lr(&cfg, 100));
    TEST_ASSERT_FLOAT_WITHIN(0.0f,  0.0f,   optimizer_get_lr(NULL, 1));

    GPT2Config mcfg = {4, 4, 4, 1, 1, 2};
    GPT2 m; gpt2_alloc_empty(&m, mcfg);
    TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, optimizer_clip_grad_norm(&m, 1.0f));
    m.grads_memory = tensor_alloc_params(&m.grads, m.param_sizes);
    m.grads_memory[0] = 3.0f; m.grads_memory[1] = 4.0f;
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, 5.0f, optimizer_clip_grad_norm(&m, 0.0f));
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, 5.0f, optimizer_clip_grad_norm(&m, 1.0f));
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, 0.6f, m.grads_memory[0]);
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, 0.8f, m.grads_memory[1]);

    m.params_memory[0] = 2.0f; m.grads_memory[0] = 0.5f;
    float lr = 0.1f, b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, wd = 0.05f;
    optimizer_adamw_step(&m, lr, b1, b2, eps, wd, 1);
    float m1 = (1.0f - b1) * 0.5f, v1 = (1.0f - b2) * 0.25f;
    float exp_p1 = 2.0f - lr * (0.5f / (sqrtf(0.25f) + eps) + wd * 2.0f);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, m1, m.m_memory[0]);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, v1, m.v_memory[0]);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, exp_p1, m.params_memory[0]);

    /* 1D LayerNorm weights skip decay; invalid beta1/step guards never produce NaN */
    m.params.ln1w[0] = 1.0f; m.grads.ln1w[0] = 0.0f;
    optimizer_adamw_step(&m, lr, b1, b2, eps, 0.5f, 2);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 1.0f, m.params.ln1w[0]);
    optimizer_adamw_step(&m, lr, b1, b2, eps, wd, 0);
    optimizer_adamw_step(&m, lr, 1.0f, b2, eps, wd, 1); /* invalid beta1=1.0 safely ignored */
    TEST_ASSERT_FLOAT_IS_FINITE(m.params_memory[0]);
    gpt2_free(&m);
}

static void test_grad_accumulation_matches_large_batch(void) {
    GPT2Config mcfg = {8, 13, 16, 2, 2, 8};
    GPT2 ml, ma; uint64_t s1 = 42ULL, s2 = 42ULL;
    gpt2_init_random(&ml, mcfg, &s1); gpt2_init_random(&ma, mcfg, &s2);
    int inp[24], tgt[24];
    for (int i = 0; i < 24; i++) { inp[i] = (i * 3 + 1) % 13; tgt[i] = (i * 5 + 2) % 13; }

    gpt2_zero_grad(&ml); gpt2_forward(&ml, inp, tgt, 4, 6); gpt2_backward(&ml);
    gpt2_zero_grad(&ma);
    gpt2_forward(&ma, inp, tgt, 2, 6); gpt2_backward(&ma); float l0 = ma.mean_loss;
    gpt2_forward(&ma, inp + 12, tgt + 12, 2, 6); gpt2_backward(&ma);
    optimizer_scale_grads(&ma, 0.5f); optimizer_scale_grads(&ma, 1.0f); optimizer_scale_grads(NULL, 0.5f);

    TEST_ASSERT_FLOAT_WITHIN(1e-5f, ml.mean_loss, 0.5f * (l0 + ma.mean_loss));
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(ml.grads_memory, ma.grads_memory, ml.num_parameters, 1e-5f);
    optimizer_adamw_step(&ml, 1e-3f, 0.9f, 0.999f, 1e-8f, 0.01f, 1);
    optimizer_adamw_step(&ma, 1e-3f, 0.9f, 0.999f, 1e-8f, 0.01f, 1);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(ml.params_memory, ma.params_memory, ml.num_parameters, 1e-5f);
    gpt2_free(&ml); gpt2_free(&ma);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_optimizer_lr_clip_and_adamw);
    RUN_TEST(test_grad_accumulation_matches_large_batch);
    return UNITY_END();
}
