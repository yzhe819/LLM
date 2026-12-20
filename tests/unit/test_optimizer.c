#include "unity.h"
#include "optimizer.h"

static void test_optimizer_lr_clip_and_adamw(void) {
    TrainConfig cfg = {
        .learning_rate     = 1e-3f,
        .min_learning_rate = 1e-4f,
        .warmup_steps      = 10,
        .max_steps         = 110
    };

    TEST_ASSERT_FLOAT_WITHIN(1e-7f, 1e-4f,   optimizer_get_lr(&cfg, 1));
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, 1e-3f,   optimizer_get_lr(&cfg, 10));
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 5.5e-4f, optimizer_get_lr(&cfg, 60));
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, 1e-4f,   optimizer_get_lr(&cfg, 500));

    cfg.max_steps = 0;
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, 1e-3f, optimizer_get_lr(&cfg, 50));

    cfg.max_steps         = 100;
    cfg.min_learning_rate = 5e-3f;
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, 1e-3f, optimizer_get_lr(&cfg, 100));
    TEST_ASSERT_FLOAT_WITHIN(0.0f,  0.0f,  optimizer_get_lr(NULL, 1));

    GPT2Config model_cfg = {4, 4, 4, 1, 1, 2};
    GPT2       model;
    gpt2_alloc_empty(&model, model_cfg);
    TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, optimizer_clip_grad_norm(&model, 1.0f));

    model.grads_memory    = tensor_alloc_params(&model.grads, model.param_sizes);
    model.grads_memory[0] = 3.0f;
    model.grads_memory[1] = 4.0f;

    TEST_ASSERT_FLOAT_WITHIN(1e-5f, 5.0f, optimizer_clip_grad_norm(&model, 0.0f));
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, 5.0f, optimizer_clip_grad_norm(&model, 1.0f));
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, 0.6f, model.grads_memory[0]);
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, 0.8f, model.grads_memory[1]);

    model.params_memory[0] = 2.0f;
    model.grads_memory[0]  = 0.5f;
    float lr  = 0.1f;
    float b1  = 0.9f;
    float b2  = 0.999f;
    float eps = 1e-8f;
    float wd  = 0.05f;

    optimizer_adamw_step(&model, lr, b1, b2, eps, wd, 1);
    float expected_m1 = (1.0f - b1) * 0.5f;
    float expected_v1 = (1.0f - b2) * 0.25f;
    float expected_p1 = 2.0f - lr * (0.5f / (sqrtf(0.25f) + eps) + wd * 2.0f);

    TEST_ASSERT_FLOAT_WITHIN(1e-6f, expected_m1, model.m_memory[0]);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, expected_v1, model.v_memory[0]);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, expected_p1, model.params_memory[0]);

    /* 1D LayerNorm weights skip decay; invalid beta1/step guards never produce NaN. */
    model.params.ln1w[0] = 1.0f;
    model.grads.ln1w[0]  = 0.0f;
    optimizer_adamw_step(&model, lr, b1, b2, eps, 0.5f, 2);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 1.0f, model.params.ln1w[0]);

    optimizer_adamw_step(&model, lr, b1, b2, eps, wd, 0);
    optimizer_adamw_step(&model, lr, 1.0f, b2, eps, wd, 1); /* invalid beta1=1.0 safely ignored */
    TEST_ASSERT_FLOAT_IS_FINITE(model.params_memory[0]);

    gpt2_free(&model);
}

static void test_grad_accumulation_matches_large_batch(void) {
    GPT2Config model_cfg = {8, 13, 16, 2, 2, 8};
    GPT2       model_large;
    GPT2       model_accum;
    uint64_t   seed1 = 42ULL;
    uint64_t   seed2 = 42ULL;

    gpt2_init_random(&model_large, model_cfg, &seed1);
    gpt2_init_random(&model_accum, model_cfg, &seed2);

    int inputs[24];
    int targets[24];
    for (int i = 0; i < 24; i++) {
        inputs[i]  = (i * 3 + 1) % 13;
        targets[i] = (i * 5 + 2) % 13;
    }

    gpt2_zero_grad(&model_large);
    gpt2_forward(&model_large, inputs, targets, 4, 6);
    gpt2_backward(&model_large);

    gpt2_zero_grad(&model_accum);
    gpt2_forward(&model_accum, inputs, targets, 2, 6);
    gpt2_backward(&model_accum);
    float loss0 = model_accum.mean_loss;

    gpt2_forward(&model_accum, inputs + 12, targets + 12, 2, 6);
    gpt2_backward(&model_accum);
    optimizer_scale_grads(&model_accum, 0.5f);
    optimizer_scale_grads(&model_accum, 1.0f);
    optimizer_scale_grads(NULL, 0.5f);

    TEST_ASSERT_FLOAT_WITHIN(1e-5f, model_large.mean_loss, 0.5f * (loss0 + model_accum.mean_loss));
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(model_large.grads_memory, model_accum.grads_memory,
                                  model_large.num_parameters, 1e-5f);

    optimizer_adamw_step(&model_large, 1e-3f, 0.9f, 0.999f, 1e-8f, 0.01f, 1);
    optimizer_adamw_step(&model_accum, 1e-3f, 0.9f, 0.999f, 1e-8f, 0.01f, 1);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(model_large.params_memory, model_accum.params_memory,
                                  model_large.num_parameters, 1e-5f);

    gpt2_free(&model_large);
    gpt2_free(&model_accum);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_optimizer_lr_clip_and_adamw);
    RUN_TEST(test_grad_accumulation_matches_large_batch);
    return UNITY_END();
}
