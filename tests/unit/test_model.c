#include "unity.h"
#include "model.h"
#include "test_helpers.h"

#include <stdlib.h>

enum {
    MODEL_TEST_BATCH     = 2,
    MODEL_TEST_SEQ_LEN   = 5,
    MODEL_TEST_TOKENS    = MODEL_TEST_BATCH * MODEL_TEST_SEQ_LEN,
    INFER_ONLY_SEQ_LEN   = 3,
    OUT_OF_RANGE_TOK_ID  = 999,
    REALLOC_NUM_LAYERS   = 1,
    MAX_SAMPLES_PER_SLOT = 12
};

static const uint64_t INIT_SYNC_SEED    = 2026ULL;
static const uint64_t GRAD_CHECK_SEED   = 42ULL;
static const float    MOMENT_SENTINEL   = 3.14f;
static const float    BIAS_PERTURB_STD  = 0.05f;

typedef struct {
    GPT2      *model;
    const int *inputs;
    const int *targets;
} ModelLossContext;

static float eval_model_mean_loss(void *raw_context) {
    ModelLossContext *ctx = (ModelLossContext *)raw_context;
    LlmStatus status = gpt2_forward(ctx->model, ctx->inputs, ctx->targets,
                                    MODEL_TEST_BATCH, MODEL_TEST_SEQ_LEN);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, status);
    return ctx->model->mean_loss;
}

static void test_gpt2_alloc_empty_rejects_invalid_config_and_reallocates_cleanly(void) {
    GPT2Config valid_cfg   = test_make_tiny_gpt2_config();
    GPT2Config invalid_cfg = {0};
    GPT2       model       = {0};
    uint64_t   rng         = INIT_SYNC_SEED;

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, gpt2_alloc_empty(NULL, valid_cfg));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, gpt2_alloc_empty(&model, invalid_cfg));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, gpt2_init_random(&model, invalid_cfg, &rng));

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_init_random(&model, valid_cfg, &rng));
    gpt2_ensure_optimizer_state(&model);
    const int inputs[MODEL_TEST_TOKENS]  = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    const int targets[MODEL_TEST_TOKENS] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          gpt2_forward(&model, inputs, targets,
                                       MODEL_TEST_BATCH, MODEL_TEST_SEQ_LEN));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_backward(&model));

    /* Re-allocating an active GPT2 must release old arenas cleanly without leaking. */
    GPT2Config smaller_cfg = valid_cfg;
    smaller_cfg.num_layers = REALLOC_NUM_LAYERS;
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_alloc_empty(&model, smaller_cfg));
    TEST_ASSERT_NOT_NULL(model.params_memory);
    TEST_ASSERT_NULL(model.grads_memory);
    TEST_ASSERT_NULL(model.first_moments);
    TEST_ASSERT_NULL(model.acts_memory);
    TEST_ASSERT_FLOAT_WITHIN(0.0f, LLM_LOSS_NONE, model.mean_loss);

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_init_random(&model, valid_cfg, &rng));
    gpt2_free(&model);
}

static void test_gpt2_random_init_invariants_and_optimizer_state_idempotence(void) {
    GPT2Config config  = test_make_tiny_gpt2_config();
    GPT2       model_a = {0};
    GPT2       model_b = {0};
    uint64_t   seed_a  = INIT_SYNC_SEED;
    uint64_t   seed_b  = INIT_SYNC_SEED;

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_alloc_empty(&model_a, config));
    gpt2_zero_grad(&model_a);
    gpt2_zero_grad(NULL);

    gpt2_ensure_optimizer_state(&model_a);
    gpt2_ensure_optimizer_state(NULL);
    float *initial_moments = model_a.first_moments;
    TEST_ASSERT_NOT_NULL(initial_moments);
    initial_moments[0] = MOMENT_SENTINEL;
    gpt2_ensure_optimizer_state(&model_a);
    TEST_ASSERT_EQUAL_PTR(initial_moments, model_a.first_moments);

    gpt2_free(&model_a);
    gpt2_free(NULL);
    gpt2_free(&model_a);

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_init_random(&model_a, config, &seed_a));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_init_random(&model_b, config, &seed_b));
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(model_a.params_memory, model_b.params_memory,
                                  model_a.num_parameters, 0.0f);

    int layer_norm_elems = config.num_layers * config.channels;
    for (int idx = 0; idx < layer_norm_elems; idx++) {
        TEST_ASSERT_FLOAT_WITHIN(0.0f, LLM_INIT_LAYERNORM_WEIGHT,
                                 model_a.params.attn_norm_weight[idx]);
        TEST_ASSERT_FLOAT_WITHIN(0.0f, LLM_INIT_LAYERNORM_WEIGHT,
                                 model_a.params.mlp_norm_weight[idx]);
    }

    size_t active_wte = (size_t)config.vocab_size * (size_t)config.channels;
    size_t padded_wte = (size_t)config.padded_vocab_size * (size_t)config.channels;
    for (size_t idx = active_wte; idx < padded_wte; idx++) {
        TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, model_a.params.token_embedding[idx]);
    }

    gpt2_print_summary(&model_a);
    gpt2_print_summary(NULL);
    gpt2_free(&model_a);
    gpt2_free(&model_b);
}

static void test_gpt2_forward_and_backward_shape_and_token_range_guards(void) {
    GPT2Config config = test_make_tiny_gpt2_config();
    GPT2       model  = {0};
    uint64_t   rng    = INIT_SYNC_SEED;
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_init_random(&model, config, &rng));

    const int train_inputs[MODEL_TEST_TOKENS]  = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    const int train_targets[MODEL_TEST_TOKENS] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    const int infer_inputs[INFER_ONLY_SEQ_LEN] = {1, 2, 3};
    const int invalid_tokens[INFER_ONLY_SEQ_LEN] = {0, OUT_OF_RANGE_TOK_ID, 1};

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          gpt2_forward(&model, train_inputs, train_targets,
                                       MODEL_TEST_BATCH, MODEL_TEST_SEQ_LEN));
    TEST_ASSERT_GREATER_THAN(0.0f, model.mean_loss);

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          gpt2_forward(&model, infer_inputs, NULL,
                                       LLM_INFER_BATCH_ONE, INFER_ONLY_SEQ_LEN));
    TEST_ASSERT_FLOAT_WITHIN(0.0f, LLM_LOSS_NONE, model.mean_loss);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, gpt2_backward(&model));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR, gpt2_backward(NULL));

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR,
                          gpt2_forward(&model, invalid_tokens, NULL,
                                       LLM_INFER_BATCH_ONE, INFER_ONLY_SEQ_LEN));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR,
                          gpt2_forward(&model, infer_inputs, NULL, 0, INFER_ONLY_SEQ_LEN));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR,
                          gpt2_forward(&model, infer_inputs, NULL,
                                       LLM_MAX_ALLOWED_BATCH + 1, INFER_ONLY_SEQ_LEN));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR,
                          gpt2_forward(&model, infer_inputs, NULL,
                                       LLM_INFER_BATCH_ONE, config.max_seq_len + 1));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_ERROR,
                          gpt2_forward(NULL, infer_inputs, NULL,
                                       LLM_INFER_BATCH_ONE, INFER_ONLY_SEQ_LEN));

    gpt2_free(&model);
}

static void test_gpt2_backward_matches_finite_differences_across_all_16_tensors(void) {
    GPT2Config config = test_make_tiny_gpt2_config();
    uint64_t   rng    = GRAD_CHECK_SEED;
    GPT2       model  = {0};
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_init_random(&model, config, &rng));

    size_t active_wte = (size_t)config.vocab_size * (size_t)config.channels;
    size_t padded_wte = (size_t)config.padded_vocab_size * (size_t)config.channels;
    for (size_t idx = 0; idx < model.num_parameters; idx++) {
        if ((idx < active_wte || idx >= padded_wte) && model.params_memory[idx] == 0.0f) {
            model.params_memory[idx] = BIAS_PERTURB_STD * llm_rand_normal(&rng);
        }
    }

    const int inputs[MODEL_TEST_TOKENS]  = {1, 5, 2, 12, 0, 3, 7, 7, 1, 9};
    const int targets[MODEL_TEST_TOKENS] = {5, 2, 12, 0, 4, 7, 7, 1, 9, 6};

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          gpt2_forward(&model, inputs, targets,
                                       MODEL_TEST_BATCH, MODEL_TEST_SEQ_LEN));
    gpt2_zero_grad(&model);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_backward(&model));

    for (size_t idx = active_wte; idx < padded_wte; idx++) {
        TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, model.grads.token_embedding[idx]);
    }

    float *analytic_grads = (float *)MALLOC_CHECK(model.num_parameters * sizeof(float));
    memcpy(analytic_grads, model.grads_memory, model.num_parameters * sizeof(float));

    float *param_slots[LLM_NUM_PARAMETER_TENSORS] = {
        model.params.token_embedding,    model.params.position_embedding,
        model.params.attn_norm_weight,   model.params.attn_norm_bias,
        model.params.qkv_weight,         model.params.qkv_bias,
        model.params.attn_proj_weight,   model.params.attn_proj_bias,
        model.params.mlp_norm_weight,    model.params.mlp_norm_bias,
        model.params.mlp_up_weight,      model.params.mlp_up_bias,
        model.params.mlp_down_weight,    model.params.mlp_down_bias,
        model.params.final_norm_weight,  model.params.final_norm_bias
    };

    ModelLossContext loss_ctx = {.model = &model, .inputs = inputs, .targets = targets};
    for (int slot = 0; slot < LLM_NUM_PARAMETER_TENSORS; slot++) {
        size_t limit  = (slot == LLM_PARAM_TOKEN_EMBEDDING) ? active_wte : model.param_sizes[slot];
        size_t stride = (limit > MAX_SAMPLES_PER_SLOT) ? (limit / MAX_SAMPLES_PER_SLOT) : 1;
        size_t offset = (size_t)(param_slots[slot] - model.params_memory);
        test_verify_finite_diff_grad(eval_model_mean_loss, &loss_ctx,
                                     param_slots[slot], analytic_grads + offset,
                                     limit, stride,
                                     TEST_GRAD_EPSILON, TEST_GRAD_ABS_TOL, TEST_GRAD_REL_TOL);
    }

    gpt2_zero_grad(&model);
    for (size_t idx = 0; idx < model.num_parameters; idx++) {
        TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, model.grads_memory[idx]);
    }

    free(analytic_grads);
    gpt2_free(&model);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_gpt2_alloc_empty_rejects_invalid_config_and_reallocates_cleanly);
    RUN_TEST(test_gpt2_random_init_invariants_and_optimizer_state_idempotence);
    RUN_TEST(test_gpt2_forward_and_backward_shape_and_token_range_guards);
    RUN_TEST(test_gpt2_backward_matches_finite_differences_across_all_16_tensors);
    return UNITY_END();
}
