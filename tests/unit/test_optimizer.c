#include "unity.h"
#include "optimizer.h"
#include "test_helpers.h"

enum {
    SCHEDULE_WARMUP_STEPS = 10,
    SCHEDULE_MID_STEP     = 60,
    SCHEDULE_MAX_STEPS    = 110,
    SCHEDULE_PAST_STEP    = 500,
    SCHEDULE_CLAMP_MAX    = 100,
    SCHEDULE_NEGATIVE_IN  = -5,

    SMALL_OPT_MAX_SEQ     = 4,
    SMALL_OPT_VOCAB       = 4,
    SMALL_OPT_CHANNELS    = 2,

    FULL_BATCH_SIZE       = 4,
    MICRO_BATCH_SIZE      = 2,
    ACCUM_SEQ_LEN         = 6,
    FULL_BATCH_TOKENS     = FULL_BATCH_SIZE * ACCUM_SEQ_LEN,
    MICRO_BATCH_TOKENS    = MICRO_BATCH_SIZE * ACCUM_SEQ_LEN,
    INPUT_GEN_STRIDE      = 3,
    TARGET_GEN_STRIDE     = 5,
    TARGET_GEN_OFFSET     = 2
};

static const uint64_t ACCUM_RNG_SEED     = 42ULL;
static const float    PEAK_LR            = 1e-3f;
static const float    FLOOR_LR           = 1e-4f;
static const float    MIDPOINT_LR        = 5.5e-4f;
static const float    INVERTED_MIN_LR    = 5e-3f;
static const float    LR_EXACT_TOL       = 1e-7f;
static const float    LR_COSINE_TOL      = 1e-6f;

static const float    GRAD_LEG_THREE     = 3.0f;
static const float    GRAD_LEG_FOUR      = 4.0f;
static const float    EXPECTED_GRAD_NORM = 5.0f;
static const float    CLIPPED_LEG_THREE  = 0.6f;
static const float    CLIPPED_LEG_FOUR   = 0.8f;
static const float    CLIP_THRESHOLD_ONE = 1.0f;

static const float    INITIAL_WEIGHT_VAL = 2.0f;
static const float    INITIAL_GRAD_VAL   = 0.5f;
static const float    STEP_TEST_LR       = 0.1f;
static const float    STEP_TEST_BETA1    = 0.9f;
static const float    STEP_TEST_BETA2    = 0.999f;
static const float    HIGH_BETA2         = 0.9999f;
static const float    STEP_TEST_EPSILON  = 1e-8f;
static const float    STEP_TEST_DECAY    = 0.05f;
static const float    LARGE_TEST_DECAY   = 0.5f;
static const float    ACCUM_SCALE_HALF   = 0.5f;
static const float    OPT_TOL            = 1e-5f;

static void test_cosine_lr_schedule_warmup_decay_floor_and_edge_guards(void) {
    TrainConfig config = {
        .learning_rate     = PEAK_LR,
        .min_learning_rate = FLOOR_LR,
        .warmup_steps      = SCHEDULE_WARMUP_STEPS,
        .max_steps         = SCHEDULE_MAX_STEPS
    };

    TEST_ASSERT_FLOAT_WITHIN(LR_EXACT_TOL,  0.0f,
                             optimizer_schedule_lr(&config, SCHEDULE_NEGATIVE_IN));
    TEST_ASSERT_FLOAT_WITHIN(LR_EXACT_TOL,  FLOOR_LR,    optimizer_schedule_lr(&config, 1));
    TEST_ASSERT_FLOAT_WITHIN(LR_EXACT_TOL,  PEAK_LR,
                             optimizer_schedule_lr(&config, SCHEDULE_WARMUP_STEPS));
    TEST_ASSERT_FLOAT_WITHIN(LR_COSINE_TOL, MIDPOINT_LR,
                             optimizer_schedule_lr(&config, SCHEDULE_MID_STEP));
    TEST_ASSERT_FLOAT_WITHIN(LR_EXACT_TOL,  FLOOR_LR,
                             optimizer_schedule_lr(&config, SCHEDULE_PAST_STEP));

    config.max_steps = 0;
    TEST_ASSERT_FLOAT_WITHIN(LR_EXACT_TOL, PEAK_LR,
                             optimizer_schedule_lr(&config, SCHEDULE_MID_STEP));

    config.max_steps         = SCHEDULE_CLAMP_MAX;
    config.min_learning_rate = INVERTED_MIN_LR;
    TEST_ASSERT_FLOAT_WITHIN(LR_EXACT_TOL, PEAK_LR,
                             optimizer_schedule_lr(&config, SCHEDULE_CLAMP_MAX));
    TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, optimizer_schedule_lr(NULL, 1));
}

static void test_global_grad_norm_clipping_and_decoupled_adamw_step(void) {
    GPT2Config model_cfg = {
        .max_seq_len       = SMALL_OPT_MAX_SEQ,
        .vocab_size        = SMALL_OPT_VOCAB,
        .padded_vocab_size = SMALL_OPT_VOCAB,
        .num_layers        = 1,
        .num_heads         = 1,
        .channels          = SMALL_OPT_CHANNELS
    };
    GPT2 model = {0};
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_alloc_empty(&model, model_cfg));
    TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, optimizer_clip_grad_norm(&model, CLIP_THRESHOLD_ONE));

    model.grads_memory    = tensor_alloc_params(&model.grads, model.param_sizes);
    model.grads_memory[0] = GRAD_LEG_THREE;
    model.grads_memory[1] = GRAD_LEG_FOUR;

    TEST_ASSERT_FLOAT_WITHIN(OPT_TOL, EXPECTED_GRAD_NORM, optimizer_clip_grad_norm(&model, 0.0f));
    TEST_ASSERT_FLOAT_WITHIN(OPT_TOL, EXPECTED_GRAD_NORM,
                             optimizer_clip_grad_norm(&model, CLIP_THRESHOLD_ONE));
    TEST_ASSERT_FLOAT_WITHIN(OPT_TOL, CLIPPED_LEG_THREE, model.grads_memory[0]);
    TEST_ASSERT_FLOAT_WITHIN(OPT_TOL, CLIPPED_LEG_FOUR,  model.grads_memory[1]);

    model.params_memory[0] = INITIAL_WEIGHT_VAL;
    model.grads_memory[0]  = INITIAL_GRAD_VAL;
    optimizer_adamw_step(&model, STEP_TEST_LR, STEP_TEST_BETA1, STEP_TEST_BETA2,
                         STEP_TEST_EPSILON, STEP_TEST_DECAY, 1);

    float expected_first_moment  = (1.0f - STEP_TEST_BETA1) * INITIAL_GRAD_VAL;
    float expected_second_moment = (1.0f - STEP_TEST_BETA2) * INITIAL_GRAD_VAL * INITIAL_GRAD_VAL;
    float expected_weight        = INITIAL_WEIGHT_VAL
        - STEP_TEST_LR * (INITIAL_GRAD_VAL / (INITIAL_GRAD_VAL + STEP_TEST_EPSILON)
                          + STEP_TEST_DECAY * INITIAL_WEIGHT_VAL);

    TEST_ASSERT_FLOAT_WITHIN(LR_COSINE_TOL, expected_first_moment,  model.first_moments[0]);
    TEST_ASSERT_FLOAT_WITHIN(LR_COSINE_TOL, expected_second_moment, model.second_moments[0]);
    TEST_ASSERT_FLOAT_WITHIN(LR_COSINE_TOL, expected_weight,        model.params_memory[0]);

    /* 1D LayerNorm weights skip weight decay; high-beta2 & invalid hyperparam guards stay safe. */
    model.params.attn_norm_weight[0] = LLM_INIT_LAYERNORM_WEIGHT;
    model.grads.attn_norm_weight[0]  = 0.0f;
    optimizer_adamw_step(&model, STEP_TEST_LR, STEP_TEST_BETA1, HIGH_BETA2,
                         STEP_TEST_EPSILON, LARGE_TEST_DECAY, 2);
    TEST_ASSERT_FLOAT_WITHIN(LR_COSINE_TOL, LLM_INIT_LAYERNORM_WEIGHT,
                             model.params.attn_norm_weight[0]);

    optimizer_adamw_step(&model, STEP_TEST_LR, STEP_TEST_BETA1, STEP_TEST_BETA2,
                         STEP_TEST_EPSILON, STEP_TEST_DECAY, 0);
    optimizer_adamw_step(&model, STEP_TEST_LR, 1.0f, STEP_TEST_BETA2,
                         STEP_TEST_EPSILON, STEP_TEST_DECAY, 1);
    TEST_ASSERT_FLOAT_IS_FINITE(model.params_memory[0]);
    gpt2_free(&model);
}

static void test_micro_batch_gradient_accumulation_matches_full_batch_step(void) {
    GPT2Config model_cfg   = test_make_tiny_gpt2_config();
    GPT2       full_model  = {0};
    GPT2       accum_model = {0};
    uint64_t   full_seed   = ACCUM_RNG_SEED;
    uint64_t   accum_seed  = ACCUM_RNG_SEED;

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_init_random(&full_model, model_cfg, &full_seed));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_init_random(&accum_model, model_cfg, &accum_seed));

    int inputs[FULL_BATCH_TOKENS]  = {0};
    int targets[FULL_BATCH_TOKENS] = {0};
    for (int idx = 0; idx < FULL_BATCH_TOKENS; idx++) {
        inputs[idx]  = (idx * INPUT_GEN_STRIDE + 1) % model_cfg.vocab_size;
        targets[idx] = (idx * TARGET_GEN_STRIDE + TARGET_GEN_OFFSET) % model_cfg.vocab_size;
    }

    gpt2_zero_grad(&full_model);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          gpt2_forward(&full_model, inputs, targets,
                                       FULL_BATCH_SIZE, ACCUM_SEQ_LEN));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_backward(&full_model));

    gpt2_zero_grad(&accum_model);
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          gpt2_forward(&accum_model, inputs, targets,
                                       MICRO_BATCH_SIZE, ACCUM_SEQ_LEN));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_backward(&accum_model));
    float first_micro_loss = accum_model.mean_loss;

    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK,
                          gpt2_forward(&accum_model,
                                       inputs + MICRO_BATCH_TOKENS, targets + MICRO_BATCH_TOKENS,
                                       MICRO_BATCH_SIZE, ACCUM_SEQ_LEN));
    TEST_ASSERT_EQUAL_INT(LLM_STATUS_OK, gpt2_backward(&accum_model));
    optimizer_scale_grads(&accum_model, ACCUM_SCALE_HALF);
    optimizer_scale_grads(&accum_model, 1.0f);
    optimizer_scale_grads(NULL, ACCUM_SCALE_HALF);

    float avg_micro_loss = ACCUM_SCALE_HALF * (first_micro_loss + accum_model.mean_loss);
    TEST_ASSERT_FLOAT_WITHIN(OPT_TOL, full_model.mean_loss, avg_micro_loss);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(full_model.grads_memory, accum_model.grads_memory,
                                  full_model.num_parameters, OPT_TOL);

    optimizer_adamw_step(&full_model, PEAK_LR, LLM_DEFAULT_BETA1, LLM_DEFAULT_BETA2,
                         LLM_DEFAULT_ADAM_EPSILON, LLM_DEFAULT_WEIGHT_DECAY, 1);
    optimizer_adamw_step(&accum_model, PEAK_LR, LLM_DEFAULT_BETA1, LLM_DEFAULT_BETA2,
                         LLM_DEFAULT_ADAM_EPSILON, LLM_DEFAULT_WEIGHT_DECAY, 1);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(full_model.params_memory, accum_model.params_memory,
                                  full_model.num_parameters, OPT_TOL);

    gpt2_free(&full_model);
    gpt2_free(&accum_model);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_cosine_lr_schedule_warmup_decay_floor_and_edge_guards);
    RUN_TEST(test_global_grad_norm_clipping_and_decoupled_adamw_step);
    RUN_TEST(test_micro_batch_gradient_accumulation_matches_full_batch_step);
    return UNITY_END();
}
