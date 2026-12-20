#include "unity.h"
#include "tensor.h"

#include <limits.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

enum {
    ARENA_MAX_SEQ_LEN      = 16,
    ARENA_VOCAB_SIZE       = 20,
    ARENA_PADDED_VOCAB     = 32,
    ARENA_NUM_LAYERS       = 2,
    ARENA_NUM_HEADS        = 2,
    ARENA_CHANNELS         = 8,
    ARENA_BATCH_SIZE       = 2,
    ARENA_SEQ_LEN          = 4,
    CUSTOM_SLICE_FIRST_LEN = 5,
    CUSTOM_SLICE_NEXT_LEN  = 11,
    BLOCK_UNIT_SLICES      = 7
};

static GPT2Config make_arena_test_config(void) {
    GPT2Config config = {
        .max_seq_len       = ARENA_MAX_SEQ_LEN,
        .vocab_size        = ARENA_VOCAB_SIZE,
        .padded_vocab_size = ARENA_PADDED_VOCAB,
        .num_layers        = ARENA_NUM_LAYERS,
        .num_heads         = ARENA_NUM_HEADS,
        .channels          = ARENA_CHANNELS
    };
    return config;
}

static void test_parameter_arena_sizes_and_contiguous_zeroed_slices(void) {
    GPT2Config config = make_arena_test_config();
    size_t param_sizes[LLM_NUM_PARAMETER_TENSORS] = {0};

    size_t param_total = tensor_fill_param_sizes(param_sizes, config);
    size_t expected_wte = (size_t)ARENA_PADDED_VOCAB * (size_t)ARENA_CHANNELS;
    size_t expected_wpe = (size_t)ARENA_MAX_SEQ_LEN * (size_t)ARENA_CHANNELS;
    size_t expected_qkv = (size_t)ARENA_NUM_LAYERS * LLM_QKV_FACTOR
                        * (size_t)ARENA_CHANNELS * (size_t)ARENA_CHANNELS;
    size_t expected_mlp = (size_t)ARENA_NUM_LAYERS * LLM_MLP_EXPANSION
                        * (size_t)ARENA_CHANNELS * (size_t)ARENA_CHANNELS;

    TEST_ASSERT_EQUAL_SIZE_T(expected_wte, param_sizes[LLM_PARAM_TOKEN_EMBEDDING]);
    TEST_ASSERT_EQUAL_SIZE_T(expected_wpe, param_sizes[LLM_PARAM_POSITION_EMBEDDING]);
    TEST_ASSERT_EQUAL_SIZE_T(expected_qkv, param_sizes[LLM_PARAM_QKV_WEIGHT]);
    TEST_ASSERT_EQUAL_SIZE_T(expected_mlp, param_sizes[LLM_PARAM_MLP_UP_WEIGHT]);
    TEST_ASSERT_EQUAL_SIZE_T((size_t)ARENA_CHANNELS, param_sizes[LLM_PARAM_FINAL_NORM_BIAS]);

    ParameterTensors params = {0};
    float *params_memory = tensor_alloc_params(&params, param_sizes);
    TEST_ASSERT_EQUAL_PTR(params_memory, params.token_embedding);
    TEST_ASSERT_EQUAL_PTR(params_memory + param_total - param_sizes[LLM_PARAM_FINAL_NORM_BIAS],
                          params.final_norm_bias);
    for (size_t idx = 0; idx < param_total; idx++) {
        TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, params_memory[idx]);
    }
    free(params_memory);
}

static void test_activation_and_gradient_arenas_and_block_grad_scratch(void) {
    GPT2Config config = make_arena_test_config();
    size_t num_tokens = (size_t)ARENA_BATCH_SIZE * (size_t)ARENA_SEQ_LEN;

    size_t act_sizes[LLM_NUM_ACTIVATION_TENSORS] = {0};
    size_t act_total = tensor_fill_act_sizes(act_sizes, config, ARENA_BATCH_SIZE, ARENA_SEQ_LEN);
    ActivationTensors acts = {0};
    float *acts_memory = tensor_alloc_acts(&acts, act_sizes);
    TEST_ASSERT_EQUAL_PTR(acts_memory, acts.encoded);
    TEST_ASSERT_EQUAL_PTR(acts_memory + act_total - num_tokens, acts.losses);
    free(acts_memory);

    size_t grad_total = 0;
    GradActivationTensors act_grads = {0};
    float *grads_memory = tensor_alloc_grad_acts(&act_grads, config,
                                                 ARENA_BATCH_SIZE, ARENA_SEQ_LEN, &grad_total);
    TEST_ASSERT_EQUAL_PTR(grads_memory, act_grads.grad_residual_input);
    TEST_ASSERT_EQUAL_PTR(grads_memory + grad_total - num_tokens, act_grads.grad_losses);

    size_t scratch_floats = tensor_block_grad_scratch_floats(config,
                                                             ARENA_BATCH_SIZE, ARENA_SEQ_LEN);
    size_t expected_multiplier = BLOCK_UNIT_SLICES + LLM_QKV_FACTOR + 2U * LLM_MLP_EXPANSION;
    size_t expected_scratch = expected_multiplier * num_tokens * (size_t)ARENA_CHANNELS;
    size_t pointer_span = (size_t)(act_grads.grad_post_mlp_residual
                                   - act_grads.grad_residual_input);
    TEST_ASSERT_EQUAL_SIZE_T(expected_scratch, scratch_floats);
    TEST_ASSERT_EQUAL_SIZE_T(pointer_span, scratch_floats);
    free(grads_memory);

    float *grads_no_total = tensor_alloc_grad_acts(&act_grads, config,
                                                   ARENA_BATCH_SIZE, ARENA_SEQ_LEN, NULL);
    TEST_ASSERT_NOT_NULL(grads_no_total);
    free(grads_no_total);
}

static void test_custom_arena_allocation_and_param_size_overflow_guard(void) {
    float *first_slice = NULL;
    float *next_slice  = NULL;
    const TensorSlot slots[]      = {&first_slice, &next_slice};
    const size_t     slice_lens[] = {CUSTOM_SLICE_FIRST_LEN, CUSTOM_SLICE_NEXT_LEN};
    size_t           arena_total  = 0;

    float *arena = tensor_alloc_arena(slots, slice_lens,
                                      (int)(sizeof(slots) / sizeof(slots[0])), &arena_total);
    TEST_ASSERT_EQUAL_SIZE_T(CUSTOM_SLICE_FIRST_LEN + CUSTOM_SLICE_NEXT_LEN, arena_total);
    TEST_ASSERT_EQUAL_PTR(arena, first_slice);
    TEST_ASSERT_EQUAL_PTR(arena + CUSTOM_SLICE_FIRST_LEN, next_slice);
    free(arena);

    /*
     * Verify checked multiplication in tensor_fill_param_sizes rejects 64-bit size_t overflow.
     * Skip fork() under macOS `leaks --atExit` (MallocStackLogging deadlocks across fork).
     */
    if (getenv("MallocStackLogging") != NULL ||
        getenv("MallocStackLoggingNoCompact") != NULL) {
        return;
    }

    fflush(stdout);
    pid_t child_pid = fork();
    TEST_ASSERT_TRUE(child_pid >= 0);
    if (child_pid == 0) {
        FILE *null_err = freopen("/dev/null", "w", stderr);
        (void)null_err;
        GPT2Config overflow_cfg = {
            .max_seq_len       = INT_MAX,
            .vocab_size        = INT_MAX,
            .padded_vocab_size = INT_MAX,
            .num_layers        = INT_MAX,
            .num_heads         = 1,
            .channels          = INT_MAX
        };
        size_t overflow_sizes[LLM_NUM_PARAMETER_TENSORS] = {0};
        size_t total = tensor_fill_param_sizes(overflow_sizes, overflow_cfg);
        _exit(total == 0 ? EXIT_FAILURE : EXIT_SUCCESS);
    }

    int child_status = 0;
    TEST_ASSERT_EQUAL_INT(child_pid, waitpid(child_pid, &child_status, 0));
    TEST_ASSERT_TRUE(WIFEXITED(child_status));
    TEST_ASSERT_TRUE(WEXITSTATUS(child_status) != EXIT_SUCCESS);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_parameter_arena_sizes_and_contiguous_zeroed_slices);
    RUN_TEST(test_activation_and_gradient_arenas_and_block_grad_scratch);
    RUN_TEST(test_custom_arena_allocation_and_param_size_overflow_guard);
    return UNITY_END();
}
