#include "unity.h"
#include "test_helpers.h"
#include "tensor.h"

#include <stdlib.h>

static void test_tensor_param_act_and_grad_arenas(void) {
    GPT2Config cfg = {16, 20, 32, 2, 2, 8};
    size_t param_sizes[NUM_PARAMETER_TENSORS];
    size_t act_sizes[NUM_ACTIVATION_TENSORS];
    size_t grad_total = 0;

    size_t param_total = tensor_fill_param_sizes(param_sizes, cfg);
    TEST_ASSERT_EQUAL_SIZE_T(32 * 8,     param_sizes[PARAM_IDX_WTE]);
    TEST_ASSERT_EQUAL_SIZE_T(16 * 8,     param_sizes[PARAM_IDX_WPE]);
    TEST_ASSERT_EQUAL_SIZE_T(2 * 24 * 8, param_sizes[PARAM_IDX_QKVW]);
    TEST_ASSERT_EQUAL_SIZE_T(2 * 32 * 8, param_sizes[PARAM_IDX_FCW]);
    TEST_ASSERT_EQUAL_SIZE_T(8,          param_sizes[PARAM_IDX_LNFB]);

    ParameterTensors params;
    float *params_mem = tensor_alloc_params(&params, param_sizes);
    TEST_ASSERT_EQUAL_PTR(params_mem, params.wte);
    TEST_ASSERT_EQUAL_PTR(params_mem + param_total - param_sizes[PARAM_IDX_LNFB], params.lnfb);
    for (size_t i = 0; i < param_total; i++) {
        TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, params_mem[i]);
    }
    free(params_mem);

    size_t act_total = tensor_fill_act_sizes(act_sizes, cfg, 2, 4);
    ActivationTensors acts;
    float *acts_mem = tensor_alloc_acts(&acts, act_sizes);
    TEST_ASSERT_EQUAL_PTR(acts_mem, acts.encoded);
    TEST_ASSERT_EQUAL_PTR(acts_mem + act_total - 8, acts.losses);
    free(acts_mem);

    GradActivationTensors grads;
    float *grads_mem = tensor_alloc_grad_acts(&grads, cfg, 2, 4, &grad_total);
    TEST_ASSERT_EQUAL_PTR(grads_mem, grads.dresidual_in);
    TEST_ASSERT_EQUAL_PTR(grads_mem + grad_total - 8, grads.dlosses);
    free(grads_mem);

    float *grads_mem2 = tensor_alloc_grad_acts(&grads, cfg, 2, 4, NULL);
    TEST_ASSERT_NOT_NULL(grads_mem2);
    free(grads_mem2);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_tensor_param_act_and_grad_arenas);
    return UNITY_END();
}
