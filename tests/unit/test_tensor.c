#include "unity.h"
#include "test_helpers.h"
#include "tensor.h"
#include <stdlib.h>

static void test_tensor_param_act_and_grad_arenas(void) {
    GPT2Config c = {16, 20, 32, 2, 2, 8};
    size_t ps[NUM_PARAMETER_TENSORS], as[NUM_ACTIVATION_TENSORS], gtotal = 0;
    size_t ptotal = tensor_fill_param_sizes(ps, c);
    TEST_ASSERT_EQUAL_SIZE_T(32 * 8, ps[PARAM_IDX_WTE]);
    TEST_ASSERT_EQUAL_SIZE_T(16 * 8, ps[PARAM_IDX_WPE]);
    TEST_ASSERT_EQUAL_SIZE_T(2 * 24 * 8, ps[PARAM_IDX_QKVW]);
    TEST_ASSERT_EQUAL_SIZE_T(2 * 32 * 8, ps[PARAM_IDX_FCW]);
    TEST_ASSERT_EQUAL_SIZE_T(8, ps[PARAM_IDX_LNFB]);

    ParameterTensors p;
    float *pmem = tensor_alloc_params(&p, ps);
    TEST_ASSERT_EQUAL_PTR(pmem, p.wte);
    TEST_ASSERT_EQUAL_PTR(pmem + ptotal - ps[PARAM_IDX_LNFB], p.lnfb);
    for (size_t i = 0; i < ptotal; i++) TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, pmem[i]);
    free(pmem);

    size_t atotal = tensor_fill_act_sizes(as, c, 2, 4);
    ActivationTensors a;
    float *amem = tensor_alloc_acts(&a, as);
    TEST_ASSERT_EQUAL_PTR(amem, a.encoded);
    TEST_ASSERT_EQUAL_PTR(amem + atotal - 8, a.losses);
    free(amem);

    GradActivationTensors g;
    float *gmem = tensor_alloc_grad_acts(&g, c, 2, 4, &gtotal);
    TEST_ASSERT_EQUAL_PTR(gmem, g.dresidual_in);
    TEST_ASSERT_EQUAL_PTR(gmem + gtotal - 8, g.dlosses);
    free(gmem);
    float *gmem2 = tensor_alloc_grad_acts(&g, c, 2, 4, NULL);
    TEST_ASSERT_NOT_NULL(gmem2);
    free(gmem2);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_tensor_param_act_and_grad_arenas);
    return UNITY_END();
}
