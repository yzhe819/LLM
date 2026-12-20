#include "unity.h"
#include "tensor.h"

#include <stdlib.h>

/* Unit tests covering every function in src/core/tensor.c */

static GPT2Config sample_cfg(void) {
    GPT2Config cfg = {
        .max_seq_len       = 16,
        .vocab_size        = 20,
        .padded_vocab_size = 32,
        .num_layers        = 2,
        .num_heads         = 2,
        .channels          = 8
    };
    return cfg;
}

static void test_fill_and_alloc_params(void) {
    GPT2Config c = sample_cfg();
    size_t sizes[NUM_PARAMETER_TENSORS];
    size_t total = tensor_fill_param_sizes(sizes, c);

    TEST_ASSERT_EQUAL_SIZE_T(32 * 8,         sizes[0]);  /* wte */
    TEST_ASSERT_EQUAL_SIZE_T(16 * 8,         sizes[1]);  /* wpe */
    TEST_ASSERT_EQUAL_SIZE_T(2 * 8,          sizes[2]);  /* ln1w */
    TEST_ASSERT_EQUAL_SIZE_T(2 * 8,          sizes[3]);  /* ln1b */
    TEST_ASSERT_EQUAL_SIZE_T(2 * 24 * 8,     sizes[4]);  /* qkvw */
    TEST_ASSERT_EQUAL_SIZE_T(2 * 24,         sizes[5]);  /* qkvb */
    TEST_ASSERT_EQUAL_SIZE_T(2 * 8 * 8,      sizes[6]);  /* attprojw */
    TEST_ASSERT_EQUAL_SIZE_T(2 * 8,          sizes[7]);  /* attprojb */
    TEST_ASSERT_EQUAL_SIZE_T(2 * 8,          sizes[8]);  /* ln2w */
    TEST_ASSERT_EQUAL_SIZE_T(2 * 8,          sizes[9]);  /* ln2b */
    TEST_ASSERT_EQUAL_SIZE_T(2 * 32 * 8,     sizes[10]); /* fcw */
    TEST_ASSERT_EQUAL_SIZE_T(2 * 32,         sizes[11]); /* fcb */
    TEST_ASSERT_EQUAL_SIZE_T(2 * 8 * 32,     sizes[12]); /* fcprojw */
    TEST_ASSERT_EQUAL_SIZE_T(2 * 8,          sizes[13]); /* fcprojb */
    TEST_ASSERT_EQUAL_SIZE_T(8,              sizes[14]); /* lnfw */
    TEST_ASSERT_EQUAL_SIZE_T(8,              sizes[15]); /* lnfb */

    ParameterTensors params;
    float *mem = tensor_alloc_params(&params, sizes);
    TEST_ASSERT_NOT_NULL(mem);
    TEST_ASSERT_EQUAL_PTR(mem, params.wte);
    TEST_ASSERT_EQUAL_PTR(params.wte + sizes[0], params.wpe);
    TEST_ASSERT_EQUAL_PTR(mem + total - sizes[15], params.lnfb);

    /* Contiguous buffer must be zero-initialized */
    for (size_t i = 0; i < total; i++) {
        TEST_ASSERT_FLOAT_WITHIN(0.0f, 0.0f, mem[i]);
    }
    free(mem);
}

static void test_fill_and_alloc_acts(void) {
    GPT2Config c = sample_cfg();
    int B = 2, T = 4;
    size_t sizes[NUM_ACTIVATION_TENSORS];
    size_t total = tensor_fill_act_sizes(sizes, c, B, T);

    TEST_ASSERT_EQUAL_SIZE_T((size_t)(B * T * c.channels), sizes[0]);            /* encoded */
    TEST_ASSERT_EQUAL_SIZE_T((size_t)(B * T * c.padded_vocab_size), sizes[20]);  /* logits */
    TEST_ASSERT_EQUAL_SIZE_T((size_t)(B * T), sizes[22]);                        /* losses */

    ActivationTensors acts;
    float *mem = tensor_alloc_acts(&acts, sizes);
    TEST_ASSERT_NOT_NULL(mem);
    TEST_ASSERT_EQUAL_PTR(mem, acts.encoded);
    TEST_ASSERT_EQUAL_PTR(mem + total - sizes[22], acts.losses);
    free(mem);
}

static void test_alloc_grad_acts(void) {
    GPT2Config c = sample_cfg();
    int B = 2, T = 4;
    GradActivationTensors gacts;
    size_t total = 0;
    float *mem = tensor_alloc_grad_acts(&gacts, c, B, T, &total);
    TEST_ASSERT_NOT_NULL(mem);
    TEST_ASSERT_GREATER_THAN(0U, total);
    TEST_ASSERT_EQUAL_PTR(mem, gacts.dresidual_in);
    TEST_ASSERT_EQUAL_PTR(mem + total - (size_t)(B * T), gacts.dlosses);
    free(mem);

    /* out_total == NULL must also be supported safely */
    float *mem2 = tensor_alloc_grad_acts(&gacts, c, B, T, NULL);
    TEST_ASSERT_NOT_NULL(mem2);
    free(mem2);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_fill_and_alloc_params);
    RUN_TEST(test_fill_and_alloc_acts);
    RUN_TEST(test_alloc_grad_acts);
    return UNITY_END();
}
