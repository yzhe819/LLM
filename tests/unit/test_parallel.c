#include "unity.h"
#include "constants.h"
#include "parallel.h"

#include <stdlib.h>

enum {
    WORKER_VALUE_SCALE    = 3,
    WORKER_VALUE_BIAS     = 7,
    INLINE_SMALL_ITEMS    = 8,
    GUARD_DUMMY_ITEMS     = 100,
    FULL_DISPATCH_ITEMS   = 20000,
    FULL_DISPATCH_GRAIN   = 128,
    NESTED_TOTAL_ITEMS    = 256,
    NESTED_OUTER_GRAIN    = 16,
    PARTIAL_WORKER_ITEMS  = 2,
    PARTIAL_DISPATCH_RUNS = 16,
    UNEVEN_ROW_WIDTH      = 1000,
    WIDE_ROW_MULTIPLIER   = 4,
    ENV_OVERWRITE_FLAG    = 1
};

typedef struct {
    int *values;
    int  touched_workers[LLM_PARALLEL_MAX_THREADS];
} FillTaskContext;

static int expected_worker_value(size_t index) {
    return (int)(index * WORKER_VALUE_SCALE + WORKER_VALUE_BIAS);
}

static void fill_range_worker(size_t start_index, size_t end_index,
                              int worker_id, void *raw_context) {
    FillTaskContext *context = (FillTaskContext *)raw_context;
    context->touched_workers[worker_id] = 1;
    for (size_t idx = start_index; idx < end_index; idx++) {
        context->values[idx] = expected_worker_value(idx);
    }
}

static void nested_inner_worker(size_t start_index, size_t end_index,
                                int worker_id, void *raw_context) {
    (void)worker_id;
    int *counts = (int *)raw_context;
    for (size_t idx = start_index; idx < end_index; idx++) {
        counts[idx] += 1;
    }
}

static void nested_outer_worker(size_t start_index, size_t end_index,
                                int worker_id, void *raw_context) {
    (void)worker_id;
    int *counts = (int *)raw_context;
    llm_parallel_for(end_index - start_index, 1, nested_inner_worker, counts + start_index);
}

void tearDown(void) {
    llm_parallel_shutdown();
    unsetenv(LLM_ENV_NUM_THREADS);
}

static void test_parallel_min_rows_handles_zero_small_and_large_widths(void) {
    TEST_ASSERT_EQUAL_SIZE_T(LLM_PARALLEL_MIN_ELEMENTS, llm_parallel_min_rows(0));
    TEST_ASSERT_EQUAL_SIZE_T(LLM_PARALLEL_MIN_ELEMENTS, llm_parallel_min_rows(1));
    TEST_ASSERT_EQUAL_SIZE_T(1U, llm_parallel_min_rows(LLM_PARALLEL_MIN_ELEMENTS));
    TEST_ASSERT_EQUAL_SIZE_T(1U, llm_parallel_min_rows(
                                     (size_t)LLM_PARALLEL_MIN_ELEMENTS * WIDE_ROW_MULTIPLIER));

    size_t expected_uneven = ((size_t)LLM_PARALLEL_MIN_ELEMENTS + UNEVEN_ROW_WIDTH - 1U)
                           / (size_t)UNEVEN_ROW_WIDTH;
    TEST_ASSERT_EQUAL_SIZE_T(expected_uneven, llm_parallel_min_rows(UNEVEN_ROW_WIDTH));
}

static void test_parallel_for_guards_and_inline_small_work_fallback(void) {
    unsetenv(LLM_ENV_NUM_THREADS);
    int detected_threads = llm_parallel_num_threads();
    TEST_ASSERT_GREATER_OR_EQUAL(1, detected_threads);
    TEST_ASSERT_LESS_OR_EQUAL(LLM_PARALLEL_MAX_THREADS, detected_threads);

    llm_parallel_for(GUARD_DUMMY_ITEMS, 1, NULL, NULL);
    llm_parallel_for(0, 1, fill_range_worker, NULL);

    int small_values[INLINE_SMALL_ITEMS] = {0};
    FillTaskContext small_ctx = {.values = small_values};
    llm_parallel_for(INLINE_SMALL_ITEMS, INLINE_SMALL_ITEMS, fill_range_worker, &small_ctx);

    for (size_t idx = 0; idx < INLINE_SMALL_ITEMS; idx++) {
        TEST_ASSERT_EQUAL_INT(expected_worker_value(idx), small_values[idx]);
    }
    TEST_ASSERT_EQUAL_INT(1, small_ctx.touched_workers[0]);
}

static void test_parallel_for_full_dispatch_and_nested_reentrancy(void) {
    unsetenv(LLM_ENV_NUM_THREADS);
    int expected_threads = llm_parallel_num_threads();

    int *values = (int *)calloc(FULL_DISPATCH_ITEMS, sizeof(int));
    TEST_ASSERT_NOT_NULL(values);
    FillTaskContext full_ctx = {.values = values};

    llm_parallel_for(FULL_DISPATCH_ITEMS, FULL_DISPATCH_GRAIN, fill_range_worker, &full_ctx);
    TEST_ASSERT_EQUAL_INT(expected_threads, llm_parallel_num_threads());
    for (size_t idx = 0; idx < FULL_DISPATCH_ITEMS; idx++) {
        TEST_ASSERT_EQUAL_INT(expected_worker_value(idx), values[idx]);
    }
    free(values);

    int nested_counts[NESTED_TOTAL_ITEMS] = {0};
    llm_parallel_for(NESTED_TOTAL_ITEMS, NESTED_OUTER_GRAIN, nested_outer_worker, nested_counts);
    for (size_t idx = 0; idx < NESTED_TOTAL_ITEMS; idx++) {
        TEST_ASSERT_EQUAL_INT(1, nested_counts[idx]);
    }
}

static void test_parallel_for_partial_active_workers_when_items_fewer_than_threads(void) {
    setenv(LLM_ENV_NUM_THREADS, "8", ENV_OVERWRITE_FLAG);
    llm_parallel_shutdown();

    for (int round_idx = 0; round_idx < PARTIAL_DISPATCH_RUNS; round_idx++) {
        int partial_values[PARTIAL_WORKER_ITEMS] = {0};
        FillTaskContext partial_ctx = {.values = partial_values};
        llm_parallel_for(PARTIAL_WORKER_ITEMS, 1, fill_range_worker, &partial_ctx);
        for (size_t idx = 0; idx < PARTIAL_WORKER_ITEMS; idx++) {
            TEST_ASSERT_EQUAL_INT(expected_worker_value(idx), partial_values[idx]);
        }
        for (int worker_id = PARTIAL_WORKER_ITEMS;
             worker_id < LLM_PARALLEL_MAX_THREADS;
             worker_id++) {
            TEST_ASSERT_EQUAL_INT(0, partial_ctx.touched_workers[worker_id]);
        }
    }

    int full_values[NESTED_TOTAL_ITEMS] = {0};
    FillTaskContext followup_ctx = {.values = full_values};
    llm_parallel_for(NESTED_TOTAL_ITEMS, 1, fill_range_worker, &followup_ctx);
    for (size_t idx = 0; idx < NESTED_TOTAL_ITEMS; idx++) {
        TEST_ASSERT_EQUAL_INT(expected_worker_value(idx), full_values[idx]);
    }
}

static void test_parallel_shutdown_idempotence_and_thread_env_overrides(void) {
    llm_parallel_shutdown();
    llm_parallel_shutdown();

#ifdef USE_THREADS
    int values[NESTED_TOTAL_ITEMS] = {0};
    FillTaskContext task_ctx = {.values = values};

    setenv(LLM_ENV_NUM_THREADS, "2", ENV_OVERWRITE_FLAG);
    TEST_ASSERT_EQUAL_INT(2, llm_parallel_num_threads());
    llm_parallel_for(NESTED_TOTAL_ITEMS, NESTED_OUTER_GRAIN, fill_range_worker, &task_ctx);
    TEST_ASSERT_EQUAL_INT(2, llm_parallel_num_threads());
    for (size_t idx = 0; idx < NESTED_TOTAL_ITEMS; idx++) {
        TEST_ASSERT_EQUAL_INT(expected_worker_value(idx), values[idx]);
    }
    llm_parallel_shutdown();

    memset(values, 0, sizeof(values));
    setenv(LLM_ENV_NUM_THREADS, "1", ENV_OVERWRITE_FLAG);
    TEST_ASSERT_EQUAL_INT(1, llm_parallel_num_threads());
    llm_parallel_for(NESTED_TOTAL_ITEMS, NESTED_OUTER_GRAIN, fill_range_worker, &task_ctx);
    for (size_t idx = 0; idx < NESTED_TOTAL_ITEMS; idx++) {
        TEST_ASSERT_EQUAL_INT(expected_worker_value(idx), values[idx]);
    }
    llm_parallel_shutdown();

    setenv(LLM_ENV_NUM_THREADS, "not_a_number", ENV_OVERWRITE_FLAG);
    int fallback_threads = llm_parallel_num_threads();
    TEST_ASSERT_GREATER_OR_EQUAL(1, fallback_threads);
#endif
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_parallel_min_rows_handles_zero_small_and_large_widths);
    RUN_TEST(test_parallel_for_guards_and_inline_small_work_fallback);
    RUN_TEST(test_parallel_for_full_dispatch_and_nested_reentrancy);
    RUN_TEST(test_parallel_for_partial_active_workers_when_items_fewer_than_threads);
    RUN_TEST(test_parallel_shutdown_idempotence_and_thread_env_overrides);
    return UNITY_END();
}
