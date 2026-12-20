#define _POSIX_C_SOURCE 200809L

#include "unity.h"
#include "parallel.h"
#include "constants.h"

#include <stdlib.h>

typedef struct {
    int *values;
    int  touched_workers[LLM_PARALLEL_MAX_THREADS];
} FillCtx;

static void fill_worker(size_t start, size_t end, int worker_id, void *raw_ctx) {
    FillCtx *ctx = (FillCtx *)raw_ctx;
    ctx->touched_workers[worker_id] = 1;
    for (size_t i = start; i < end; i++) {
        ctx->values[i] = (int)(i * 3 + 7);
    }
}

static void nested_inner_worker(size_t start, size_t end, int worker_id, void *raw_ctx) {
    (void)worker_id;
    int *out = (int *)raw_ctx;
    for (size_t i = start; i < end; i++) {
        out[i] += 1;
    }
}

static void nested_outer_worker(size_t start, size_t end, int worker_id, void *raw_ctx) {
    (void)worker_id;
    int *out = (int *)raw_ctx;
    /* Calling llm_parallel_for inside an active parallel region must safely run inline. */
    llm_parallel_for(end - start, 1, nested_inner_worker, out + start);
}

static void test_parallel_for_inline_multi_nested_and_shutdown(void) {
    unsetenv("LLM_NUM_THREADS");
    int n_threads = llm_parallel_num_threads();
    TEST_ASSERT_GREATER_OR_EQUAL(1, n_threads);
    TEST_ASSERT_LESS_OR_EQUAL(LLM_PARALLEL_MAX_THREADS, n_threads);

    /* Guard cases: NULL callback or 0 items must be safe no-ops. */
    llm_parallel_for(100, 1, NULL, NULL);
    llm_parallel_for(0, 1, fill_worker, NULL);

    /* Inline fallback when total_items < 2 * min_items_per_thread. */
    int small_vals[8] = {0};
    FillCtx small_ctx = {.values = small_vals};
    llm_parallel_for(8, 8, fill_worker, &small_ctx);
    for (int i = 0; i < 8; i++) {
        TEST_ASSERT_EQUAL_INT(i * 3 + 7, small_vals[i]);
    }
    TEST_ASSERT_EQUAL_INT(1, small_ctx.touched_workers[0]);

    /* Full parallel dispatch across all workers. */
    const size_t N = 20000;
    int *vals = (int *)calloc(N, sizeof(int));
    TEST_ASSERT_NOT_NULL(vals);
    FillCtx big_ctx = {.values = vals};

    llm_parallel_for(N, 128, fill_worker, &big_ctx);
    TEST_ASSERT_EQUAL_INT(n_threads, llm_parallel_num_threads());
    for (size_t i = 0; i < N; i++) {
        TEST_ASSERT_EQUAL_INT((int)(i * 3 + 7), vals[i]);
    }

    /* Re-entrant nested parallel_for must never deadlock and must touch every item once. */
    int nested[256] = {0};
    llm_parallel_for(256, 16, nested_outer_worker, nested);
    for (int i = 0; i < 256; i++) {
        TEST_ASSERT_EQUAL_INT(1, nested[i]);
    }

    /* Clean shutdown and LLM_NUM_THREADS override (both multi-thread and single-thread). */
    llm_parallel_shutdown();
    llm_parallel_shutdown(); /* idempotent */

#ifdef USE_THREADS
    setenv("LLM_NUM_THREADS", "2", 1);
    TEST_ASSERT_EQUAL_INT(2, llm_parallel_num_threads());
    memset(vals, 0, N * sizeof(int));
    llm_parallel_for(N, 128, fill_worker, &big_ctx);
    TEST_ASSERT_EQUAL_INT(2, llm_parallel_num_threads());
    for (size_t i = 0; i < N; i++) {
        TEST_ASSERT_EQUAL_INT((int)(i * 3 + 7), vals[i]);
    }
    llm_parallel_shutdown();

    setenv("LLM_NUM_THREADS", "1", 1);
    TEST_ASSERT_EQUAL_INT(1, llm_parallel_num_threads());
    memset(vals, 0, N * sizeof(int));
    llm_parallel_for(N, 128, fill_worker, &big_ctx);
    for (size_t i = 0; i < N; i++) {
        TEST_ASSERT_EQUAL_INT((int)(i * 3 + 7), vals[i]);
    }
    llm_parallel_shutdown();

    setenv("LLM_NUM_THREADS", "not_a_number", 1);
    TEST_ASSERT_GREATER_OR_EQUAL(1, llm_parallel_num_threads());
    unsetenv("LLM_NUM_THREADS");
#endif

    free(vals);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_parallel_for_inline_multi_nested_and_shutdown);
    return UNITY_END();
}
