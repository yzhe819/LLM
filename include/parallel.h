#ifndef LLM_PARALLEL_H
#define LLM_PARALLEL_H

#include <stddef.h>

/*
 * Persistent Pthread Worker Pool
 *
 * Spawns background worker threads once on first use and reuses them across all
 * training and inference steps, avoiding per-layer thread creation overhead.
 * Set environment variable LLM_NUM_THREADS (1..LLM_PARALLEL_MAX_THREADS) to
 * override automatic CPU-core detection. When compiled without USE_THREADS,
 * executes inline on the calling thread.
 */

typedef void (*LlmParallelFn)(size_t start_index, size_t end_index,
                              int worker_id, void *context);

/* Return total worker slots available (calling thread + background workers, >= 1). */
int llm_parallel_num_threads(void);

/*
 * Compute minimum rows per worker thread so each chunk covers at least
 * LLM_PARALLEL_MIN_ELEMENTS scalar operations (shared by matmul & cross-entropy).
 */
size_t llm_parallel_min_rows(size_t row_width);

/*
 * Partition [0, total_items) across up to llm_parallel_num_threads() threads.
 * Safe under re-entrant worker calls and concurrent external callers (falls back
 * inline when the pool is busy or total_items < LLM_PARALLEL_MIN_CHUNKS * min_items_per_thread).
 */
void llm_parallel_for(size_t total_items, size_t min_items_per_thread,
                      LlmParallelFn task_fn, void *context);

/* Join background workers and release synchronization primitives (also registered via atexit). */
void llm_parallel_shutdown(void);

#endif /* LLM_PARALLEL_H */
