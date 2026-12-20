#ifndef LLM_PARALLEL_H
#define LLM_PARALLEL_H

#include <stddef.h>

/*
 * Persistent Pthread Worker Pool
 *
 * Spawns background worker threads once on first use and reuses them across all
 * training/inference steps, avoiding per-layer pthread_create/join overhead.
 * When compiled without USE_THREADS, executes inline on the calling thread.
 */

typedef void (*LLMParallelFn)(size_t start, size_t end, int worker_id, void *ctx);

/* Return total worker slots available (calling thread + background workers, >= 1). */
int llm_parallel_num_threads(void);

/*
 * Partition [0, total_items) across up to llm_parallel_num_threads() threads.
 * Each participating thread invokes fn(start, end, worker_id, ctx) where
 * worker_id is in [0, llm_parallel_num_threads()). Falls back inline when
 * total_items < 2 * min_items_per_thread or USE_THREADS is disabled.
 */
void llm_parallel_for(size_t total_items, size_t min_items_per_thread,
                      LLMParallelFn fn, void *ctx);

/* Join all background workers and release synchronization primitives (also registered via atexit). */
void llm_parallel_shutdown(void);

#endif /* LLM_PARALLEL_H */
