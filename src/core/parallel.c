#include "parallel.h"
#include "constants.h"
#include "utils.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    SINGLE_THREAD_COUNT        = 1,
    MINIMUM_ITEMS_PER_CHUNK    = 1,
    CALLER_WORKER_ID           = 0,
    FIRST_BACKGROUND_WORKER_ID = 1
};

size_t llm_parallel_min_rows(size_t row_width) {
    if (row_width == 0) return LLM_PARALLEL_MIN_ELEMENTS;
    if (row_width >= LLM_PARALLEL_MIN_ELEMENTS) return MINIMUM_ITEMS_PER_CHUNK;
    return (LLM_PARALLEL_MIN_ELEMENTS + row_width - 1) / row_width;
}

#ifdef USE_THREADS
#include <pthread.h>
#include <unistd.h>

typedef struct {
    pthread_t       threads[LLM_PARALLEL_MAX_THREADS];
    int             worker_slots[LLM_PARALLEL_MAX_THREADS];
    pthread_cond_t  worker_conds[LLM_PARALLEL_MAX_THREADS];
    uint64_t        worker_generations[LLM_PARALLEL_MAX_THREADS];

    pthread_mutex_t dispatch_mutex; /* Serializes pool dispatch; trylock prevents deadlock */
    pthread_mutex_t state_mutex;
    pthread_cond_t  work_done_cond;

    bool            is_initialized;
    bool            should_stop;
    int             num_threads;
    int             spawned_workers;

    int             active_threads;
    int             remaining_workers;
    size_t          total_items;
    LlmParallelFn   task_fn;
    void           *context;
} ThreadPool;

/* Lock order invariant: g_init_mutex -> g_pool.dispatch_mutex -> g_pool.state_mutex. */
static pthread_mutex_t g_init_mutex        = PTHREAD_MUTEX_INITIALIZER;
static ThreadPool      g_pool;
static bool            g_atexit_registered = false;

static int detect_num_threads(void) {
    const char *env_override = getenv(LLM_ENV_NUM_THREADS);
    if (env_override && env_override[0] != '\0') {
        int requested_threads = 0;
        if (llm_parse_int(env_override, &requested_threads) == LLM_STATUS_OK &&
            requested_threads >= SINGLE_THREAD_COUNT) {
            return (requested_threads > LLM_PARALLEL_MAX_THREADS)
                 ? LLM_PARALLEL_MAX_THREADS
                 : requested_threads;
        }
    }

    long online_cores = sysconf(_SC_NPROCESSORS_ONLN);
    if (online_cores < SINGLE_THREAD_COUNT) return SINGLE_THREAD_COUNT;
    if (online_cores > LLM_PARALLEL_MAX_THREADS) return LLM_PARALLEL_MAX_THREADS;
    return (int)online_cores;
}

static void compute_worker_slice(size_t total_items, int active_threads, int worker_id,
                                 size_t *out_start_index, size_t *out_end_index) {
    size_t thread_count = (size_t)active_threads;
    size_t worker_index = (size_t)worker_id;
    size_t base_items   = total_items / thread_count;
    size_t extra_items  = total_items % thread_count;

    *out_start_index = worker_index * base_items +
                       (worker_index < extra_items ? worker_index : extra_items);
    *out_end_index   = *out_start_index + base_items +
                       (worker_index < extra_items ? 1 : 0);
}

static void *worker_loop(void *arg) {
    int      slot            = *(const int *)arg;
    int      worker_id       = slot + FIRST_BACKGROUND_WORKER_ID;
    uint64_t seen_generation = 0;

    pthread_mutex_lock(&g_pool.state_mutex);
    for (;;) {
        while (!g_pool.should_stop && g_pool.worker_generations[slot] == seen_generation) {
            pthread_cond_wait(&g_pool.worker_conds[slot], &g_pool.state_mutex);
        }
        if (g_pool.should_stop) {
            pthread_mutex_unlock(&g_pool.state_mutex);
            break;
        }

        seen_generation              = g_pool.worker_generations[slot];
        LlmParallelFn task_fn        = g_pool.task_fn;
        void         *context        = g_pool.context;
        size_t        total_items    = g_pool.total_items;
        int           active_threads = g_pool.active_threads;
        pthread_mutex_unlock(&g_pool.state_mutex);

        size_t start_index = 0;
        size_t end_index   = 0;
        compute_worker_slice(total_items, active_threads, worker_id,
                             &start_index, &end_index);
        if (start_index < end_index) {
            task_fn(start_index, end_index, worker_id, context);
        }

        pthread_mutex_lock(&g_pool.state_mutex);
        g_pool.remaining_workers--;
        if (g_pool.remaining_workers == 0) {
            pthread_cond_signal(&g_pool.work_done_cond);
        }
    }

    return NULL;
}

/* Must be called with g_init_mutex held. */
static void ensure_pool_initialized_locked(void) {
    if (g_pool.is_initialized) return;

    int target_threads = detect_num_threads();
    memset(&g_pool, 0, sizeof(g_pool));
    g_pool.num_threads = target_threads;

    if (target_threads <= SINGLE_THREAD_COUNT) {
        g_pool.is_initialized = true;
        return;
    }

    pthread_mutex_init(&g_pool.dispatch_mutex, NULL);
    pthread_mutex_init(&g_pool.state_mutex, NULL);
    pthread_cond_init(&g_pool.work_done_cond, NULL);

    int spawned = 0;
    for (int worker_id = FIRST_BACKGROUND_WORKER_ID; worker_id < target_threads; worker_id++) {
        g_pool.worker_slots[spawned] = spawned;
        pthread_cond_init(&g_pool.worker_conds[spawned], NULL);
        if (pthread_create(&g_pool.threads[spawned], NULL, worker_loop,
                           &g_pool.worker_slots[spawned]) != 0) {
            pthread_cond_destroy(&g_pool.worker_conds[spawned]);
            break;
        }
        spawned++;
    }

    g_pool.spawned_workers = spawned;
    g_pool.num_threads     = spawned + SINGLE_THREAD_COUNT;
    g_pool.is_initialized  = true;

    if (spawned == 0) {
        pthread_mutex_destroy(&g_pool.dispatch_mutex);
        pthread_mutex_destroy(&g_pool.state_mutex);
        pthread_cond_destroy(&g_pool.work_done_cond);
    } else if (!g_atexit_registered) {
        atexit(llm_parallel_shutdown);
        g_atexit_registered = true;
    }
}

static bool try_acquire_pool_dispatch(int *out_num_threads) {
    pthread_mutex_lock(&g_init_mutex);
    ensure_pool_initialized_locked();
    bool acquired = (g_pool.spawned_workers > 0 &&
                     pthread_mutex_trylock(&g_pool.dispatch_mutex) == 0);
    *out_num_threads = g_pool.num_threads;
    pthread_mutex_unlock(&g_init_mutex);
    return acquired;
}

static void run_dispatched_parallel_for(size_t total_items, int active_threads,
                                        LlmParallelFn task_fn, void *context) {
    int active_workers = active_threads - SINGLE_THREAD_COUNT;

    pthread_mutex_lock(&g_pool.state_mutex);
    g_pool.task_fn           = task_fn;
    g_pool.context           = context;
    g_pool.total_items       = total_items;
    g_pool.active_threads    = active_threads;
    g_pool.remaining_workers = active_workers;
    for (int slot = 0; slot < active_workers; slot++) {
        g_pool.worker_generations[slot]++;
        pthread_cond_signal(&g_pool.worker_conds[slot]);
    }
    pthread_mutex_unlock(&g_pool.state_mutex);

    size_t caller_start = 0;
    size_t caller_end   = 0;
    compute_worker_slice(total_items, active_threads, CALLER_WORKER_ID,
                         &caller_start, &caller_end);
    if (caller_start < caller_end) {
        task_fn(caller_start, caller_end, CALLER_WORKER_ID, context);
    }

    pthread_mutex_lock(&g_pool.state_mutex);
    while (g_pool.remaining_workers > 0) {
        pthread_cond_wait(&g_pool.work_done_cond, &g_pool.state_mutex);
    }
    pthread_mutex_unlock(&g_pool.state_mutex);

    pthread_mutex_unlock(&g_pool.dispatch_mutex);
}

int llm_parallel_num_threads(void) {
    pthread_mutex_lock(&g_init_mutex);
    int thread_count = g_pool.is_initialized ? g_pool.num_threads : detect_num_threads();
    pthread_mutex_unlock(&g_init_mutex);
    return thread_count;
}

void llm_parallel_for(size_t total_items, size_t min_items_per_thread,
                      LlmParallelFn task_fn, void *context) {
    if (!task_fn || total_items == 0) return;

    size_t min_chunk         = (min_items_per_thread > 0)
                             ? min_items_per_thread
                             : MINIMUM_ITEMS_PER_CHUNK;
    size_t max_useful_chunks = total_items / min_chunk;
    if (max_useful_chunks < LLM_PARALLEL_MIN_CHUNKS) {
        task_fn(0, total_items, CALLER_WORKER_ID, context);
        return;
    }

    int num_threads = SINGLE_THREAD_COUNT;
    if (!try_acquire_pool_dispatch(&num_threads)) {
        task_fn(0, total_items, CALLER_WORKER_ID, context);
        return;
    }

    int active_threads = (max_useful_chunks < (size_t)num_threads)
                       ? (int)max_useful_chunks
                       : num_threads;
    run_dispatched_parallel_for(total_items, active_threads, task_fn, context);
}

void llm_parallel_shutdown(void) {
    pthread_mutex_lock(&g_init_mutex);
    if (!g_pool.is_initialized) {
        pthread_mutex_unlock(&g_init_mutex);
        return;
    }

    if (g_pool.spawned_workers > 0) {
        /* Wait for any active dispatch to complete before tearing down workers. */
        pthread_mutex_lock(&g_pool.dispatch_mutex);
        pthread_mutex_lock(&g_pool.state_mutex);
        g_pool.should_stop = true;
        for (int slot = 0; slot < g_pool.spawned_workers; slot++) {
            pthread_cond_signal(&g_pool.worker_conds[slot]);
        }
        pthread_mutex_unlock(&g_pool.state_mutex);

        for (int slot = 0; slot < g_pool.spawned_workers; slot++) {
            pthread_join(g_pool.threads[slot], NULL);
            pthread_cond_destroy(&g_pool.worker_conds[slot]);
        }
        pthread_mutex_unlock(&g_pool.dispatch_mutex);

        pthread_mutex_destroy(&g_pool.dispatch_mutex);
        pthread_mutex_destroy(&g_pool.state_mutex);
        pthread_cond_destroy(&g_pool.work_done_cond);
    }

    memset(&g_pool, 0, sizeof(g_pool));
    pthread_mutex_unlock(&g_init_mutex);
}

#else /* !USE_THREADS */

int llm_parallel_num_threads(void) {
    return SINGLE_THREAD_COUNT;
}

void llm_parallel_for(size_t total_items, size_t min_items_per_thread,
                      LlmParallelFn task_fn, void *context) {
    (void)min_items_per_thread;
    if (!task_fn || total_items == 0) return;
    task_fn(0, total_items, CALLER_WORKER_ID, context);
}

void llm_parallel_shutdown(void) {
}

#endif /* USE_THREADS */
