#if !defined(__APPLE__)
#define _POSIX_C_SOURCE 200809L
#endif

#include "parallel.h"
#include "constants.h"
#include "utils.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef USE_THREADS
#include <pthread.h>
#include <unistd.h>

typedef struct {
    pthread_t       threads[LLM_PARALLEL_MAX_THREADS];
    int             worker_ids[LLM_PARALLEL_MAX_THREADS];
    pthread_mutex_t dispatch_mutex; /* Serializes pool dispatch; trylock avoids nested deadlock */
    pthread_mutex_t mutex;
    pthread_cond_t  work_cond;
    pthread_cond_t  done_cond;

    int             initialized;
    int             stop;
    int             num_threads;
    int             spawned_workers;

    uint64_t        generation;
    int             active_threads;
    int             remaining;
    size_t          total_items;
    LLMParallelFn   fn;
    void           *ctx;
} ThreadPool;

/* Lock order invariant: g_init_mutex -> g_pool.dispatch_mutex -> g_pool.mutex. */
static pthread_mutex_t g_init_mutex        = PTHREAD_MUTEX_INITIALIZER;
static ThreadPool      g_pool;
static int             g_atexit_registered = 0;

static int detect_num_threads(void) {
    const char *env = getenv("LLM_NUM_THREADS");
    if (env && env[0]) {
        int requested = 0;
        if (llm_parse_int(env, &requested) == 0 && requested >= 1) {
            return (requested > LLM_PARALLEL_MAX_THREADS) ? LLM_PARALLEL_MAX_THREADS : requested;
        }
    }

    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 1) return 1;
    if (ncpu > LLM_PARALLEL_MAX_THREADS) return LLM_PARALLEL_MAX_THREADS;
    return (int)ncpu;
}

static void compute_slice(size_t total_items, int active_threads, int worker_id,
                          size_t *out_start, size_t *out_end) {
    size_t n    = (size_t)active_threads;
    size_t w    = (size_t)worker_id;
    size_t base = total_items / n;
    size_t rem  = total_items % n;

    *out_start = w * base + (w < rem ? w : rem);
    *out_end   = *out_start + base + (w < rem ? 1 : 0);
}

static void *worker_loop(void *arg) {
    int      worker_id = *(const int *)arg;
    uint64_t seen_gen  = 0;

    for (;;) {
        pthread_mutex_lock(&g_pool.mutex);
        while (!g_pool.stop && g_pool.generation == seen_gen) {
            pthread_cond_wait(&g_pool.work_cond, &g_pool.mutex);
        }
        if (g_pool.stop) {
            pthread_mutex_unlock(&g_pool.mutex);
            break;
        }

        seen_gen             = g_pool.generation;
        LLMParallelFn fn     = g_pool.fn;
        void         *ctx    = g_pool.ctx;
        size_t        total  = g_pool.total_items;
        int           active = g_pool.active_threads;
        pthread_mutex_unlock(&g_pool.mutex);

        if (worker_id < active) {
            size_t start = 0;
            size_t end   = 0;
            compute_slice(total, active, worker_id, &start, &end);
            if (start < end) {
                fn(start, end, worker_id, ctx);
            }
        }

        pthread_mutex_lock(&g_pool.mutex);
        g_pool.remaining--;
        if (g_pool.remaining == 0) {
            pthread_cond_signal(&g_pool.done_cond);
        }
        pthread_mutex_unlock(&g_pool.mutex);
    }

    return NULL;
}

/* Must be called with g_init_mutex held. */
static void pool_ensure_init_locked(void) {
    if (g_pool.initialized) return;

    int target = detect_num_threads();
    memset(&g_pool, 0, sizeof(g_pool));
    g_pool.num_threads = target;

    if (target <= 1) {
        g_pool.initialized = 1;
        return;
    }

    pthread_mutex_init(&g_pool.dispatch_mutex, NULL);
    pthread_mutex_init(&g_pool.mutex, NULL);
    pthread_cond_init(&g_pool.work_cond, NULL);
    pthread_cond_init(&g_pool.done_cond, NULL);

    int spawned = 0;
    for (int w = 1; w < target; w++) {
        g_pool.worker_ids[spawned] = w;
        if (pthread_create(&g_pool.threads[spawned], NULL, worker_loop,
                           &g_pool.worker_ids[spawned]) != 0) {
            break;
        }
        spawned++;
    }

    g_pool.spawned_workers = spawned;
    g_pool.num_threads     = spawned + 1;
    g_pool.initialized     = 1;

    if (spawned == 0) {
        pthread_mutex_destroy(&g_pool.dispatch_mutex);
        pthread_mutex_destroy(&g_pool.mutex);
        pthread_cond_destroy(&g_pool.work_cond);
        pthread_cond_destroy(&g_pool.done_cond);
    } else if (!g_atexit_registered) {
        atexit(llm_parallel_shutdown);
        g_atexit_registered = 1;
    }
}

int llm_parallel_num_threads(void) {
    pthread_mutex_lock(&g_init_mutex);
    int n = g_pool.initialized ? g_pool.num_threads : detect_num_threads();
    pthread_mutex_unlock(&g_init_mutex);
    return n;
}

void llm_parallel_for(size_t total_items, size_t min_items_per_thread,
                      LLMParallelFn fn, void *ctx) {
    if (!fn || total_items == 0) return;

    size_t min_chunk  = (min_items_per_thread > 0) ? min_items_per_thread : 1;
    size_t max_useful = total_items / min_chunk;
    if (max_useful <= 1) {
        fn(0, total_items, 0, ctx);
        return;
    }

    pthread_mutex_lock(&g_init_mutex);
    pool_ensure_init_locked();
    int can_dispatch = (g_pool.spawned_workers > 0 &&
                        pthread_mutex_trylock(&g_pool.dispatch_mutex) == 0);
    int num_threads  = g_pool.num_threads;
    pthread_mutex_unlock(&g_init_mutex);

    if (!can_dispatch) {
        fn(0, total_items, 0, ctx);
        return;
    }

    int active = (max_useful < (size_t)num_threads) ? (int)max_useful : num_threads;

    pthread_mutex_lock(&g_pool.mutex);
    g_pool.fn             = fn;
    g_pool.ctx            = ctx;
    g_pool.total_items    = total_items;
    g_pool.active_threads = active;
    g_pool.remaining      = g_pool.spawned_workers;
    g_pool.generation++;
    pthread_cond_broadcast(&g_pool.work_cond);
    pthread_mutex_unlock(&g_pool.mutex);

    size_t start0 = 0;
    size_t end0   = 0;
    compute_slice(total_items, active, 0, &start0, &end0);
    if (start0 < end0) {
        fn(start0, end0, 0, ctx);
    }

    pthread_mutex_lock(&g_pool.mutex);
    while (g_pool.remaining > 0) {
        pthread_cond_wait(&g_pool.done_cond, &g_pool.mutex);
    }
    pthread_mutex_unlock(&g_pool.mutex);

    pthread_mutex_unlock(&g_pool.dispatch_mutex);
}

void llm_parallel_shutdown(void) {
    pthread_mutex_lock(&g_init_mutex);
    if (!g_pool.initialized) {
        pthread_mutex_unlock(&g_init_mutex);
        return;
    }

    if (g_pool.spawned_workers > 0) {
        /* Wait for any active dispatch to complete before tearing down workers. */
        pthread_mutex_lock(&g_pool.dispatch_mutex);
        pthread_mutex_lock(&g_pool.mutex);
        g_pool.stop = 1;
        pthread_cond_broadcast(&g_pool.work_cond);
        pthread_mutex_unlock(&g_pool.mutex);

        for (int i = 0; i < g_pool.spawned_workers; i++) {
            pthread_join(g_pool.threads[i], NULL);
        }
        pthread_mutex_unlock(&g_pool.dispatch_mutex);

        pthread_mutex_destroy(&g_pool.dispatch_mutex);
        pthread_mutex_destroy(&g_pool.mutex);
        pthread_cond_destroy(&g_pool.work_cond);
        pthread_cond_destroy(&g_pool.done_cond);
    }

    memset(&g_pool, 0, sizeof(g_pool));
    pthread_mutex_unlock(&g_init_mutex);
}

#else /* !USE_THREADS */

int llm_parallel_num_threads(void) {
    return 1;
}

void llm_parallel_for(size_t total_items, size_t min_items_per_thread,
                      LLMParallelFn fn, void *ctx) {
    (void)min_items_per_thread;
    if (!fn || total_items == 0) return;
    fn(0, total_items, 0, ctx);
}

void llm_parallel_shutdown(void) {
}

#endif /* USE_THREADS */
