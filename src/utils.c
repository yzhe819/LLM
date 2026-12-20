#define _POSIX_C_SOURCE 200809L

#include "utils.h"

#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

void *llm_malloc_check(size_t bytes, const char *file, int line) {
    if (bytes == 0) {
        bytes = 1;
    }
    void *ptr = malloc(bytes);
    if (!ptr) {
        fprintf(stderr, "[ERROR] Out of memory allocating %zu bytes at %s:%d\n",
                bytes, file, line);
        exit(EXIT_FAILURE);
    }
    return ptr;
}

void *llm_calloc_check(size_t count, size_t size, const char *file, int line) {
    if (count == 0 || size == 0) {
        count = 1;
        size = 1;
    }
    void *ptr = calloc(count, size);
    if (!ptr) {
        fprintf(stderr, "[ERROR] Out of memory calloc(%zu, %zu) at %s:%d\n",
                count, size, file, line);
        exit(EXIT_FAILURE);
    }
    return ptr;
}

FILE *llm_fopen_check(const char *path, const char *mode, const char *file, int line) {
    FILE *fp = fopen(path, mode);
    if (!fp) {
        fprintf(stderr, "[ERROR] Failed to open '%s' (mode '%s') at %s:%d: %s\n",
                path, mode, file, line, strerror(errno));
        exit(EXIT_FAILURE);
    }
    return fp;
}

void llm_fread_check(void *ptr, size_t size, size_t count, FILE *fp, const char *file, int line) {
    if (count == 0) return;
    size_t read = fread(ptr, size, count, fp);
    if (read != count) {
        fprintf(stderr, "[ERROR] fread expected %zu items (size %zu) but got %zu at %s:%d\n",
                count, size, read, file, line);
        exit(EXIT_FAILURE);
    }
}

void llm_fwrite_check(const void *ptr, size_t size, size_t count, FILE *fp, const char *file, int line) {
    if (count == 0) return;
    size_t written = fwrite(ptr, size, count, fp);
    if (written != count) {
        fprintf(stderr, "[ERROR] fwrite expected %zu items (size %zu) but wrote %zu at %s:%d\n",
                count, size, written, file, line);
        exit(EXIT_FAILURE);
    }
}

void llm_fseek_check(FILE *fp, long offset, int whence, const char *file, int line) {
    if (fseek(fp, offset, whence) != 0) {
        fprintf(stderr, "[ERROR] fseek failed at %s:%d: %s\n",
                file, line, strerror(errno));
        exit(EXIT_FAILURE);
    }
}

int llm_file_exists(const char *path) {
    if (!path || path[0] == '\0') return 0;
    struct stat st;
    return (stat(path, &st) == 0 && S_ISREG(st.st_mode)) ? 1 : 0;
}

int llm_ensure_parent_dir(const char *path) {
    if (!path || path[0] == '\0') return -1;

    char buf[1024];
    size_t len = strlen(path);
    if (len >= sizeof(buf)) return -1;
    memcpy(buf, path, len + 1);

    /* Strip filename to get parent directory path. */
    char *last_slash = strrchr(buf, '/');
    if (!last_slash || last_slash == buf) {
        return 0; /* Current directory or root directory already exists. */
    }
    *last_slash = '\0';

    /* Create directories incrementally from left to right. */
    for (char *p = buf + 1; *p != '\0'; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(buf, 0755) != 0 && errno != EEXIST) {
                return -1;
            }
            *p = '/';
        }
    }
    if (mkdir(buf, 0755) != 0 && errno != EEXIST) {
        return -1;
    }
    return 0;
}

double llm_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

uint32_t llm_rand_u32(uint64_t *state) {
    /* xorshift64* — identical to karpathy/llm.c */
    uint64_t x = *state;
    if (x == 0) {
        x = 0x9E3779B97F4A7C15ULL; /* Guard against zero seed */
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1DULL) >> 32);
}

float llm_rand_f32(uint64_t *state) {
    /* 24-bit uniform float in [0, 1) */
    return (float)(llm_rand_u32(state) >> 8) / 16777216.0f;
}

float llm_rand_normal(uint64_t *state) {
    /* Box-Muller transform for standard normal N(0, 1) */
    float u1 = llm_rand_f32(state);
    float u2 = llm_rand_f32(state);
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf((float)(2.0 * M_PI) * u2);
}
