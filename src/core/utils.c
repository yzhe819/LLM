#define _POSIX_C_SOURCE 200809L

#include "utils.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

void *llm_malloc_check(size_t bytes, const char *file, int line) {
    void *ptr = malloc(bytes ? bytes : 1);
    if (!ptr) {
        fprintf(stderr, "[ERROR] OOM malloc(%zu) at %s:%d\n", bytes, file, line);
        exit(EXIT_FAILURE);
    }
    return ptr;
}

void *llm_calloc_check(size_t count, size_t size, const char *file, int line) {
    void *ptr = calloc(count ? count : 1, size ? size : 1);
    if (!ptr) {
        fprintf(stderr, "[ERROR] OOM calloc(%zu, %zu) at %s:%d\n", count, size, file, line);
        exit(EXIT_FAILURE);
    }
    return ptr;
}

FILE *llm_fopen_check(const char *path, const char *mode, const char *file, int line) {
    FILE *fp = fopen(path, mode);
    if (!fp) {
        fprintf(stderr, "[ERROR] fopen('%s', '%s') failed at %s:%d: %s\n",
                path, mode, file, line, strerror(errno));
        exit(EXIT_FAILURE);
    }
    return fp;
}

void llm_fread_check(void *ptr, size_t size, size_t count, FILE *fp, const char *file, int line) {
    if (count == 0) return;
    size_t n = fread(ptr, size, count, fp);
    if (n != count) {
        fprintf(stderr, "[ERROR] fread got %zu/%zu items at %s:%d\n", n, count, file, line);
        exit(EXIT_FAILURE);
    }
}

void llm_fwrite_check(const void *ptr, size_t size, size_t count, FILE *fp, const char *file, int line) {
    if (count == 0) return;
    size_t n = fwrite(ptr, size, count, fp);
    if (n != count) {
        fprintf(stderr, "[ERROR] fwrite wrote %zu/%zu items at %s:%d\n", n, count, file, line);
        exit(EXIT_FAILURE);
    }
}

void llm_fseek_check(FILE *fp, off_t offset, int whence, const char *file, int line) {
    if (fseeko(fp, offset, whence) != 0) {
        fprintf(stderr, "[ERROR] fseeko failed at %s:%d: %s\n", file, line, strerror(errno));
        exit(EXIT_FAILURE);
    }
}

int llm_parse_int(const char *s, int *out) {
    if (!s || s[0] == '\0' || !out) return -1;
    errno = 0;
    char *end = NULL;
    long val = strtol(s, &end, LLM_PARSE_BASE_DEC);
    if (errno == ERANGE || end == s || *end != '\0' || val < INT_MIN || val > INT_MAX) {
        return -1;
    }
    *out = (int)val;
    return 0;
}

int llm_parse_float(const char *s, float *out) {
    if (!s || s[0] == '\0' || !out) return -1;
    errno = 0;
    char *end = NULL;
    float val = strtof(s, &end);
    if (errno == ERANGE || end == s || *end != '\0' || !isfinite(val)) {
        return -1;
    }
    *out = val;
    return 0;
}

int llm_parse_u64(const char *s, uint64_t *out) {
    if (!s || s[0] == '\0' || s[0] == '-' || !out) return -1;
    errno = 0;
    char *end = NULL;
    unsigned long long val = strtoull(s, &end, LLM_PARSE_BASE_DEC);
    if (errno == ERANGE || end == s || *end != '\0') {
        return -1;
    }
    *out = (uint64_t)val;
    return 0;
}

int llm_copy_str(char *dst, size_t dst_size, const char *src) {
    if (!dst || !src || dst_size == 0) return -1;
    size_t len = strlen(src);
    if (len >= dst_size) return -1;
    memcpy(dst, src, len + 1);
    return 0;
}

int llm_file_exists(const char *path) {
    if (!path || path[0] == '\0') return 0;
    struct stat st;
    return (stat(path, &st) == 0 && S_ISREG(st.st_mode)) ? 1 : 0;
}

static int mkdir_if_missing(const char *dir) {
    return (mkdir(dir, LLM_DIR_PERMS) == 0 || errno == EEXIST) ? 0 : -1;
}

int llm_ensure_parent_dir(const char *path) {
    if (!path || path[0] == '\0') return -1;

    char buf[LLM_MAX_PATH_LEN];
    size_t len = strlen(path);
    if (len >= sizeof(buf)) return -1;
    memcpy(buf, path, len + 1);

    char *slash = strrchr(buf, '/');
    if (!slash || slash == buf) return 0;
    *slash = '\0';

    for (char *p = buf + 1; *p != '\0'; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir_if_missing(buf) != 0) return -1;
            *p = '/';
        }
    }
    return mkdir_if_missing(buf);
}

double llm_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * LLM_NS_TO_SEC;
}

uint32_t llm_rand_u32(uint64_t *state) {
    /* xorshift64* — identical to karpathy/llm.c */
    uint64_t x = (*state != 0) ? *state : LLM_RNG_FALLBACK_SEED;
    x ^= x >> LLM_RNG_SHIFT_1;
    x ^= x << LLM_RNG_SHIFT_2;
    x ^= x >> LLM_RNG_SHIFT_3;
    *state = x;
    return (uint32_t)((x * LLM_RNG_MULTIPLIER) >> LLM_RNG_OUT_SHIFT);
}

float llm_rand_f32(uint64_t *state) {
    return (float)(llm_rand_u32(state) >> LLM_RNG_F32_SHIFT) / LLM_RNG_F32_SCALE;
}

float llm_rand_normal(uint64_t *state) {
    float u1 = fmaxf(llm_rand_f32(state), LLM_RNG_BOX_MULLER_EPS);
    float u2 = llm_rand_f32(state);
    return sqrtf(-2.0f * logf(u1)) * cosf((float)(2.0 * LLM_PI) * u2);
}
