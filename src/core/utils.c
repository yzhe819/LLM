#include "utils.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

enum {
    MINIMUM_ALLOCATION_UNITS = 1
};

void *llm_malloc_check(size_t num_bytes, const char *source_file, int source_line) {
    size_t effective_bytes = (num_bytes > 0) ? num_bytes : MINIMUM_ALLOCATION_UNITS;
    void *allocation = malloc(effective_bytes);
    if (!allocation) {
        fprintf(stderr, "[ERROR] OOM malloc(%zu) at %s:%d\n",
                num_bytes, source_file, source_line);
        exit(EXIT_FAILURE);
    }
    return allocation;
}

void *llm_calloc_check(size_t count, size_t elem_size,
                       const char *source_file, int source_line) {
    size_t effective_count = (count > 0) ? count : MINIMUM_ALLOCATION_UNITS;
    size_t effective_size  = (elem_size > 0) ? elem_size : MINIMUM_ALLOCATION_UNITS;
    void *allocation = calloc(effective_count, effective_size);
    if (!allocation) {
        fprintf(stderr, "[ERROR] OOM calloc(%zu, %zu) at %s:%d\n",
                count, elem_size, source_file, source_line);
        exit(EXIT_FAILURE);
    }
    return allocation;
}

FILE *llm_fopen_check(const char *path, const char *mode,
                      const char *source_file, int source_line) {
    FILE *stream = (path != NULL) ? fopen(path, mode) : NULL;
    if (!stream) {
        fprintf(stderr, "[ERROR] fopen('%s', '%s') failed at %s:%d: %s\n",
                path ? path : "(null)", mode ? mode : "(null)",
                source_file, source_line, strerror(errno));
        exit(EXIT_FAILURE);
    }
    return stream;
}

void llm_fread_check(void *buffer, size_t elem_size, size_t count, FILE *stream,
                     const char *source_file, int source_line) {
    if (count == 0) return;
    size_t items_read = fread(buffer, elem_size, count, stream);
    if (items_read != count) {
        fprintf(stderr, "[ERROR] fread got %zu/%zu items at %s:%d\n",
                items_read, count, source_file, source_line);
        exit(EXIT_FAILURE);
    }
}

void llm_fwrite_check(const void *buffer, size_t elem_size, size_t count, FILE *stream,
                      const char *source_file, int source_line) {
    if (count == 0) return;
    size_t items_written = fwrite(buffer, elem_size, count, stream);
    if (items_written != count) {
        fprintf(stderr, "[ERROR] fwrite wrote %zu/%zu items at %s:%d\n",
                items_written, count, source_file, source_line);
        exit(EXIT_FAILURE);
    }
}

void llm_fseek_check(FILE *stream, int64_t offset, int whence,
                     const char *source_file, int source_line) {
    off_t target_offset = (off_t)offset;
    if (!stream || (int64_t)target_offset != offset ||
        fseeko(stream, target_offset, whence) != 0) {
        fprintf(stderr, "[ERROR] fseeko failed at %s:%d: %s\n",
                source_file, source_line, strerror(errno));
        exit(EXIT_FAILURE);
    }
}

static bool has_valid_scalar_token(const char *text) {
    return text != NULL && text[0] != '\0' && !isspace((unsigned char)text[0]);
}

static bool equals_ascii_case_insensitive(const char *left, const char *right) {
    while (*left != '\0' && *right != '\0') {
        if (tolower((unsigned char)*left) != tolower((unsigned char)*right)) {
            return false;
        }
        left++;
        right++;
    }
    return *left == '\0' && *right == '\0';
}

LlmStatus llm_parse_int(const char *text, int *out_value) {
    if (!has_valid_scalar_token(text) || !out_value) return LLM_STATUS_ERROR;
    errno = 0;
    char *end_ptr = NULL;
    long parsed = strtol(text, &end_ptr, LLM_PARSE_BASE_DECIMAL);
    if (errno == ERANGE || end_ptr == text || *end_ptr != '\0' ||
        parsed < INT_MIN || parsed > INT_MAX) {
        return LLM_STATUS_ERROR;
    }
    *out_value = (int)parsed;
    return LLM_STATUS_OK;
}

LlmStatus llm_parse_float(const char *text, float *out_value) {
    if (!has_valid_scalar_token(text) || !out_value) return LLM_STATUS_ERROR;
    errno = 0;
    char *end_ptr = NULL;
    float parsed = strtof(text, &end_ptr);
    if (errno == ERANGE || end_ptr == text || *end_ptr != '\0' || !isfinite(parsed)) {
        return LLM_STATUS_ERROR;
    }
    *out_value = parsed;
    return LLM_STATUS_OK;
}

LlmStatus llm_parse_u64(const char *text, uint64_t *out_value) {
    if (!has_valid_scalar_token(text) || text[0] == '-' || !out_value) {
        return LLM_STATUS_ERROR;
    }
    errno = 0;
    char *end_ptr = NULL;
    unsigned long long parsed = strtoull(text, &end_ptr, LLM_PARSE_BASE_DECIMAL);
    if (errno == ERANGE || end_ptr == text || *end_ptr != '\0') {
        return LLM_STATUS_ERROR;
    }
    *out_value = (uint64_t)parsed;
    return LLM_STATUS_OK;
}

LlmStatus llm_parse_bool(const char *text, bool *out_value) {
    if (!has_valid_scalar_token(text) || !out_value) return LLM_STATUS_ERROR;
    if (strcmp(text, "1") == 0 || equals_ascii_case_insensitive(text, "true")) {
        *out_value = true;
        return LLM_STATUS_OK;
    }
    if (strcmp(text, "0") == 0 || equals_ascii_case_insensitive(text, "false")) {
        *out_value = false;
        return LLM_STATUS_OK;
    }
    return LLM_STATUS_ERROR;
}

LlmStatus llm_copy_str(char *dest, size_t dest_size, const char *source) {
    if (!dest || !source || dest_size == 0) return LLM_STATUS_ERROR;
    size_t length = strlen(source);
    if (length >= dest_size) return LLM_STATUS_ERROR;
    memcpy(dest, source, length + 1);
    return LLM_STATUS_OK;
}

char *llm_str_trim(char *text) {
    if (!text) return NULL;
    char *start = text;
    while (*start != '\0' && isspace((unsigned char)*start)) {
        start++;
    }
    size_t length = strlen(start);
    while (length > 0 && isspace((unsigned char)start[length - 1])) {
        start[--length] = '\0';
    }
    return start;
}

bool llm_file_exists(const char *path) {
    struct stat file_stat;
    return path != NULL && path[0] != '\0' &&
           stat(path, &file_stat) == 0 && S_ISREG(file_stat.st_mode);
}

static LlmStatus mkdir_if_missing(const char *dir_path) {
    if (mkdir(dir_path, LLM_DIR_PERMISSIONS) == 0) return LLM_STATUS_OK;
    struct stat dir_stat;
    if (errno == EEXIST && stat(dir_path, &dir_stat) == 0 && S_ISDIR(dir_stat.st_mode)) {
        return LLM_STATUS_OK;
    }
    return LLM_STATUS_ERROR;
}

LlmStatus llm_ensure_parent_dir(const char *path) {
    char path_copy[LLM_MAX_PATH_LEN];
    if (!path || !path[0] ||
        llm_copy_str(path_copy, sizeof(path_copy), path) != LLM_STATUS_OK) {
        return LLM_STATUS_ERROR;
    }

    char *last_slash = strrchr(path_copy, '/');
    if (!last_slash || last_slash == path_copy) return LLM_STATUS_OK;
    *last_slash = '\0';

    for (char *cursor = path_copy + 1; *cursor != '\0'; cursor++) {
        if (*cursor == '/') {
            *cursor = '\0';
            if (mkdir_if_missing(path_copy) != LLM_STATUS_OK) return LLM_STATUS_ERROR;
            *cursor = '/';
        }
    }
    return mkdir_if_missing(path_copy);
}

double llm_time_sec(void) {
    struct timespec timestamp;
    clock_gettime(CLOCK_MONOTONIC, &timestamp);
    return (double)timestamp.tv_sec + (double)timestamp.tv_nsec * LLM_NS_TO_SEC;
}

uint32_t llm_rand_u32(uint64_t *rng_state) {
    if (!rng_state) return 0;
    uint64_t state = (*rng_state != 0) ? *rng_state : LLM_RNG_FALLBACK_SEED;
    state ^= state >> LLM_RNG_SHIFT_1;
    state ^= state << LLM_RNG_SHIFT_2;
    state ^= state >> LLM_RNG_SHIFT_3;
    *rng_state = state;
    return (uint32_t)((state * LLM_RNG_MULTIPLIER) >> LLM_RNG_OUT_SHIFT);
}

float llm_rand_f32(uint64_t *rng_state) {
    if (!rng_state) return 0.0f;
    return (float)(llm_rand_u32(rng_state) >> LLM_RNG_F32_SHIFT) / LLM_RNG_F32_SCALE;
}

float llm_rand_normal(uint64_t *rng_state) {
    if (!rng_state) return 0.0f;
    float uniform_radius = fmaxf(llm_rand_f32(rng_state), LLM_RNG_BOX_MULLER_EPSILON);
    float uniform_angle  = llm_rand_f32(rng_state);
    float radius         = sqrtf(LLM_RNG_BOX_MULLER_LOG_SCALE * logf(uniform_radius));
    return radius * cosf((float)LLM_TWO_PI * uniform_angle);
}
