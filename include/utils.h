#ifndef LLM_UTILS_H
#define LLM_UTILS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include "constants.h"

/* Fail-fast memory allocation and checked file I/O wrappers (abort on OOM or I/O error). */
void *llm_malloc_check(size_t num_bytes, const char *source_file, int source_line);
void *llm_calloc_check(size_t count, size_t elem_size,
                       const char *source_file, int source_line);
FILE *llm_fopen_check(const char *path, const char *mode,
                      const char *source_file, int source_line);
void  llm_fread_check(void *buffer, size_t elem_size, size_t count, FILE *stream,
                      const char *source_file, int source_line);
void  llm_fwrite_check(const void *buffer, size_t elem_size, size_t count, FILE *stream,
                       const char *source_file, int source_line);
void  llm_fseek_check(FILE *stream, int64_t offset, int whence,
                      const char *source_file, int source_line);

#define MALLOC_CHECK(num_bytes) \
    llm_malloc_check((num_bytes), __FILE__, __LINE__)
#define CALLOC_CHECK(count, elem_size) \
    llm_calloc_check((count), (elem_size), __FILE__, __LINE__)
#define FOPEN_CHECK(path, mode) \
    llm_fopen_check((path), (mode), __FILE__, __LINE__)
#define FREAD_CHECK(buffer, elem_size, count, stream) \
    llm_fread_check((buffer), (elem_size), (count), (stream), __FILE__, __LINE__)
#define FWRITE_CHECK(buffer, elem_size, count, stream) \
    llm_fwrite_check((buffer), (elem_size), (count), (stream), __FILE__, __LINE__)
#define FSEEK_CHECK(stream, offset, whence) \
    llm_fseek_check((stream), (offset), (whence), __FILE__, __LINE__)

/* Strict scalar parsers, bounded string helpers, filesystem, timing, and xorshift64* PRNG. */
LlmStatus llm_parse_int(const char *text, int *out_value);
LlmStatus llm_parse_float(const char *text, float *out_value);
LlmStatus llm_parse_u64(const char *text, uint64_t *out_value);
LlmStatus llm_parse_bool(const char *text, bool *out_value);
LlmStatus llm_copy_str(char *dest, size_t dest_size, const char *source);
char     *llm_str_trim(char *text);
bool      llm_file_exists(const char *path);
LlmStatus llm_ensure_parent_dir(const char *path);
double    llm_time_sec(void);
uint32_t  llm_rand_u32(uint64_t *rng_state);
float     llm_rand_f32(uint64_t *rng_state);
float     llm_rand_normal(uint64_t *rng_state);

#endif /* LLM_UTILS_H */
