#ifndef LLM_UTILS_H
#define LLM_UTILS_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/types.h>
#include "constants.h"

/* Fail-fast memory allocation and checked file I/O wrappers (abort on OOM or I/O error). */
void *llm_malloc_check(size_t bytes, const char *file, int line);
void *llm_calloc_check(size_t count, size_t size, const char *file, int line);
FILE *llm_fopen_check(const char *path, const char *mode, const char *file, int line);
void  llm_fread_check(void *ptr, size_t size, size_t count, FILE *fp, const char *file, int line);
void  llm_fwrite_check(const void *ptr, size_t size, size_t count, FILE *fp, const char *file, int line);
void  llm_fseek_check(FILE *fp, off_t offset, int whence, const char *file, int line);

#define MALLOC_CHECK(bytes)          llm_malloc_check((bytes), __FILE__, __LINE__)
#define CALLOC_CHECK(count, size)    llm_calloc_check((count), (size), __FILE__, __LINE__)
#define FOPEN_CHECK(path, mode)      llm_fopen_check((path), (mode), __FILE__, __LINE__)
#define FREAD_CHECK(p, s, n, fp)     llm_fread_check((p), (s), (n), (fp), __FILE__, __LINE__)
#define FWRITE_CHECK(p, s, n, fp)    llm_fwrite_check((p), (s), (n), (fp), __FILE__, __LINE__)
#define FSEEK_CHECK(fp, off, whence) llm_fseek_check((fp), (off), (whence), __FILE__, __LINE__)

/* Strict parsers, bounded string copy, filesystem, timing, and xorshift64* PRNG. */
int      llm_parse_int(const char *s, int *out);
int      llm_parse_float(const char *s, float *out);
int      llm_parse_u64(const char *s, uint64_t *out);
int      llm_copy_str(char *dst, size_t dst_size, const char *src);
int      llm_file_exists(const char *path);
int      llm_ensure_parent_dir(const char *path);
double   llm_time_sec(void);
uint32_t llm_rand_u32(uint64_t *state);
float    llm_rand_f32(uint64_t *state);
float    llm_rand_normal(uint64_t *state);

#endif /* LLM_UTILS_H */
