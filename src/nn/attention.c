#include "layers.h"
#include "constants.h"
#include "parallel.h"

#include <math.h>
#include <stdbool.h>
#include <string.h>

#if defined(USE_ACCELERATE)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#elif defined(USE_OPENBLAS)
#include <cblas.h>
#endif

/*
 * Layer 4: Multi-Head Causal Self-Attention
 *
 * For each (batch_idx, head_idx) with head_dim = channels / num_heads,
 * attn_scale = 1 / sqrt(head_dim):
 *   attn_scores[q, k]  = (query[q] . key[k]) * attn_scale  for k <= q
 *   attn_weights[q, :] = softmax(attn_scores[q, 0..q])     (k > q masked to 0)
 *   output[q, head]    = sum_{k <= q} attn_weights[q, k] * value[k, head]
 *
 * Shapes: input (batch_size, seq_len, 3 * channels) [interleaved Q|K|V],
 *         attn_scores / attn_weights (batch_size, num_heads, seq_len, seq_len),
 *         output (batch_size, seq_len, channels).
 */

static inline size_t qkv_offset(int seq_len, int channels, int head_dim,
                                int batch_idx, int seq_pos, int head_idx,
                                LlmQkvPart part) {
    size_t token_index = (size_t)batch_idx * (size_t)seq_len + (size_t)seq_pos;
    size_t qkv_stride  = (size_t)LLM_QKV_FACTOR * (size_t)channels;
    size_t part_offset = (size_t)part * (size_t)channels;
    size_t head_offset = (size_t)head_idx * (size_t)head_dim;
    return token_index * qkv_stride + part_offset + head_offset;
}

static inline size_t head_output_offset(int seq_len, int channels, int head_dim,
                                        int batch_idx, int seq_pos, int head_idx) {
    size_t token_index = (size_t)batch_idx * (size_t)seq_len + (size_t)seq_pos;
    return token_index * (size_t)channels + (size_t)head_idx * (size_t)head_dim;
}

/*
 * Row-wise causal softmax: normalizes scores[0..query_pos] into weights[0..query_pos]
 * and zeros weights[query_pos+1..row_stride). Supports weights == scores in-place.
 */
static void causal_softmax_row(float *weights, const float *scores,
                               int query_pos, int row_stride) {
    int   active_len = query_pos + 1;
    float max_score  = scores[0];
    for (int key_pos = 1; key_pos < active_len; key_pos++) {
        if (scores[key_pos] > max_score) max_score = scores[key_pos];
    }

    float exp_sum = 0.0f;
#if defined(USE_ACCELERATE)
    if (active_len >= LLM_ATTENTION_BLAS_MIN_SEQ_LEN) {
        for (int key_pos = 0; key_pos < active_len; key_pos++) {
            weights[key_pos] = scores[key_pos] - max_score;
        }
        vvexpf(weights, weights, &active_len);
        for (int key_pos = 0; key_pos < active_len; key_pos++) {
            exp_sum += weights[key_pos];
        }
    } else
#endif
    {
        for (int key_pos = 0; key_pos < active_len; key_pos++) {
            float exp_val    = expf(scores[key_pos] - max_score);
            weights[key_pos] = exp_val;
            exp_sum         += exp_val;
        }
    }

    float inv_sum = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;
    for (int key_pos = 0; key_pos < active_len; key_pos++) {
        weights[key_pos] *= inv_sum;
    }
    if (active_len < row_stride) {
        memset(weights + active_len, 0, (size_t)(row_stride - active_len) * sizeof(float));
    }
}

/* Row-wise causal softmax backward: grad_scores = weights * (grad_weights - dot), tail zeroed. */
static void causal_softmax_backward_row(float *grad_scores, const float *weights,
                                        const float *grad_weights,
                                        int query_pos, int row_stride) {
    int   active_len        = query_pos + 1;
    float weighted_grad_dot = 0.0f;
    for (int key_pos = 0; key_pos < active_len; key_pos++) {
        weighted_grad_dot += weights[key_pos] * grad_weights[key_pos];
    }
    for (int key_pos = 0; key_pos < active_len; key_pos++) {
        grad_scores[key_pos] = weights[key_pos] * (grad_weights[key_pos] - weighted_grad_dot);
    }
    if (active_len < row_stride) {
        memset(grad_scores + active_len, 0, (size_t)(row_stride - active_len) * sizeof(float));
    }
}

static void attention_forward_head_scalar(float *output, float *scores_head, float *weights_head,
                                          const float *input, int seq_len, int channels,
                                          int head_dim, float attn_scale,
                                          int batch_idx, int head_idx) {
    for (int query_pos = 0; query_pos < seq_len; query_pos++) {
        const float *query =
            input + qkv_offset(seq_len, channels, head_dim,
                               batch_idx, query_pos, head_idx, LLM_QKV_QUERY);
        float *scores_row  = scores_head + (size_t)query_pos * (size_t)seq_len;
        float *weights_row = weights_head + (size_t)query_pos * (size_t)seq_len;

        for (int key_pos = 0; key_pos <= query_pos; key_pos++) {
            const float *key =
                input + qkv_offset(seq_len, channels, head_dim,
                                   batch_idx, key_pos, head_idx, LLM_QKV_KEY);
            float dot_sum = 0.0f;
            for (int dim_idx = 0; dim_idx < head_dim; dim_idx++) {
                dot_sum += query[dim_idx] * key[dim_idx];
            }
            scores_row[key_pos] = dot_sum * attn_scale;
        }

        causal_softmax_row(weights_row, scores_row, query_pos, seq_len);

        float *out_head =
            output + head_output_offset(seq_len, channels, head_dim,
                                        batch_idx, query_pos, head_idx);
        memset(out_head, 0, (size_t)head_dim * sizeof(float));
        for (int key_pos = 0; key_pos <= query_pos; key_pos++) {
            const float *value =
                input + qkv_offset(seq_len, channels, head_dim,
                                   batch_idx, key_pos, head_idx, LLM_QKV_VALUE);
            float attn_weight = weights_row[key_pos];
            for (int dim_idx = 0; dim_idx < head_dim; dim_idx++) {
                out_head[dim_idx] += attn_weight * value[dim_idx];
            }
        }
    }
}

static void attention_backward_head_scalar(float *grad_input, float *grad_scores_head,
                                           float *grad_weights_head, const float *grad_output,
                                           const float *input, const float *weights_head,
                                           int seq_len, int channels, int head_dim,
                                           float attn_scale, int batch_idx, int head_idx) {
    for (int query_pos = 0; query_pos < seq_len; query_pos++) {
        size_t       row_offset       = (size_t)query_pos * (size_t)seq_len;
        const float *weights_row      = weights_head + row_offset;
        float       *grad_weights_row = grad_weights_head + row_offset;
        float       *grad_scores_row  = grad_scores_head + row_offset;
        const float *grad_out_head    =
            grad_output + head_output_offset(seq_len, channels, head_dim,
                                             batch_idx, query_pos, head_idx);

        for (int key_pos = 0; key_pos <= query_pos; key_pos++) {
            size_t value_off = qkv_offset(seq_len, channels, head_dim,
                                          batch_idx, key_pos, head_idx, LLM_QKV_VALUE);
            const float *value      = input + value_off;
            float       *grad_value = grad_input + value_off;
            float        attn_weight = weights_row[key_pos];
            float        grad_weight = 0.0f;
            for (int dim_idx = 0; dim_idx < head_dim; dim_idx++) {
                grad_weight         += value[dim_idx] * grad_out_head[dim_idx];
                grad_value[dim_idx] += attn_weight * grad_out_head[dim_idx];
            }
            grad_weights_row[key_pos] = grad_weight;
        }

        causal_softmax_backward_row(grad_scores_row, weights_row, grad_weights_row,
                                    query_pos, seq_len);

        size_t query_off = qkv_offset(seq_len, channels, head_dim,
                                      batch_idx, query_pos, head_idx, LLM_QKV_QUERY);
        const float *query      = input + query_off;
        float       *grad_query = grad_input + query_off;

        for (int key_pos = 0; key_pos <= query_pos; key_pos++) {
            size_t key_off = qkv_offset(seq_len, channels, head_dim,
                                        batch_idx, key_pos, head_idx, LLM_QKV_KEY);
            const float *key               = input + key_off;
            float       *grad_key          = grad_input + key_off;
            float        scaled_grad_score = grad_scores_row[key_pos] * attn_scale;
            for (int dim_idx = 0; dim_idx < head_dim; dim_idx++) {
                grad_query[dim_idx] += key[dim_idx] * scaled_grad_score;
                grad_key[dim_idx]   += query[dim_idx] * scaled_grad_score;
            }
        }
    }
}

#if defined(USE_ACCELERATE) || defined(USE_OPENBLAS)

static void attention_forward_head_blas(float *output, float *scores_head, float *weights_head,
                                        const float *input, int seq_len, int channels,
                                        int head_dim, float attn_scale,
                                        int batch_idx, int head_idx) {
    int          qkv_stride = LLM_QKV_FACTOR * channels;
    const float *query_head = input + qkv_offset(seq_len, channels, head_dim,
                                                 batch_idx, 0, head_idx, LLM_QKV_QUERY);
    const float *key_head   = input + qkv_offset(seq_len, channels, head_dim,
                                                 batch_idx, 0, head_idx, LLM_QKV_KEY);
    const float *value_head = input + qkv_offset(seq_len, channels, head_dim,
                                                 batch_idx, 0, head_idx, LLM_QKV_VALUE);
    float       *out_head   = output + head_output_offset(seq_len, channels, head_dim,
                                                          batch_idx, 0, head_idx);

    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                seq_len, seq_len, head_dim, attn_scale,
                query_head, qkv_stride, key_head, qkv_stride, 0.0f, scores_head, seq_len);

    for (int query_pos = 0; query_pos < seq_len; query_pos++) {
        size_t row_offset = (size_t)query_pos * (size_t)seq_len;
        causal_softmax_row(weights_head + row_offset, scores_head + row_offset,
                           query_pos, seq_len);
    }

    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                seq_len, head_dim, seq_len, 1.0f,
                weights_head, seq_len, value_head, qkv_stride, 0.0f, out_head, channels);
}

static void attention_backward_head_blas(float *grad_input, float *grad_scores_head,
                                         float *grad_weights_head, const float *grad_output,
                                         const float *input, const float *weights_head,
                                         int seq_len, int channels, int head_dim,
                                         float attn_scale, int batch_idx, int head_idx) {
    int    qkv_stride = LLM_QKV_FACTOR * channels;
    size_t query_off  = qkv_offset(seq_len, channels, head_dim,
                                   batch_idx, 0, head_idx, LLM_QKV_QUERY);
    size_t key_off    = qkv_offset(seq_len, channels, head_dim,
                                   batch_idx, 0, head_idx, LLM_QKV_KEY);
    size_t value_off  = qkv_offset(seq_len, channels, head_dim,
                                   batch_idx, 0, head_idx, LLM_QKV_VALUE);

    const float *query_head    = input + query_off;
    const float *key_head      = input + key_off;
    const float *value_head    = input + value_off;
    const float *grad_out_head = grad_output + head_output_offset(seq_len, channels, head_dim,
                                                                  batch_idx, 0, head_idx);
    float       *grad_query    = grad_input + query_off;
    float       *grad_key      = grad_input + key_off;
    float       *grad_value    = grad_input + value_off;

    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                seq_len, seq_len, head_dim, 1.0f,
                grad_out_head, channels, value_head, qkv_stride, 0.0f, grad_weights_head, seq_len);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                seq_len, head_dim, seq_len, 1.0f,
                weights_head, seq_len, grad_out_head, channels, 1.0f, grad_value, qkv_stride);

    for (int query_pos = 0; query_pos < seq_len; query_pos++) {
        size_t row_offset = (size_t)query_pos * (size_t)seq_len;
        causal_softmax_backward_row(grad_scores_head + row_offset,
                                    weights_head + row_offset,
                                    grad_weights_head + row_offset,
                                    query_pos, seq_len);
    }

    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                seq_len, head_dim, seq_len, attn_scale,
                grad_scores_head, seq_len, key_head, qkv_stride, 1.0f, grad_query, qkv_stride);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                seq_len, head_dim, seq_len, attn_scale,
                grad_scores_head, seq_len, query_head, qkv_stride, 1.0f, grad_key, qkv_stride);
}

static void attention_forward_head(float *output, float *attn_scores, float *attn_weights,
                                   const float *input, int seq_len, int channels, int num_heads,
                                   int batch_idx, int head_idx) {
    int    head_dim    = channels / num_heads;
    float  attn_scale  = 1.0f / sqrtf((float)head_dim);
    size_t head_index  = (size_t)batch_idx * (size_t)num_heads + (size_t)head_idx;
    size_t matrix_off  = head_index * (size_t)seq_len * (size_t)seq_len;
    float *scores_head  = attn_scores + matrix_off;
    float *weights_head = attn_weights + matrix_off;

    if (seq_len >= LLM_ATTENTION_BLAS_MIN_SEQ_LEN) {
        attention_forward_head_blas(output, scores_head, weights_head, input,
                                    seq_len, channels, head_dim, attn_scale, batch_idx, head_idx);
    } else {
        attention_forward_head_scalar(output, scores_head, weights_head, input,
                                      seq_len, channels, head_dim, attn_scale, batch_idx, head_idx);
    }
}

static void attention_backward_head(float *grad_input, float *grad_attn_scores,
                                    float *grad_attn_weights, const float *grad_output,
                                    const float *input, const float *attn_weights,
                                    int seq_len, int channels, int num_heads,
                                    int batch_idx, int head_idx) {
    int          head_dim          = channels / num_heads;
    float        attn_scale        = 1.0f / sqrtf((float)head_dim);
    size_t       head_index        = (size_t)batch_idx * (size_t)num_heads + (size_t)head_idx;
    size_t       matrix_off        = head_index * (size_t)seq_len * (size_t)seq_len;
    const float *weights_head      = attn_weights + matrix_off;
    float       *grad_weights_head = grad_attn_weights + matrix_off;
    float       *grad_scores_head  = grad_attn_scores + matrix_off;

    if (seq_len >= LLM_ATTENTION_BLAS_MIN_SEQ_LEN) {
        attention_backward_head_blas(grad_input, grad_scores_head, grad_weights_head,
                                     grad_output, input, weights_head,
                                     seq_len, channels, head_dim, attn_scale, batch_idx, head_idx);
    } else {
        attention_backward_head_scalar(grad_input, grad_scores_head, grad_weights_head,
                                       grad_output, input, weights_head, seq_len, channels,
                                       head_dim, attn_scale, batch_idx, head_idx);
    }
}

static void kv_step_attend_head(float *out_head, float *attn_scores,
                                const float *key_head, const float *value_head,
                                const float *query, int cache_pos, int head_dim,
                                float attn_scale) {
    int active_len = cache_pos + 1;
    cblas_sgemv(CblasRowMajor, CblasNoTrans,
                active_len, head_dim, attn_scale, key_head, head_dim, query, 1,
                0.0f, attn_scores, 1);
    causal_softmax_row(attn_scores, attn_scores, cache_pos, active_len);
    cblas_sgemv(CblasRowMajor, CblasTrans,
                active_len, head_dim, 1.0f, value_head, head_dim, attn_scores, 1,
                0.0f, out_head, 1);
}

#else /* Pure C11 Reference */

static void attention_forward_head(float *output, float *attn_scores, float *attn_weights,
                                   const float *input, int seq_len, int channels, int num_heads,
                                   int batch_idx, int head_idx) {
    int    head_dim     = channels / num_heads;
    float  attn_scale   = 1.0f / sqrtf((float)head_dim);
    size_t head_index   = (size_t)batch_idx * (size_t)num_heads + (size_t)head_idx;
    size_t matrix_off   = head_index * (size_t)seq_len * (size_t)seq_len;
    float *scores_head  = attn_scores + matrix_off;
    float *weights_head = attn_weights + matrix_off;

    attention_forward_head_scalar(output, scores_head, weights_head, input,
                                  seq_len, channels, head_dim, attn_scale, batch_idx, head_idx);
}

static void attention_backward_head(float *grad_input, float *grad_attn_scores,
                                    float *grad_attn_weights, const float *grad_output,
                                    const float *input, const float *attn_weights,
                                    int seq_len, int channels, int num_heads,
                                    int batch_idx, int head_idx) {
    int          head_dim          = channels / num_heads;
    float        attn_scale        = 1.0f / sqrtf((float)head_dim);
    size_t       head_index        = (size_t)batch_idx * (size_t)num_heads + (size_t)head_idx;
    size_t       matrix_off        = head_index * (size_t)seq_len * (size_t)seq_len;
    const float *weights_head      = attn_weights + matrix_off;
    float       *grad_weights_head = grad_attn_weights + matrix_off;
    float       *grad_scores_head  = grad_attn_scores + matrix_off;

    attention_backward_head_scalar(grad_input, grad_scores_head, grad_weights_head,
                                   grad_output, input, weights_head,
                                   seq_len, channels, head_dim, attn_scale, batch_idx, head_idx);
}

static void kv_step_attend_head(float *out_head, float *attn_scores,
                                const float *key_head, const float *value_head,
                                const float *query, int cache_pos, int head_dim,
                                float attn_scale) {
    int active_len = cache_pos + 1;
    for (int key_pos = 0; key_pos < active_len; key_pos++) {
        const float *cached_key = key_head + (size_t)key_pos * (size_t)head_dim;
        float        dot_sum    = 0.0f;
        for (int dim_idx = 0; dim_idx < head_dim; dim_idx++) {
            dot_sum += query[dim_idx] * cached_key[dim_idx];
        }
        attn_scores[key_pos] = dot_sum * attn_scale;
    }

    causal_softmax_row(attn_scores, attn_scores, cache_pos, active_len);

    memset(out_head, 0, (size_t)head_dim * sizeof(float));
    for (int key_pos = 0; key_pos < active_len; key_pos++) {
        const float *cached_val  = value_head + (size_t)key_pos * (size_t)head_dim;
        float        attn_weight = attn_scores[key_pos];
        for (int dim_idx = 0; dim_idx < head_dim; dim_idx++) {
            out_head[dim_idx] += attn_weight * cached_val[dim_idx];
        }
    }
}

#endif /* USE_ACCELERATE || USE_OPENBLAS */

typedef struct {
    float       *output;
    float       *attn_scores;
    float       *attn_weights;
    const float *input;
    int          seq_len;
    int          channels;
    int          num_heads;
} AttentionForwardCtx;

static void attention_forward_worker(size_t start_job, size_t end_job,
                                     int worker_id, void *raw_context) {
    (void)worker_id;
    const AttentionForwardCtx *ctx = (const AttentionForwardCtx *)raw_context;
    size_t num_heads = (size_t)ctx->num_heads;

    for (size_t job_idx = start_job; job_idx < end_job; job_idx++) {
        int batch_idx = (int)(job_idx / num_heads);
        int head_idx  = (int)(job_idx % num_heads);
        attention_forward_head(ctx->output, ctx->attn_scores, ctx->attn_weights, ctx->input,
                               ctx->seq_len, ctx->channels, ctx->num_heads, batch_idx, head_idx);
    }
}

typedef struct {
    float       *grad_input;
    float       *grad_attn_scores;
    float       *grad_attn_weights;
    const float *grad_output;
    const float *input;
    const float *attn_weights;
    int          seq_len;
    int          channels;
    int          num_heads;
} AttentionBackwardCtx;

static void attention_backward_worker(size_t start_job, size_t end_job,
                                      int worker_id, void *raw_context) {
    (void)worker_id;
    const AttentionBackwardCtx *ctx = (const AttentionBackwardCtx *)raw_context;
    size_t num_heads = (size_t)ctx->num_heads;

    for (size_t job_idx = start_job; job_idx < end_job; job_idx++) {
        int batch_idx = (int)(job_idx / num_heads);
        int head_idx  = (int)(job_idx % num_heads);
        attention_backward_head(ctx->grad_input, ctx->grad_attn_scores, ctx->grad_attn_weights,
                                ctx->grad_output, ctx->input, ctx->attn_weights,
                                ctx->seq_len, ctx->channels, ctx->num_heads, batch_idx, head_idx);
    }
}

static bool should_parallelize_heads(size_t total_heads, int seq_len) {
#if defined(USE_OPENBLAS)
    /* Avoid nested thread oversubscription when OpenBLAS parallelizes GEMM internally. */
    if (seq_len >= LLM_ATTENTION_BLAS_MIN_SEQ_LEN) return false;
#endif
    return total_heads >= LLM_ATTENTION_MIN_PARALLEL_HEADS &&
           seq_len >= LLM_ATTENTION_MIN_PARALLEL_SEQ_LEN;
}

void attention_forward(float *output, float *attn_scores, float *attn_weights,
                       const float *input,
                       int batch_size, int seq_len, int channels, int num_heads) {
    if (batch_size <= 0 || seq_len <= 0 || channels <= 0 || num_heads <= 0) return;

    size_t total_heads = (size_t)batch_size * (size_t)num_heads;
    AttentionForwardCtx ctx = {
        .output       = output,
        .attn_scores  = attn_scores,
        .attn_weights = attn_weights,
        .input        = input,
        .seq_len      = seq_len,
        .channels     = channels,
        .num_heads    = num_heads
    };
    if (should_parallelize_heads(total_heads, seq_len)) {
        llm_parallel_for(total_heads, 1, attention_forward_worker, &ctx);
    } else {
        attention_forward_worker(0, total_heads, 0, &ctx);
    }
}

void attention_backward(float *grad_input, float *grad_attn_scores,
                        float *grad_attn_weights, const float *grad_output,
                        const float *input, const float *attn_weights,
                        int batch_size, int seq_len, int channels, int num_heads) {
    if (batch_size <= 0 || seq_len <= 0 || channels <= 0 || num_heads <= 0) return;

    size_t total_heads = (size_t)batch_size * (size_t)num_heads;
    AttentionBackwardCtx ctx = {
        .grad_input        = grad_input,
        .grad_attn_scores  = grad_attn_scores,
        .grad_attn_weights = grad_attn_weights,
        .grad_output       = grad_output,
        .input             = input,
        .attn_weights      = attn_weights,
        .seq_len           = seq_len,
        .channels          = channels,
        .num_heads         = num_heads
    };
    if (should_parallelize_heads(total_heads, seq_len)) {
        llm_parallel_for(total_heads, 1, attention_backward_worker, &ctx);
    } else {
        attention_backward_worker(0, total_heads, 0, &ctx);
    }
}

/*
 * Single-token incremental causal attention against head-major KV cache slices
 * of shape (num_heads, max_seq_len, head_dim). Appends new K and V at `cache_pos`
 * and normalizes `attn_scores[0..cache_pos]` in-place.
 */
void attention_kv_step(float *output, float *layer_key_cache, float *layer_value_cache,
                       float *attn_scores, const float *qkv,
                       int max_seq_len, int cache_pos, int channels, int num_heads) {
    if (max_seq_len <= 0 || cache_pos < 0 || cache_pos >= max_seq_len) return;
    if (channels <= 0 || num_heads <= 0) return;

    int    head_dim    = channels / num_heads;
    float  attn_scale  = 1.0f / sqrtf((float)head_dim);
    size_t head_stride = (size_t)max_seq_len * (size_t)head_dim;
    size_t head_bytes  = (size_t)head_dim * sizeof(float);
    size_t slot_offset = (size_t)cache_pos * (size_t)head_dim;

    for (int head_idx = 0; head_idx < num_heads; head_idx++) {
        size_t head_offset = (size_t)head_idx * (size_t)head_dim;
        const float *query     = qkv + (size_t)LLM_QKV_QUERY * (size_t)channels + head_offset;
        const float *new_key   = qkv + (size_t)LLM_QKV_KEY   * (size_t)channels + head_offset;
        const float *new_value = qkv + (size_t)LLM_QKV_VALUE * (size_t)channels + head_offset;

        float *key_head   = layer_key_cache + (size_t)head_idx * head_stride;
        float *value_head = layer_value_cache + (size_t)head_idx * head_stride;
        memcpy(key_head + slot_offset, new_key, head_bytes);
        memcpy(value_head + slot_offset, new_value, head_bytes);

        float *out_head = output + head_offset;
        kv_step_attend_head(out_head, attn_scores, key_head, value_head,
                            query, cache_pos, head_dim, attn_scale);
    }
}
