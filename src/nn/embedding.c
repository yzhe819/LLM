#include "layers.h"

/*
 * Layer 1: Token + Position Embedding
 *
 * Forward : output[b, t, :] = token_embedding[token_ids[b, t], :] + position_embedding[t, :]
 * Backward: accumulates (+=) grad_output into grad_token_embedding and grad_position_embedding
 * Shapes  : token_ids (batch_size, seq_len), token_embedding (padded_vocab_size, channels),
 *           position_embedding (max_seq_len, channels), output (batch_size, seq_len, channels)
 */

void embedding_forward(float *output, const int *token_ids,
                       const float *token_embedding, const float *position_embedding,
                       int batch_size, int seq_len, int channels) {
    if (!output || !token_ids || !token_embedding || !position_embedding) return;
    if (batch_size <= 0 || seq_len <= 0 || channels <= 0) return;

    size_t channel_stride = (size_t)channels;
    for (int batch_idx = 0; batch_idx < batch_size; batch_idx++) {
        for (int seq_pos = 0; seq_pos < seq_len; seq_pos++) {
            size_t token_offset = (size_t)batch_idx * (size_t)seq_len + (size_t)seq_pos;
            int    token_id     = token_ids[token_offset];
            if (token_id < 0) continue;

            float       *output_row   = output + token_offset * channel_stride;
            const float *token_row    = token_embedding + (size_t)token_id * channel_stride;
            const float *position_row = position_embedding + (size_t)seq_pos * channel_stride;

            for (int channel_idx = 0; channel_idx < channels; channel_idx++) {
                output_row[channel_idx] = token_row[channel_idx] + position_row[channel_idx];
            }
        }
    }
}

void embedding_backward(float *grad_token_embedding, float *grad_position_embedding,
                        const float *grad_output, const int *token_ids,
                        int batch_size, int seq_len, int channels) {
    if (!grad_token_embedding || !grad_position_embedding || !grad_output || !token_ids) return;
    if (batch_size <= 0 || seq_len <= 0 || channels <= 0) return;

    size_t channel_stride = (size_t)channels;
    for (int batch_idx = 0; batch_idx < batch_size; batch_idx++) {
        for (int seq_pos = 0; seq_pos < seq_len; seq_pos++) {
            size_t token_offset = (size_t)batch_idx * (size_t)seq_len + (size_t)seq_pos;
            int    token_id     = token_ids[token_offset];
            if (token_id < 0) continue;

            const float *grad_out_row = grad_output + token_offset * channel_stride;
            float       *grad_tok_row = grad_token_embedding + (size_t)token_id * channel_stride;
            float       *grad_pos_row = grad_position_embedding + (size_t)seq_pos * channel_stride;

            for (int channel_idx = 0; channel_idx < channels; channel_idx++) {
                float grad_val = grad_out_row[channel_idx];
                grad_tok_row[channel_idx] += grad_val;
                grad_pos_row[channel_idx] += grad_val;
            }
        }
    }
}
