#include "bpe.h"
#include "checkpoint.h"
#include "kv_cache.h"
#include "model.h"
#include "tokenizer.h"

#include <stdio.h>
#include <stdlib.h>

/*
 * Lightweight C Parity Harness for tests/test_numerical_parity.py.
 *
 * Usage:
 *   parity_check <model.bin> <tokenizer.bin> <merges.txt> <prompt> <out_logits.bin> <tok0> <tok1> ...
 *
 * Outputs:
 *   - stdout line 1: BPE_TOKENS <id0> <id1> ...
 *   - stdout line 2: LOSS <mean_loss>
 *   - <out_logits.bin>: [T * V float32 full logits][T * V float32 kv_cache logits]
 */

int main(int argc, char **argv) {
    if (argc < 8) {
        fprintf(stderr, "Usage: %s <model.bin> <tok.bin> <merges.txt> <prompt> <out.bin> <t0> <t1> ...\n",
                argv[0]);
        return EXIT_FAILURE;
    }

    const char *model_path  = argv[1];
    const char *tok_path    = argv[2];
    const char *merges_path = argv[3];
    const char *prompt      = argv[4];
    const char *out_path    = argv[5];

    int seq_len = argc - 6;
    if (seq_len < 2 || seq_len > 64) return EXIT_FAILURE;

    int tokens[64];
    for (int i = 0; i < seq_len; i++) tokens[i] = atoi(argv[6 + i]);

    GPT2 model;
    if (checkpoint_load_weights(&model, model_path) != 0) return EXIT_FAILURE;

    Tokenizer tok;
    if (tokenizer_init(&tok, tok_path) != 0) return EXIT_FAILURE;

    BPEEncoder bpe;
    if (bpe_init(&bpe, &tok, merges_path) != 0) return EXIT_FAILURE;

    int encoded[64];
    int n_enc = bpe_encode(&bpe, prompt, encoded, 64);
    printf("BPE_TOKENS");
    for (int i = 0; i < n_enc; i++) printf(" %d", encoded[i]);
    printf("\n");

    int T = seq_len - 1;
    int V = model.config.vocab_size;
    int Vp = model.config.padded_vocab_size;

    if (gpt2_forward(&model, tokens, tokens + 1, 1, T) != 0) return EXIT_FAILURE;
    printf("LOSS %.8f\n", model.mean_loss);

    FILE *fp = fopen(out_path, "wb");
    if (!fp) return EXIT_FAILURE;

    /* Dump full-forward logits [T x V] */
    for (int t = 0; t < T; t++) {
        fwrite(model.acts.logits + (size_t)t * (size_t)Vp, sizeof(float), (size_t)V, fp);
    }

    /* Dump incremental KV-cache logits [T x V] */
    KVCache cache;
    if (kv_cache_init(&cache, model.config) != 0) return EXIT_FAILURE;
    for (int t = 0; t < T; t++) {
        const float *step_logits = gpt2_forward_step(&model, &cache, tokens[t], t);
        if (!step_logits) return EXIT_FAILURE;
        fwrite(step_logits, sizeof(float), (size_t)V, fp);
    }
    fclose(fp);

    kv_cache_free(&cache);
    bpe_free(&bpe);
    tokenizer_free(&tok);
    gpt2_free(&model);
    return EXIT_SUCCESS;
}
