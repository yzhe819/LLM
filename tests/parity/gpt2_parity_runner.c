#include "bpe.h"
#include "checkpoint.h"
#include "kv_cache.h"
#include "model.h"
#include "tokenizer.h"
#include "utils.h"

#include <stdlib.h>

/* C parity runner invoked by tests/parity/test_gpt2_parity.py. */

int main(int argc, char **argv) {
    if (argc < 8) return EXIT_FAILURE;

    int seq_len = argc - 6;
    if (seq_len < 2 || seq_len > 64) return EXIT_FAILURE;

    int tokens[64];
    for (int i = 0; i < seq_len; i++) {
        if (llm_parse_int(argv[6 + i], &tokens[i]) != 0) {
            return EXIT_FAILURE;
        }
    }

    GPT2       model = {0};
    Tokenizer  tok   = {0};
    BPEEncoder bpe   = {0};
    KVCache    cache = {0};
    FILE      *fp    = NULL;
    int        rc    = EXIT_FAILURE;

    if (checkpoint_load_weights(&model, argv[1]) != 0) goto cleanup;
    if (tokenizer_init(&tok, argv[2]) != 0) goto cleanup;
    if (bpe_init(&bpe, &tok, argv[3]) != 0) goto cleanup;

    /* 1. Emit pure-C BPE tokenization of the prompt. */
    int encoded[64];
    int num_encoded = bpe_encode(&bpe, argv[4], encoded, 64);
    printf("BPE_TOKENS");
    for (int i = 0; i < num_encoded; i++) {
        printf(" %d", encoded[i]);
    }
    printf("\n");

    /* 2. Run full-sequence forward pass and emit mean loss + logits. */
    int T  = seq_len - 1;
    int V  = model.config.vocab_size;
    int Vp = model.config.padded_vocab_size;
    if (gpt2_forward(&model, tokens, tokens + 1, 1, T) != 0) goto cleanup;
    printf("LOSS %.8f\n", model.mean_loss);

    fp = fopen(argv[5], "wb");
    if (!fp) goto cleanup;

    for (int t = 0; t < T; t++) {
        const float *row = model.acts.logits + (size_t)t * (size_t)Vp;
        if (fwrite(row, sizeof(float), (size_t)V, fp) != (size_t)V) goto cleanup;
    }

    /* 3. Run token-by-token KV-cached forward pass and append its logits. */
    if (kv_cache_init(&cache, model.config) != 0) goto cleanup;
    for (int t = 0; t < T; t++) {
        const float *logits = gpt2_forward_step(&model, &cache, tokens[t], t);
        if (!logits || fwrite(logits, sizeof(float), (size_t)V, fp) != (size_t)V) {
            goto cleanup;
        }
    }

    rc = EXIT_SUCCESS;

cleanup:
    if (fp) fclose(fp);
    kv_cache_free(&cache);
    bpe_free(&bpe);
    tokenizer_free(&tok);
    gpt2_free(&model);
    return rc;
}
