#include "bpe.h"
#include "checkpoint.h"
#include "kv_cache.h"
#include "model.h"
#include "tokenizer.h"
#include "utils.h"

#include <stdlib.h>

/* C numerical parity runner invoked by tests/parity/test_gpt2_parity.py. */

enum {
    PARITY_ARG_MODEL       = 1,
    PARITY_ARG_TOKENIZER   = 2,
    PARITY_ARG_MERGES      = 3,
    PARITY_ARG_PROMPT      = 4,
    PARITY_ARG_LOGITS_OUT  = 5,
    PARITY_ARG_FIRST_TOKEN = 6,
    PARITY_MIN_TOKEN_COUNT = 2,
    PARITY_MAX_TOKEN_COUNT = 64,
    PARITY_MIN_ARGC        = PARITY_ARG_FIRST_TOKEN + PARITY_MIN_TOKEN_COUNT
};

static LlmStatus parse_cli_token_sequence(int argc, char **argv,
                                          int out_tokens[PARITY_MAX_TOKEN_COUNT],
                                          int *out_count) {
    if (argc < PARITY_MIN_ARGC) {
        return LLM_STATUS_ERROR;
    }
    int token_count = argc - PARITY_ARG_FIRST_TOKEN;
    if (token_count < PARITY_MIN_TOKEN_COUNT || token_count > PARITY_MAX_TOKEN_COUNT) {
        return LLM_STATUS_ERROR;
    }
    for (int idx = 0; idx < token_count; idx++) {
        if (llm_parse_int(argv[PARITY_ARG_FIRST_TOKEN + idx], &out_tokens[idx]) != LLM_STATUS_OK) {
            return LLM_STATUS_ERROR;
        }
    }
    *out_count = token_count;
    return LLM_STATUS_OK;
}

static LlmStatus emit_bpe_prompt_tokens(const BPEEncoder *encoder, const char *prompt) {
    int encoded_ids[PARITY_MAX_TOKEN_COUNT] = {0};
    int num_encoded = bpe_encode(encoder, prompt, encoded_ids, PARITY_MAX_TOKEN_COUNT);
    if (num_encoded < 0) {
        return LLM_STATUS_ERROR;
    }
    printf("BPE_TOKENS");
    for (int idx = 0; idx < num_encoded; idx++) {
        printf(" %d", encoded_ids[idx]);
    }
    printf("\n");
    return LLM_STATUS_OK;
}

static LlmStatus dump_forward_and_kv_logits(GPT2 *model, KVCache *cache,
                                            const int *token_sequence, int eval_seq_len,
                                            const char *logits_out_path) {
    const int *target_tokens = token_sequence + LLM_CAUSAL_TARGET_OFFSET;
    if (gpt2_forward(model, token_sequence, target_tokens,
                     LLM_INFER_BATCH_ONE, eval_seq_len) != LLM_STATUS_OK) {
        return LLM_STATUS_ERROR;
    }
    printf("LOSS %.8f\n", (double)model->mean_loss);

    FILE *logits_file = fopen(logits_out_path, "wb");
    if (!logits_file) {
        return LLM_STATUS_ERROR;
    }

    size_t vocab_size        = (size_t)model->config.vocab_size;
    size_t padded_vocab_size = (size_t)model->config.padded_vocab_size;
    for (int pos = 0; pos < eval_seq_len; pos++) {
        const float *logit_row = model->acts.logits + (size_t)pos * padded_vocab_size;
        if (fwrite(logit_row, sizeof(float), vocab_size, logits_file) != vocab_size) {
            fclose(logits_file);
            return LLM_STATUS_ERROR;
        }
    }

    if (kv_cache_init(cache, model->config) != LLM_STATUS_OK) {
        fclose(logits_file);
        return LLM_STATUS_ERROR;
    }
    for (int pos = 0; pos < eval_seq_len; pos++) {
        const float *step_logits = gpt2_forward_step(model, cache, token_sequence[pos], pos);
        if (!step_logits ||
            fwrite(step_logits, sizeof(float), vocab_size, logits_file) != vocab_size) {
            fclose(logits_file);
            return LLM_STATUS_ERROR;
        }
    }

    return (fclose(logits_file) == 0) ? LLM_STATUS_OK : LLM_STATUS_ERROR;
}

int main(int argc, char **argv) {
    int token_sequence[PARITY_MAX_TOKEN_COUNT] = {0};
    int token_count                            = 0;
    if (parse_cli_token_sequence(argc, argv, token_sequence, &token_count) != LLM_STATUS_OK) {
        return EXIT_FAILURE;
    }

    GPT2       model     = {0};
    Tokenizer  tokenizer = {0};
    BPEEncoder encoder   = {0};
    KVCache    cache     = {0};
    int        exit_code = EXIT_FAILURE;

    if (checkpoint_load_weights(&model, argv[PARITY_ARG_MODEL]) != LLM_STATUS_OK) {
        goto cleanup;
    }
    if (tokenizer_init(&tokenizer, argv[PARITY_ARG_TOKENIZER]) != LLM_STATUS_OK) {
        goto cleanup;
    }
    if (bpe_init(&encoder, &tokenizer, argv[PARITY_ARG_MERGES]) != LLM_STATUS_OK) {
        goto cleanup;
    }
    if (emit_bpe_prompt_tokens(&encoder, argv[PARITY_ARG_PROMPT]) != LLM_STATUS_OK) {
        goto cleanup;
    }

    int eval_seq_len = token_count - LLM_CAUSAL_TARGET_OFFSET;
    if (dump_forward_and_kv_logits(&model, &cache, token_sequence, eval_seq_len,
                                   argv[PARITY_ARG_LOGITS_OUT]) != LLM_STATUS_OK) {
        goto cleanup;
    }
    exit_code = EXIT_SUCCESS;

cleanup:
    kv_cache_free(&cache);
    bpe_free(&encoder);
    tokenizer_free(&tokenizer);
    gpt2_free(&model);
    return exit_code;
}
