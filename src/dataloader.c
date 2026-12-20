#define _POSIX_C_SOURCE 200809L

#include "dataloader.h"
#include "utils.h"

#include <stdlib.h>
#include <string.h>

/*
 * Streaming Binary Token DataLoader (karpathy/llm.c v1 shards + raw uint16 fallback)
 */

int dataloader_init(DataLoader *loader, const char *filepath, int B, int T) {
    memset(loader, 0, sizeof(DataLoader));
    if (!filepath || B <= 0 || T <= 0) {
        fprintf(stderr, "[ERROR] Invalid DataLoader arguments.\n");
        return -1;
    }

    FILE *fp = fopen(filepath, "rb");
    if (!fp) {
        fprintf(stderr, "[ERROR] Could not open dataset file '%s'.\n", filepath);
        return -1;
    }

    if (fseeko(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return -1;
    }
    off_t file_bytes_signed = ftello(fp);
    if (file_bytes_signed <= 0) {
        fprintf(stderr, "[ERROR] Dataset file '%s' is empty.\n", filepath);
        fclose(fp);
        return -1;
    }
    size_t file_bytes = (size_t)file_bytes_signed;
    if (fseeko(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return -1;
    }

    /* Default to raw uint16 stream unless a valid llm.c shard header is present */
    size_t data_offset = 0;
    size_t num_tokens  = file_bytes / sizeof(uint16_t);

    if (file_bytes >= LLM_HEADER_INTS * sizeof(int32_t)) {
        int32_t header[LLM_HEADER_INTS];
        if (fread(header, sizeof(int32_t), LLM_HEADER_INTS, fp) == LLM_HEADER_INTS &&
            header[HDR_MAGIC] == LLMC_DATA_MAGIC) {
            if (header[HDR_VERSION] != LLMC_DATA_VERSION) {
                fprintf(stderr, "[ERROR] Unsupported dataset version %d in '%s' (expected %d).\n",
                        header[HDR_VERSION], filepath, LLMC_DATA_VERSION);
                fclose(fp);
                return -1;
            }
            if (header[HDR_DATA_NUM_TOKENS] <= 0) {
                fprintf(stderr, "[ERROR] Invalid token count %d in '%s'.\n",
                        header[HDR_DATA_NUM_TOKENS], filepath);
                fclose(fp);
                return -1;
            }
            data_offset = LLM_HEADER_INTS * sizeof(int32_t);
            num_tokens  = (size_t)header[HDR_DATA_NUM_TOKENS];
            size_t avail = (file_bytes - data_offset) / sizeof(uint16_t);
            if (num_tokens > avail) {
                fprintf(stderr, "[ERROR] Dataset '%s' truncated (%zu claimed, %zu available).\n",
                        filepath, num_tokens, avail);
                fclose(fp);
                return -1;
            }
        }
    }

    size_t batch_tokens = (size_t)B * (size_t)T;
    if (num_tokens < batch_tokens + 1) {
        fprintf(stderr, "[ERROR] Dataset '%s' has %zu tokens, need at least B*T + 1 = %zu.\n",
                filepath, num_tokens, batch_tokens + 1);
        fclose(fp);
        return -1;
    }

    loader->file = fp;
    snprintf(loader->filepath, sizeof(loader->filepath), "%s", filepath);
    loader->batch_size  = B;
    loader->seq_len     = T;
    loader->data_offset = data_offset;
    loader->num_tokens  = num_tokens;
    loader->num_batches = (num_tokens - 1) / batch_tokens;
    loader->inputs      = (int *)MALLOC_CHECK(batch_tokens * sizeof(int));
    loader->targets     = (int *)MALLOC_CHECK(batch_tokens * sizeof(int));
    loader->read_buf    = (uint16_t *)MALLOC_CHECK((batch_tokens + 1) * sizeof(uint16_t));

    dataloader_reset(loader);
    return 0;
}

void dataloader_reset(DataLoader *loader) {
    dataloader_seek(loader, 0);
}

void dataloader_seek(DataLoader *loader, size_t token_pos) {
    size_t batch_tokens = (size_t)loader->batch_size * (size_t)loader->seq_len;
    if (token_pos + batch_tokens + 1 > loader->num_tokens) {
        token_pos = 0;
    }
    loader->current_pos = token_pos;
    FSEEK_CHECK(loader->file, (off_t)(loader->data_offset + token_pos * sizeof(uint16_t)), SEEK_SET);
}

void dataloader_next_batch(DataLoader *loader) {
    size_t batch_tokens = (size_t)loader->batch_size * (size_t)loader->seq_len;

    /* Single seek: wraps to 0 automatically if fewer than B*T + 1 tokens remain */
    dataloader_seek(loader, loader->current_pos);
    FREAD_CHECK(loader->read_buf, sizeof(uint16_t), batch_tokens + 1, loader->file);

    for (size_t i = 0; i < batch_tokens; i++) {
        loader->inputs[i]  = (int)loader->read_buf[i];
        loader->targets[i] = (int)loader->read_buf[i + 1];
    }

    loader->current_pos += batch_tokens;
    if (loader->current_pos + batch_tokens + 1 > loader->num_tokens) {
        loader->current_pos = 0;
    }
}

void dataloader_free(DataLoader *loader) {
    if (!loader) return;
    if (loader->file) fclose(loader->file);
    free(loader->inputs);
    free(loader->targets);
    free(loader->read_buf);
    memset(loader, 0, sizeof(DataLoader));
}
