#include "dataloader.h"
#include "utils.h"

#include <stdlib.h>
#include <string.h>

/*
 * Streaming Binary Token DataLoader
 *
 * Reads karpathy/llm.c token shards (magic 20240520, version 1, uint16 tokens)
 * and yields contiguous (inputs, targets) batches where targets[i] = inputs[i+1].
 * Supports exact cursor seek/save so resuming an interrupted run continues
 * right where it left off.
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

    /* Determine total file size */
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return -1;
    }
    long file_bytes_signed = ftell(fp);
    if (file_bytes_signed <= 0) {
        fprintf(stderr, "[ERROR] Dataset file '%s' is empty.\n", filepath);
        fclose(fp);
        return -1;
    }
    size_t file_bytes = (size_t)file_bytes_signed;
    fseek(fp, 0, SEEK_SET);

    /* Detect llm.c shard header (256 x int32 = 1024 bytes) vs raw uint16 stream */
    size_t data_offset = 0;
    size_t num_tokens = 0;

    if (file_bytes >= 256 * sizeof(int32_t)) {
        int32_t header[256];
        if (fread(header, sizeof(int32_t), 256, fp) == 256 && header[0] == LLMC_DATA_MAGIC) {
            if (header[1] != LLMC_DATA_VERSION) {
                fprintf(stderr, "[ERROR] Unsupported dataset version %d in '%s' (expected %d).\n",
                        header[1], filepath, LLMC_DATA_VERSION);
                fclose(fp);
                return -1;
            }
            data_offset = 256 * sizeof(int32_t);
            num_tokens = (size_t)header[2];
            size_t available_tokens = (file_bytes - data_offset) / sizeof(uint16_t);
            if (num_tokens > available_tokens) {
                fprintf(stderr, "[ERROR] Dataset '%s' truncated (header claims %zu tokens, file has %zu).\n",
                        filepath, num_tokens, available_tokens);
                fclose(fp);
                return -1;
            }
        } else {
            /* Fallback: treat entire file as raw uint16 token IDs */
            data_offset = 0;
            num_tokens = file_bytes / sizeof(uint16_t);
        }
    } else {
        data_offset = 0;
        num_tokens = file_bytes / sizeof(uint16_t);
    }

    size_t batch_tokens = (size_t)B * (size_t)T;
    if (num_tokens < batch_tokens + 1) {
        fprintf(stderr, "[ERROR] Dataset '%s' has only %zu tokens, need at least B*T + 1 = %zu.\n",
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
    loader->current_pos = 0;
    loader->num_batches = (num_tokens - 1) / batch_tokens;

    loader->inputs   = (int *)MALLOC_CHECK(batch_tokens * sizeof(int));
    loader->targets  = (int *)MALLOC_CHECK(batch_tokens * sizeof(int));
    loader->read_buf = (uint16_t *)MALLOC_CHECK((batch_tokens + 1) * sizeof(uint16_t));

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
    size_t byte_pos = loader->data_offset + token_pos * sizeof(uint16_t);
    FSEEK_CHECK(loader->file, (long)byte_pos, SEEK_SET);
}

void dataloader_next_batch(DataLoader *loader) {
    size_t batch_tokens = (size_t)loader->batch_size * (size_t)loader->seq_len;

    /* Wrap back to start of epoch if fewer than B*T + 1 tokens remain */
    if (loader->current_pos + batch_tokens + 1 > loader->num_tokens) {
        dataloader_reset(loader);
    }

    /* Seek explicitly to current_pos so the last target becomes next batch's first input */
    size_t byte_pos = loader->data_offset + loader->current_pos * sizeof(uint16_t);
    FSEEK_CHECK(loader->file, (long)byte_pos, SEEK_SET);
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
    if (loader->file) {
        fclose(loader->file);
    }
    free(loader->inputs);
    free(loader->targets);
    free(loader->read_buf);
    memset(loader, 0, sizeof(DataLoader));
}
