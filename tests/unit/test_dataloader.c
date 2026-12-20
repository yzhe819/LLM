#include "unity.h"
#include "dataloader.h"
#include "utils.h"

#include <stdio.h>
#include <string.h>

/* Unit tests covering every function in src/data/dataloader.c */

static const char *SHARD_FILE = "build/test_dl_shard.bin";
static const char *RAW_FILE   = "build/test_dl_raw.bin";
static const char *BAD_FILE   = "build/test_dl_bad.bin";

static void write_shard(const char *path, int version, int claimed_n, int actual_n) {
    FILE *fp = FOPEN_CHECK(path, "wb");
    int32_t hdr[256];
    memset(hdr, 0, sizeof(hdr));
    hdr[0] = LLMC_DATA_MAGIC;
    hdr[1] = version;
    hdr[2] = claimed_n;
    FWRITE_CHECK(hdr, sizeof(int32_t), 256, fp);
    for (int i = 0; i < actual_n; i++) {
        uint16_t tok = (uint16_t)(100 + i);
        FWRITE_CHECK(&tok, sizeof(uint16_t), 1, fp);
    }
    fclose(fp);
}

void tearDown(void) {
    remove(SHARD_FILE);
    remove(RAW_FILE);
    remove(BAD_FILE);
}

static void test_dataloader_shard_batching_seek_reset_and_wrap(void) {
    /* 17 tokens -> with B=2, T=4 (batch_tokens=8), num_batches = (17-1)/8 = 2 */
    write_shard(SHARD_FILE, LLMC_DATA_VERSION, 17, 17);

    DataLoader dl;
    TEST_ASSERT_EQUAL_INT(0, dataloader_init(&dl, SHARD_FILE, 2, 4));
    TEST_ASSERT_EQUAL_SIZE_T(17, dl.num_tokens);
    TEST_ASSERT_EQUAL_SIZE_T(2,  dl.num_batches);
    TEST_ASSERT_EQUAL_SIZE_T(0,  dl.current_pos);

    /* Batch 0: inputs 100..107, targets 101..108 */
    dataloader_next_batch(&dl);
    for (int i = 0; i < 8; i++) {
        TEST_ASSERT_EQUAL_INT(100 + i, dl.inputs[i]);
        TEST_ASSERT_EQUAL_INT(101 + i, dl.targets[i]);
    }
    TEST_ASSERT_EQUAL_SIZE_T(8, dl.current_pos);

    /* Batch 1: inputs 108..115, targets 109..116, then wraps current_pos to 0 */
    dataloader_next_batch(&dl);
    TEST_ASSERT_EQUAL_INT(108, dl.inputs[0]);
    TEST_ASSERT_EQUAL_INT(116, dl.targets[7]);
    TEST_ASSERT_EQUAL_SIZE_T(0, dl.current_pos);

    /* Seek to exact mid-stream cursor (pos = 5) */
    dataloader_seek(&dl, 5);
    TEST_ASSERT_EQUAL_SIZE_T(5, dl.current_pos);
    dataloader_next_batch(&dl);
    TEST_ASSERT_EQUAL_INT(105, dl.inputs[0]);
    TEST_ASSERT_EQUAL_INT(106, dl.targets[0]);

    /* Out-of-bounds seek safely clamps to 0 */
    dataloader_seek(&dl, 9999);
    TEST_ASSERT_EQUAL_SIZE_T(0, dl.current_pos);

    /* Reset returns to 0 */
    dataloader_next_batch(&dl);
    dataloader_reset(&dl);
    TEST_ASSERT_EQUAL_SIZE_T(0, dl.current_pos);

    dataloader_free(&dl);
    dataloader_free(NULL);
}

static void test_dataloader_raw_uint16_fallback(void) {
    /* Legacy raw uint16 file with no 1024-byte header */
    FILE *fp = FOPEN_CHECK(RAW_FILE, "wb");
    for (uint16_t i = 0; i < 20; i++) {
        FWRITE_CHECK(&i, sizeof(uint16_t), 1, fp);
    }
    fclose(fp);

    DataLoader dl;
    TEST_ASSERT_EQUAL_INT(0, dataloader_init(&dl, RAW_FILE, 2, 4));
    TEST_ASSERT_EQUAL_SIZE_T(0,  dl.data_offset);
    TEST_ASSERT_EQUAL_SIZE_T(20, dl.num_tokens);
    dataloader_next_batch(&dl);
    TEST_ASSERT_EQUAL_INT(0, dl.inputs[0]);
    TEST_ASSERT_EQUAL_INT(1, dl.targets[0]);
    dataloader_free(&dl);
}

static void test_dataloader_error_handling(void) {
    DataLoader dl;
    /* Invalid args & missing file */
    TEST_ASSERT_EQUAL_INT(-1, dataloader_init(&dl, NULL, 2, 4));
    TEST_ASSERT_EQUAL_INT(-1, dataloader_init(&dl, SHARD_FILE, 0, 4));
    TEST_ASSERT_EQUAL_INT(-1, dataloader_init(&dl, "build/no_such_shard.bin", 2, 4));

    /* Empty file */
    FILE *empty = FOPEN_CHECK(BAD_FILE, "wb");
    fclose(empty);
    TEST_ASSERT_EQUAL_INT(-1, dataloader_init(&dl, BAD_FILE, 2, 4));

    /* Unsupported version */
    write_shard(BAD_FILE, 99, 20, 20);
    TEST_ASSERT_EQUAL_INT(-1, dataloader_init(&dl, BAD_FILE, 2, 4));

    /* Truncated shard (header claims 100 tokens, file only has 10) */
    write_shard(BAD_FILE, LLMC_DATA_VERSION, 100, 10);
    TEST_ASSERT_EQUAL_INT(-1, dataloader_init(&dl, BAD_FILE, 2, 4));

    /* Too few tokens for B*T + 1 */
    write_shard(BAD_FILE, LLMC_DATA_VERSION, 4, 4);
    TEST_ASSERT_EQUAL_INT(-1, dataloader_init(&dl, BAD_FILE, 2, 4));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_dataloader_shard_batching_seek_reset_and_wrap);
    RUN_TEST(test_dataloader_raw_uint16_fallback);
    RUN_TEST(test_dataloader_error_handling);
    return UNITY_END();
}
