#include "unity.h"
#include "dataloader.h"
#include "utils.h"

#include <stdio.h>
#include <string.h>

/* Unit tests covering every function in src/data/dataloader.c */

static const char *SHARD_FILE  = "build/test_dl_shard.bin";
static const char *MULTI_A     = "build/test_dl_multi_00.bin";
static const char *MULTI_B     = "build/test_dl_multi_01.bin";
static const char *MULTI_GLOB  = "build/test_dl_multi_*.bin";
static const char *RAW_FILE    = "build/test_dl_raw.bin";
static const char *BAD_FILE    = "build/test_dl_bad.bin";

static void write_shard_offset(const char *path, int version, int claimed_n,
                               int actual_n, int base_tok) {
    FILE *fp = FOPEN_CHECK(path, "wb");
    int32_t hdr[256];
    memset(hdr, 0, sizeof(hdr));
    hdr[0] = LLMC_DATA_MAGIC;
    hdr[1] = version;
    hdr[2] = claimed_n;
    FWRITE_CHECK(hdr, sizeof(int32_t), 256, fp);
    for (int i = 0; i < actual_n; i++) {
        uint16_t tok = (uint16_t)(base_tok + i);
        FWRITE_CHECK(&tok, sizeof(uint16_t), 1, fp);
    }
    fclose(fp);
}

void tearDown(void) {
    remove(SHARD_FILE);
    remove(MULTI_A);
    remove(MULTI_B);
    remove(RAW_FILE);
    remove(BAD_FILE);
}

static void test_dataloader_shard_batching_seek_reset_and_wrap(void) {
    /* 17 tokens -> with B=2, T=4 (batch_tokens=8), num_batches = (17-1)/8 = 2 */
    write_shard_offset(SHARD_FILE, LLMC_DATA_VERSION, 17, 17, 100);

    DataLoader dl;
    TEST_ASSERT_EQUAL_INT(0, dataloader_init(&dl, SHARD_FILE, 2, 4));
    TEST_ASSERT_EQUAL_SIZE_T(1,  dl.num_shards);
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

static void test_dataloader_multi_shard_glob_and_shuffle_resume(void) {
    /* Two shards: shard A (tokens 100..116 -> 2 batches), shard B (tokens 200..216 -> 2 batches) */
    write_shard_offset(MULTI_A, LLMC_DATA_VERSION, 17, 17, 100);
    write_shard_offset(MULTI_B, LLMC_DATA_VERSION, 17, 17, 200);

    DataLoader dl;
    TEST_ASSERT_EQUAL_INT(0, dataloader_init(&dl, MULTI_GLOB, 2, 4));
    TEST_ASSERT_EQUAL_SIZE_T(2,  dl.num_shards);
    TEST_ASSERT_EQUAL_SIZE_T(34, dl.num_tokens);
    TEST_ASSERT_EQUAL_SIZE_T(4,  dl.num_batches);

    /* Sequential traversal across both shards then wrap to shard 0 */
    int expected_first[5] = {100, 108, 200, 208, 100};
    for (int step = 0; step < 5; step++) {
        dataloader_next_batch(&dl);
        TEST_ASSERT_EQUAL_INT(expected_first[step], dl.inputs[0]);
    }

    /* Enable deterministic shuffling and record 6 batches (1.5 epochs) */
    dataloader_reset(&dl);
    dataloader_set_shuffle(&dl, 1, 1337ULL);
    int seen_epoch0[4] = {0, 0, 0, 0};
    int seq_first[6];
    size_t saved_pos = 0;

    for (int step = 0; step < 6; step++) {
        if (step == 3) saved_pos = dl.current_pos;
        dataloader_next_batch(&dl);
        seq_first[step] = dl.inputs[0];
        if (step < 4) {
            int bid = (dl.inputs[0] == 100) ? 0
                    : (dl.inputs[0] == 108) ? 1
                    : (dl.inputs[0] == 200) ? 2 : 3;
            seen_epoch0[bid]++;
        }
    }
    /* Every batch in epoch 0 must appear exactly once */
    for (int b = 0; b < 4; b++) TEST_ASSERT_EQUAL_INT(1, seen_epoch0[b]);

    /* Fresh loader resumed from saved_pos must reproduce steps 3..5 bit-for-bit */
    DataLoader resumed;
    TEST_ASSERT_EQUAL_INT(0, dataloader_init(&resumed, MULTI_GLOB, 2, 4));
    dataloader_set_shuffle(&resumed, 1, 1337ULL);
    dataloader_seek(&resumed, saved_pos);
    for (int step = 3; step < 6; step++) {
        dataloader_next_batch(&resumed);
        TEST_ASSERT_EQUAL_INT(seq_first[step], resumed.inputs[0]);
    }

    /* Disabling shuffle restores sequential mode cleanly */
    dataloader_set_shuffle(&resumed, 0, 0);
    dataloader_reset(&resumed);
    dataloader_next_batch(&resumed);
    TEST_ASSERT_EQUAL_INT(100, resumed.inputs[0]);

    dataloader_free(&resumed);
    dataloader_free(&dl);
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
    write_shard_offset(BAD_FILE, 99, 20, 20, 0);
    TEST_ASSERT_EQUAL_INT(-1, dataloader_init(&dl, BAD_FILE, 2, 4));

    /* Truncated shard (header claims 100 tokens, file only has 10) */
    write_shard_offset(BAD_FILE, LLMC_DATA_VERSION, 100, 10, 0);
    TEST_ASSERT_EQUAL_INT(-1, dataloader_init(&dl, BAD_FILE, 2, 4));

    /* Too few tokens for B*T + 1 */
    write_shard_offset(BAD_FILE, LLMC_DATA_VERSION, 4, 4, 0);
    TEST_ASSERT_EQUAL_INT(-1, dataloader_init(&dl, BAD_FILE, 2, 4));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_dataloader_shard_batching_seek_reset_and_wrap);
    RUN_TEST(test_dataloader_multi_shard_glob_and_shuffle_resume);
    RUN_TEST(test_dataloader_raw_uint16_fallback);
    RUN_TEST(test_dataloader_error_handling);
    return UNITY_END();
}
