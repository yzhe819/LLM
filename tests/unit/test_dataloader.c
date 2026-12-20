#include "unity.h"
#include "test_helpers.h"
#include "dataloader.h"

static const char *SHARD_FILE = "build/test_dl_shard.bin";
static const char *MULTI_A    = "build/test_dl_multi_00.bin";
static const char *MULTI_B    = "build/test_dl_multi_01.bin";
static const char *MULTI_GLOB = "build/test_dl_multi_*.bin";
static const char *RAW_FILE   = "build/test_dl_raw.bin";
static const char *BAD_FILE   = "build/test_dl_bad.bin";

void tearDown(void) {
    remove(SHARD_FILE);
    remove(MULTI_A);
    remove(MULTI_B);
    remove(RAW_FILE);
    remove(BAD_FILE);
}

static void test_dataloader_shard_batching_seek_reset_and_wrap(void) {
    test_write_dataset(SHARD_FILE, LLMC_DATA_VERSION, 17, 17, 100, 0);

    DataLoader dl;
    TEST_ASSERT_EQUAL_INT(0, dataloader_init(&dl, SHARD_FILE, 2, 4));
    TEST_ASSERT_EQUAL_SIZE_T(17, dl.num_tokens);
    TEST_ASSERT_EQUAL_SIZE_T(2,  dl.num_batches);

    dataloader_next_batch(&dl);
    for (int i = 0; i < 8; i++) {
        TEST_ASSERT_EQUAL_INT(100 + i, dl.inputs[i]);
        TEST_ASSERT_EQUAL_INT(101 + i, dl.targets[i]);
    }

    dataloader_next_batch(&dl);
    TEST_ASSERT_EQUAL_INT(108, dl.inputs[0]);
    TEST_ASSERT_EQUAL_SIZE_T(0, dl.current_pos);

    dataloader_seek(&dl, 5);
    dataloader_next_batch(&dl);
    TEST_ASSERT_EQUAL_INT(105, dl.inputs[0]);

    dataloader_seek(&dl, 9999);
    TEST_ASSERT_EQUAL_SIZE_T(0, dl.current_pos);

    dataloader_next_batch(&dl);
    dataloader_reset(&dl);
    TEST_ASSERT_EQUAL_SIZE_T(0, dl.current_pos);

    dataloader_free(&dl);
    dataloader_free(NULL);
}

static void test_dataloader_multi_shard_glob_and_shuffle_resume(void) {
    test_write_dataset(MULTI_A, LLMC_DATA_VERSION, 17, 17, 100, 0);
    test_write_dataset(MULTI_B, LLMC_DATA_VERSION, 17, 17, 200, 0);

    DataLoader dl;
    DataLoader resumed;
    TEST_ASSERT_EQUAL_INT(0, dataloader_init(&dl, MULTI_GLOB, 2, 4));
    TEST_ASSERT_EQUAL_SIZE_T(2, dl.num_shards);
    TEST_ASSERT_EQUAL_SIZE_T(4, dl.num_batches);

    const int expected[5] = {100, 108, 200, 208, 100};
    for (int s = 0; s < 5; s++) {
        dataloader_next_batch(&dl);
        TEST_ASSERT_EQUAL_INT(expected[s], dl.inputs[0]);
    }

    dataloader_reset(&dl);
    dataloader_set_shuffle(&dl, 1, 1337ULL);

    int    seen[4]   = {0};
    int    seq[6];
    size_t saved_pos = 0;
    for (int s = 0; s < 6; s++) {
        if (s == 3) {
            saved_pos = dl.current_pos;
        }
        dataloader_next_batch(&dl);
        seq[s] = dl.inputs[0];
        if (s < 4) {
            int bucket = (seq[s] == 100) ? 0
                       : (seq[s] == 108) ? 1
                       : (seq[s] == 200) ? 2 : 3;
            seen[bucket]++;
        }
    }
    for (int b = 0; b < 4; b++) {
        TEST_ASSERT_EQUAL_INT(1, seen[b]);
    }

    TEST_ASSERT_EQUAL_INT(0, dataloader_init(&resumed, MULTI_GLOB, 2, 4));
    dataloader_set_shuffle(&resumed, 1, 1337ULL);
    dataloader_seek(&resumed, saved_pos);
    for (int s = 3; s < 6; s++) {
        dataloader_next_batch(&resumed);
        TEST_ASSERT_EQUAL_INT(seq[s], resumed.inputs[0]);
    }

    dataloader_set_shuffle(&resumed, 0, 0);
    dataloader_reset(&resumed);
    dataloader_next_batch(&resumed);
    TEST_ASSERT_EQUAL_INT(100, resumed.inputs[0]);

    dataloader_free(&resumed);
    dataloader_free(&dl);
}

static void test_dataloader_raw_and_error_handling(void) {
    FILE *fp = FOPEN_CHECK(RAW_FILE, "wb");
    for (uint16_t i = 0; i < 20; i++) {
        FWRITE_CHECK(&i, sizeof(uint16_t), 1, fp);
    }
    fclose(fp);

    DataLoader dl;
    TEST_ASSERT_EQUAL_INT(0, dataloader_init(&dl, RAW_FILE, 2, 4));
    dataloader_next_batch(&dl);
    TEST_ASSERT_EQUAL_INT(0, dl.inputs[0]);
    TEST_ASSERT_EQUAL_INT(1, dl.targets[0]);
    dataloader_free(&dl);

    TEST_ASSERT_EQUAL_INT(-1, dataloader_init(NULL, SHARD_FILE, 2, 4));
    TEST_ASSERT_EQUAL_INT(-1, dataloader_init(&dl, NULL, 2, 4));
    TEST_ASSERT_EQUAL_INT(-1, dataloader_init(&dl, SHARD_FILE, LLM_MAX_ALLOWED_BATCH + 1, 4));
    TEST_ASSERT_EQUAL_INT(-1, dataloader_init(&dl, SHARD_FILE, 65536, 65536)); /* B*T > INT_MAX */
    dataloader_next_batch(NULL);
    TEST_ASSERT_EQUAL_INT(-1, dataloader_init(&dl, "build/no_such_shard.bin", 2, 4));

    fp = FOPEN_CHECK(BAD_FILE, "wb");
    fclose(fp);
    TEST_ASSERT_EQUAL_INT(-1, dataloader_init(&dl, BAD_FILE, 2, 4));

    test_write_dataset(BAD_FILE, 99, 20, 20, 0, 0);
    TEST_ASSERT_EQUAL_INT(-1, dataloader_init(&dl, BAD_FILE, 2, 4));

    test_write_dataset(BAD_FILE, LLMC_DATA_VERSION, 100, 10, 0, 0);
    TEST_ASSERT_EQUAL_INT(-1, dataloader_init(&dl, BAD_FILE, 2, 4));

    test_write_dataset(BAD_FILE, LLMC_DATA_VERSION, 4, 4, 0, 0);
    TEST_ASSERT_EQUAL_INT(-1, dataloader_init(&dl, BAD_FILE, 2, 4));
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_dataloader_shard_batching_seek_reset_and_wrap);
    RUN_TEST(test_dataloader_multi_shard_glob_and_shuffle_resume);
    RUN_TEST(test_dataloader_raw_and_error_handling);
    return UNITY_END();
}
