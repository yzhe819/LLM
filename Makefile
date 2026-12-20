CC      ?= cc
BASE_FLAGS := -std=c11 -Wall -Wextra -Werror -Iinclude
LDFLAGS    := -lm

# Automatically enable Apple Accelerate BLAS on macOS unless USE_ACCELERATE=0
UNAME_S := $(shell uname -s)
USE_ACCELERATE ?= $(if $(filter Darwin,$(UNAME_S)),1,0)
USE_THREADS    ?= 1

ifeq ($(USE_ACCELERATE),1)
    BASE_FLAGS += -DUSE_ACCELERATE
    LDFLAGS    += -framework Accelerate
endif

ifeq ($(USE_THREADS),1)
    BASE_FLAGS += -DUSE_THREADS -pthread
    LDFLAGS    += -pthread
endif

CFLAGS      := $(BASE_FLAGS) -O3
TEST_CFLAGS := $(CFLAGS) -Itests/unity
COV_CFLAGS  := $(BASE_FLAGS) -O0 -g -Itests/unity -fprofile-instr-generate -fcoverage-mapping
# On macOS, default to UBSan + macOS GuardEdges/MallocScribble (use `make asan` for full ASan)
SAN_FLAGS   ?= $(if $(filter Darwin,$(UNAME_S)),-fsanitize=undefined -fno-sanitize-recover=all,-fsanitize=address,undefined -fno-sanitize-recover=all)
SAN_ENV     := $(if $(filter Darwin,$(UNAME_S)),MallocScribble=1 MallocGuardEdges=1,)
SAN_CFLAGS  := $(BASE_FLAGS) -O1 -g -Itests/unity $(SAN_FLAGS) -fno-omit-frame-pointer
SAN_LDFLAGS := $(LDFLAGS) $(SAN_FLAGS)

CORE_SRCS := \
    src/config.c src/utils.c src/tensor.c src/kv_cache.c src/bpe.c \
    src/layer_embedding.c src/layer_layernorm.c src/layer_matmul.c \
    src/layer_attention.c src/layer_gelu.c src/layer_residual.c src/layer_loss.c \
    src/model.c src/optimizer.c src/dataloader.c src/tokenizer.c \
    src/sampler.c src/checkpoint.c src/signal_handler.c src/cli.c

UNITY_TESTS := \
    test_config test_utils test_tensor test_kv_cache test_bpe \
    test_layer_embedding test_layer_layernorm test_layer_matmul \
    test_layer_attention test_layer_gelu test_layer_residual test_layer_loss \
    test_model test_optimizer test_dataloader test_tokenizer \
    test_sampler test_checkpoint test_signal_handler test_cli test_integration

BUILD_DIR    := build
TEST_DIR     := $(BUILD_DIR)/tests
COV_DIR      := $(BUILD_DIR)/cov
SAN_DIR      := $(BUILD_DIR)/san
CORE_OBJS    := $(patsubst src/%.c,$(BUILD_DIR)/%.o,$(CORE_SRCS))
MAIN_OBJ     := $(BUILD_DIR)/main.o
MAIN_LIB_OBJ := $(BUILD_DIR)/main_lib.o
UNITY_OBJ    := $(BUILD_DIR)/unity.o
TEST_BINS    := $(addprefix $(TEST_DIR)/,$(UNITY_TESTS)) $(TEST_DIR)/test_main
PARITY_BIN   := $(TEST_DIR)/parity_check
TARGET       := llm

.PHONY: all pure test test-c test-py test-parity sanitize asan coverage clean

all: $(TARGET)

pure:
	$(MAKE) clean
	$(MAKE) USE_ACCELERATE=0 USE_THREADS=0 all

$(BUILD_DIR) $(TEST_DIR) $(COV_DIR) $(SAN_DIR):
	@mkdir -p $@

$(BUILD_DIR)/%.o: src/%.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(MAIN_LIB_OBJ): src/main.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -DLLM_NO_MAIN -c $< -o $@

$(UNITY_OBJ): tests/unity/unity.c tests/unity/unity.h | $(BUILD_DIR)
	$(CC) $(TEST_CFLAGS) -c tests/unity/unity.c -o $@

$(TARGET): $(CORE_OBJS) $(MAIN_OBJ)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)
	@echo "Built ./$(TARGET) (USE_ACCELERATE=$(USE_ACCELERATE), USE_THREADS=$(USE_THREADS))"

$(TEST_DIR)/test_%: tests/test_%.c $(CORE_OBJS) $(UNITY_OBJ) | $(TEST_DIR)
	$(CC) $(TEST_CFLAGS) $< $(CORE_OBJS) $(UNITY_OBJ) -o $@ $(LDFLAGS)

$(TEST_DIR)/test_main: tests/test_main.c $(CORE_OBJS) $(MAIN_LIB_OBJ) $(UNITY_OBJ) | $(TEST_DIR)
	$(CC) $(TEST_CFLAGS) $< $(CORE_OBJS) $(MAIN_LIB_OBJ) $(UNITY_OBJ) -o $@ $(LDFLAGS)

$(PARITY_BIN): tests/parity_check.c $(CORE_OBJS) | $(TEST_DIR)
	$(CC) $(CFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

test-c: $(TEST_BINS)
	@set -e; \
	for bin in $(TEST_BINS); do ./$$bin; done; \
	echo "\nALL 22 C UNITY TEST SUITES PASSED!"

test-py: $(TARGET)
	python3 tests/test_tools.py

test-parity: $(PARITY_BIN)
	python3 tests/test_numerical_parity.py

test: test-c test-py test-parity

# Run all 22 Unity C suites under Sanitizers (UBSan + GuardEdges on macOS, ASan+UBSan on Linux)
sanitize: | $(SAN_DIR)
	@set -e; \
	$(CC) $(SAN_CFLAGS) -DLLM_NO_MAIN -c src/main.c -o $(SAN_DIR)/main_lib.o; \
	$(CC) $(SAN_CFLAGS) -c tests/unity/unity.c -o $(SAN_DIR)/unity.o; \
	SAN_OBJS=""; \
	for f in $(CORE_SRCS); do \
		base=$$(basename $$f .c); \
		$(CC) $(SAN_CFLAGS) -c $$f -o $(SAN_DIR)/$$base.o; \
		SAN_OBJS="$$SAN_OBJS $(SAN_DIR)/$$base.o"; \
	done; \
	for t in $(UNITY_TESTS); do \
		$(CC) $(SAN_CFLAGS) tests/$$t.c $$SAN_OBJS $(SAN_DIR)/unity.o -o $(SAN_DIR)/$$t $(SAN_LDFLAGS); \
		$(SAN_ENV) $(SAN_DIR)/$$t > /dev/null; \
	done; \
	$(CC) $(SAN_CFLAGS) tests/test_main.c $$SAN_OBJS $(SAN_DIR)/main_lib.o $(SAN_DIR)/unity.o -o $(SAN_DIR)/test_main $(SAN_LDFLAGS); \
	$(SAN_ENV) $(SAN_DIR)/test_main > /dev/null; \
	echo "ALL 22 C UNITY SUITES PASSED UNDER SANITIZERS ($(SAN_FLAGS))!"

asan:
	$(MAKE) SAN_FLAGS="-fsanitize=address,undefined -fno-sanitize-recover=all" sanitize

coverage: | $(COV_DIR)
	@rm -f $(COV_DIR)/*.profraw $(COV_DIR)/merged.profdata
	@set -e; \
	$(CC) $(COV_CFLAGS) -DLLM_NO_MAIN -c src/main.c -o $(COV_DIR)/main_lib.o; \
	$(CC) $(BASE_FLAGS) -O0 -g -Itests/unity -c tests/unity/unity.c -o $(COV_DIR)/unity.o; \
	COV_OBJS=""; \
	for f in $(CORE_SRCS); do \
		base=$$(basename $$f .c); \
		$(CC) $(COV_CFLAGS) -c $$f -o $(COV_DIR)/$$base.o; \
		COV_OBJS="$$COV_OBJS $(COV_DIR)/$$base.o"; \
	done; \
	COV_BINS=""; \
	for t in $(UNITY_TESTS); do \
		$(CC) $(COV_CFLAGS) tests/$$t.c $$COV_OBJS $(COV_DIR)/unity.o -o $(COV_DIR)/$$t $(LDFLAGS); \
		LLVM_PROFILE_FILE=$(COV_DIR)/$$t.profraw $(COV_DIR)/$$t > /dev/null; \
		COV_BINS="$$COV_BINS -object=$(COV_DIR)/$$t"; \
	done; \
	$(CC) $(COV_CFLAGS) tests/test_main.c $$COV_OBJS $(COV_DIR)/main_lib.o $(COV_DIR)/unity.o -o $(COV_DIR)/test_main $(LDFLAGS); \
	LLVM_PROFILE_FILE=$(COV_DIR)/test_main.profraw $(COV_DIR)/test_main > /dev/null; \
	xcrun llvm-profdata merge -sparse $(COV_DIR)/*.profraw -o $(COV_DIR)/merged.profdata; \
	echo "\n=== Clang llvm-cov Coverage Report (src/*.c) ==="; \
	xcrun llvm-cov report $(COV_DIR)/test_main $$COV_BINS \
		-instr-profile=$(COV_DIR)/merged.profdata --ignore-filename-regex='tests/'

clean:
	rm -rf $(BUILD_DIR) $(TARGET)
