CC ?= cc

WARN_FLAGS := \
	-Wall -Wextra -Werror -Wpedantic -Wshadow \
	-Wstrict-prototypes -Wmissing-prototypes -Wundef \
	-Wcast-qual -Wformat=2 -Wpointer-arith
BASE_FLAGS := -std=c11 $(WARN_FLAGS) -Iinclude
LDFLAGS    := -lm

# Automatically enable Apple Accelerate BLAS on macOS unless overridden
UNAME_S        := $(shell uname -s)
USE_OPENBLAS   ?= 0
USE_ACCELERATE ?= $(if $(filter 1,$(USE_OPENBLAS)),0,$(if $(filter Darwin,$(UNAME_S)),1,0))
USE_THREADS    ?= 1

ifeq ($(USE_OPENBLAS),1)
	BASE_FLAGS += -DUSE_OPENBLAS
	LDFLAGS    += -lopenblas
else ifeq ($(USE_ACCELERATE),1)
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

LLVM_PROFDATA := $(if $(filter Darwin,$(UNAME_S)),xcrun llvm-profdata,llvm-profdata)
LLVM_COV      := $(if $(filter Darwin,$(UNAME_S)),xcrun llvm-cov,llvm-cov)

CORE_SRCS := \
	src/core/config.c \
	src/core/signal_handler.c \
	src/core/tensor.c \
	src/core/utils.c \
	src/nn/attention.c \
	src/nn/cross_entropy.c \
	src/nn/embedding.c \
	src/nn/gelu.c \
	src/nn/layernorm.c \
	src/nn/matmul.c \
	src/nn/residual.c \
	src/model/kv_cache.c \
	src/model/model.c \
	src/data/bpe.c \
	src/data/dataloader.c \
	src/data/tokenizer.c \
	src/train/checkpoint.c \
	src/train/logger.c \
	src/train/optimizer.c \
	src/infer/sampler.c \
	src/cli/cli.c

MAIN_SRC := src/cli/main.c

UNIT_TESTS := \
	test_attention \
	test_bpe \
	test_checkpoint \
	test_cli \
	test_config \
	test_cross_entropy \
	test_dataloader \
	test_embedding \
	test_gelu \
	test_kv_cache \
	test_layernorm \
	test_logger \
	test_matmul \
	test_model \
	test_optimizer \
	test_residual \
	test_sampler \
	test_signal_handler \
	test_tensor \
	test_tokenizer \
	test_utils

INTEGRATION_TESTS := test_train_resume

BUILD_DIR    := build
OBJ_DIR      := $(BUILD_DIR)/obj
TEST_DIR     := $(BUILD_DIR)/tests
COV_DIR      := $(BUILD_DIR)/cov
SAN_DIR      := $(BUILD_DIR)/san

CORE_OBJS        := $(patsubst src/%.c,$(OBJ_DIR)/%.o,$(CORE_SRCS))
MAIN_OBJ         := $(OBJ_DIR)/cli/main.o
MAIN_LIB_OBJ     := $(OBJ_DIR)/cli/main_lib.o
UNITY_OBJ        := $(OBJ_DIR)/unity.o
UNIT_BINS        := $(addprefix $(TEST_DIR)/,$(UNIT_TESTS)) $(TEST_DIR)/test_main
INTEGRATION_BINS := $(addprefix $(TEST_DIR)/,$(INTEGRATION_TESTS))
TEST_BINS        := $(UNIT_BINS) $(INTEGRATION_BINS)
PARITY_BIN       := $(TEST_DIR)/gpt2_parity_runner
TARGET           := llm

.PHONY: all pure test test-c test-py test-parity sanitize asan coverage clean

all: $(TARGET)

pure:
	$(MAKE) clean
	$(MAKE) USE_ACCELERATE=0 USE_OPENBLAS=0 USE_THREADS=0 all

$(TEST_DIR) $(COV_DIR) $(SAN_DIR):
	@mkdir -p $@

$(OBJ_DIR)/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(MAIN_LIB_OBJ): $(MAIN_SRC)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -DLLM_NO_MAIN -c $< -o $@

$(UNITY_OBJ): tests/unity/unity.c tests/unity/unity.h
	@mkdir -p $(dir $@)
	$(CC) $(TEST_CFLAGS) -c tests/unity/unity.c -o $@

$(TARGET): $(CORE_OBJS) $(MAIN_OBJ)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)
	@echo "Built ./$(TARGET) (USE_ACCELERATE=$(USE_ACCELERATE), USE_OPENBLAS=$(USE_OPENBLAS), USE_THREADS=$(USE_THREADS))"

$(TEST_DIR)/test_%: tests/unit/test_%.c $(CORE_OBJS) $(UNITY_OBJ) | $(TEST_DIR)
	$(CC) $(TEST_CFLAGS) $< $(CORE_OBJS) $(UNITY_OBJ) -o $@ $(LDFLAGS)

$(TEST_DIR)/test_main: tests/unit/test_main.c $(CORE_OBJS) $(MAIN_LIB_OBJ) $(UNITY_OBJ) | $(TEST_DIR)
	$(CC) $(TEST_CFLAGS) $< $(CORE_OBJS) $(MAIN_LIB_OBJ) $(UNITY_OBJ) -o $@ $(LDFLAGS)

$(TEST_DIR)/test_train_resume: tests/integration/test_train_resume.c $(CORE_OBJS) $(UNITY_OBJ) | $(TEST_DIR)
	$(CC) $(TEST_CFLAGS) $< $(CORE_OBJS) $(UNITY_OBJ) -o $@ $(LDFLAGS)

$(PARITY_BIN): tests/parity/gpt2_parity_runner.c $(CORE_OBJS) | $(TEST_DIR)
	$(CC) $(CFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

test-c: $(TEST_BINS)
	@set -e; \
	for bin in $(TEST_BINS); do ./$$bin; done; \
	echo "\nALL 23 C UNITY TEST SUITES PASSED!"

test-py: $(TARGET)
	python3 tests/integration/test_tools.py

test-parity: $(PARITY_BIN)
	python3 tests/parity/test_gpt2_parity.py

test: test-c test-py test-parity

# Run all 22 Unity C suites under Sanitizers (UBSan + GuardEdges on macOS, ASan+UBSan on Linux)
sanitize: | $(SAN_DIR)
	@set -e; \
	$(CC) $(SAN_CFLAGS) -DLLM_NO_MAIN -c $(MAIN_SRC) -o $(SAN_DIR)/main_lib.o; \
	$(CC) $(SAN_CFLAGS) -c tests/unity/unity.c -o $(SAN_DIR)/unity.o; \
	SAN_OBJS=""; \
	for f in $(CORE_SRCS); do \
		base=$$(basename $$f .c); \
		$(CC) $(SAN_CFLAGS) -c $$f -o $(SAN_DIR)/$$base.o; \
		SAN_OBJS="$$SAN_OBJS $(SAN_DIR)/$$base.o"; \
	done; \
	for t in $(UNIT_TESTS); do \
		$(CC) $(SAN_CFLAGS) tests/unit/$$t.c $$SAN_OBJS $(SAN_DIR)/unity.o -o $(SAN_DIR)/$$t $(SAN_LDFLAGS); \
		$(SAN_ENV) $(SAN_DIR)/$$t > /dev/null; \
	done; \
	for t in $(INTEGRATION_TESTS); do \
		$(CC) $(SAN_CFLAGS) tests/integration/$$t.c $$SAN_OBJS $(SAN_DIR)/unity.o -o $(SAN_DIR)/$$t $(SAN_LDFLAGS); \
		$(SAN_ENV) $(SAN_DIR)/$$t > /dev/null; \
	done; \
	$(CC) $(SAN_CFLAGS) tests/unit/test_main.c $$SAN_OBJS $(SAN_DIR)/main_lib.o $(SAN_DIR)/unity.o -o $(SAN_DIR)/test_main $(SAN_LDFLAGS); \
	$(SAN_ENV) $(SAN_DIR)/test_main > /dev/null; \
	echo "ALL 23 C UNITY SUITES PASSED UNDER SANITIZERS ($(SAN_FLAGS))!"

asan:
	$(MAKE) SAN_FLAGS="-fsanitize=address,undefined -fno-sanitize-recover=all" sanitize

coverage: | $(COV_DIR)
	@rm -f $(COV_DIR)/*.profraw $(COV_DIR)/merged.profdata
	@set -e; \
	$(CC) $(COV_CFLAGS) -DLLM_NO_MAIN -c $(MAIN_SRC) -o $(COV_DIR)/main_lib.o; \
	$(CC) $(BASE_FLAGS) -O0 -g -Itests/unity -c tests/unity/unity.c -o $(COV_DIR)/unity.o; \
	COV_OBJS=""; \
	for f in $(CORE_SRCS); do \
		base=$$(basename $$f .c); \
		$(CC) $(COV_CFLAGS) -c $$f -o $(COV_DIR)/$$base.o; \
		COV_OBJS="$$COV_OBJS $(COV_DIR)/$$base.o"; \
	done; \
	COV_BINS=""; \
	for t in $(UNIT_TESTS); do \
		$(CC) $(COV_CFLAGS) tests/unit/$$t.c $$COV_OBJS $(COV_DIR)/unity.o -o $(COV_DIR)/$$t $(LDFLAGS); \
		LLVM_PROFILE_FILE=$(COV_DIR)/$$t.profraw $(COV_DIR)/$$t > /dev/null; \
		COV_BINS="$$COV_BINS -object=$(COV_DIR)/$$t"; \
	done; \
	for t in $(INTEGRATION_TESTS); do \
		$(CC) $(COV_CFLAGS) tests/integration/$$t.c $$COV_OBJS $(COV_DIR)/unity.o -o $(COV_DIR)/$$t $(LDFLAGS); \
		LLVM_PROFILE_FILE=$(COV_DIR)/$$t.profraw $(COV_DIR)/$$t > /dev/null; \
		COV_BINS="$$COV_BINS -object=$(COV_DIR)/$$t"; \
	done; \
	$(CC) $(COV_CFLAGS) tests/unit/test_main.c $$COV_OBJS $(COV_DIR)/main_lib.o $(COV_DIR)/unity.o -o $(COV_DIR)/test_main $(LDFLAGS); \
	LLVM_PROFILE_FILE=$(COV_DIR)/test_main.profraw $(COV_DIR)/test_main > /dev/null; \
	$(LLVM_PROFDATA) merge -sparse $(COV_DIR)/*.profraw -o $(COV_DIR)/merged.profdata; \
	echo "\n=== Clang llvm-cov Coverage Report (src/) ==="; \
	$(LLVM_COV) report $(COV_DIR)/test_main $$COV_BINS \
		-instr-profile=$(COV_DIR)/merged.profdata --ignore-filename-regex='tests/'

clean:
	rm -rf $(BUILD_DIR) $(TARGET)
