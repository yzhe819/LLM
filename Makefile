CC ?= cc
UNAME_S := $(shell uname -s)

POSIX_FLAGS := -D_POSIX_C_SOURCE=200809L \
               $(if $(filter Darwin,$(UNAME_S)),-D_DARWIN_C_SOURCE,)
WARN_FLAGS  := -Wall -Wextra -Werror -Wpedantic -Wshadow -Wstrict-prototypes \
               -Wmissing-prototypes -Wundef -Wcast-qual -Wformat=2 -Wpointer-arith
BASE_FLAGS  := -std=c11 $(POSIX_FLAGS) $(WARN_FLAGS) -Iinclude
LDFLAGS     := -lm

OPT_RELEASE  := -O3
OPT_DEBUG    := -O0
OPT_SANITIZE := -O1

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

CFLAGS      := $(BASE_FLAGS) $(OPT_RELEASE)
DEP_FLAGS   := -MMD -MP
TEST_CFLAGS := $(CFLAGS) -Itests/unity
COV_CFLAGS  := $(BASE_FLAGS) $(OPT_DEBUG) -g -Itests/unity \
               -fprofile-instr-generate -fcoverage-mapping
SAN_DEFAULT := $(if $(filter Darwin,$(UNAME_S)),-fsanitize=undefined,-fsanitize=address,undefined)
SAN_FLAGS   ?= $(SAN_DEFAULT) -fno-sanitize-recover=all
SAN_ENV     := $(if $(filter Darwin,$(UNAME_S)),MallocScribble=1 MallocGuardEdges=1,)
SAN_CFLAGS  := $(BASE_FLAGS) $(OPT_SANITIZE) -g -Itests/unity \
               $(SAN_FLAGS) -fno-omit-frame-pointer
SAN_LDFLAGS := $(LDFLAGS) $(SAN_FLAGS)

LLVM_PROFDATA := $(if $(filter Darwin,$(UNAME_S)),xcrun llvm-profdata,llvm-profdata)
LLVM_COV      := $(if $(filter Darwin,$(UNAME_S)),xcrun llvm-cov,llvm-cov)

CORE_SRCS := \
	src/core/config.c src/core/parallel.c src/core/signal_handler.c \
	src/core/tensor.c src/core/utils.c \
	src/nn/attention.c src/nn/cross_entropy.c src/nn/embedding.c src/nn/gelu.c \
	src/nn/layernorm.c src/nn/matmul.c src/nn/residual.c \
	src/model/kv_cache.c src/model/model.c \
	src/data/bpe.c src/data/dataloader.c src/data/tokenizer.c \
	src/train/checkpoint.c src/train/logger.c src/train/optimizer.c \
	src/infer/sampler.c src/cli/cli.c
MAIN_SRC := src/cli/main.c

UNIT_TESTS := \
	test_attention test_bpe test_checkpoint test_cli test_config test_cross_entropy \
	test_dataloader test_embedding test_gelu test_kv_cache test_layernorm test_logger \
	test_matmul test_model test_optimizer test_parallel test_residual test_sampler \
	test_signal_handler test_tensor test_tokenizer test_utils
INTEGRATION_TESTS := test_train_resume
ALL_TEST_NAMES    := $(UNIT_TESTS) test_main $(INTEGRATION_TESTS)

BUILD_DIR := build
OBJ_DIR   := $(BUILD_DIR)/obj
TEST_DIR  := $(BUILD_DIR)/tests
COV_DIR   := $(BUILD_DIR)/cov
SAN_DIR   := $(BUILD_DIR)/san
TARGET    := llm

CORE_OBJS       := $(patsubst src/%.c,$(OBJ_DIR)/%.o,$(CORE_SRCS))
MAIN_OBJ        := $(OBJ_DIR)/cli/main.o
MAIN_LIB_OBJ    := $(OBJ_DIR)/cli/main_lib.o
UNITY_OBJ       := $(OBJ_DIR)/unity.o
TEST_BINS       := $(addprefix $(TEST_DIR)/,$(ALL_TEST_NAMES))
NUM_TEST_SUITES := $(words $(TEST_BINS))
PARITY_BIN      := $(TEST_DIR)/gpt2_parity_runner

SAN_OBJ_DIR    := $(SAN_DIR)/obj
SAN_BIN_DIR    := $(SAN_DIR)/tests
SAN_CORE_OBJS  := $(patsubst src/%.c,$(SAN_OBJ_DIR)/%.o,$(CORE_SRCS))
SAN_MAIN_LIB   := $(SAN_OBJ_DIR)/cli/main_lib.o
SAN_UNITY_OBJ  := $(SAN_OBJ_DIR)/unity.o
SAN_TEST_BINS  := $(addprefix $(SAN_BIN_DIR)/,$(ALL_TEST_NAMES))
SAN_PARITY_BIN := $(SAN_BIN_DIR)/gpt2_parity_runner

COV_OBJ_DIR     := $(COV_DIR)/obj
COV_BIN_DIR     := $(COV_DIR)/tests
COV_CORE_OBJS   := $(patsubst src/%.c,$(COV_OBJ_DIR)/%.o,$(CORE_SRCS))
COV_MAIN_LIB    := $(COV_OBJ_DIR)/cli/main_lib.o
COV_UNITY_OBJ   := $(COV_OBJ_DIR)/unity.o
COV_TEST_BINS   := $(addprefix $(COV_BIN_DIR)/,$(ALL_TEST_NAMES))
COV_OBJECT_ARGS := $(addprefix -object=,$(filter-out $(COV_BIN_DIR)/test_main,$(COV_TEST_BINS)))

ALL_OBJS := $(CORE_OBJS) $(MAIN_OBJ) $(MAIN_LIB_OBJ) $(UNITY_OBJ) \
            $(SAN_CORE_OBJS) $(SAN_MAIN_LIB) $(SAN_UNITY_OBJ) \
            $(COV_CORE_OBJS) $(COV_MAIN_LIB) $(COV_UNITY_OBJ)
DEPS     := $(ALL_OBJS:.o=.d)

.PHONY: all pure test test-c test-py test-parity sanitize asan coverage clean

all: $(TARGET)

pure:
	$(MAKE) clean
	$(MAKE) USE_ACCELERATE=0 USE_OPENBLAS=0 USE_THREADS=0 all

$(TEST_DIR) $(COV_DIR) $(COV_BIN_DIR) $(SAN_DIR) $(SAN_BIN_DIR):
	@mkdir -p $@

$(OBJ_DIR)/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEP_FLAGS) -c $< -o $@

$(MAIN_LIB_OBJ): $(MAIN_SRC)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEP_FLAGS) -DLLM_NO_MAIN -c $< -o $@

$(UNITY_OBJ): tests/unity/unity.c tests/unity/unity.h
	@mkdir -p $(dir $@)
	$(CC) $(TEST_CFLAGS) $(DEP_FLAGS) -c tests/unity/unity.c -o $@

$(SAN_OBJ_DIR)/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(SAN_CFLAGS) $(DEP_FLAGS) -c $< -o $@

$(SAN_MAIN_LIB): $(MAIN_SRC)
	@mkdir -p $(dir $@)
	$(CC) $(SAN_CFLAGS) $(DEP_FLAGS) -DLLM_NO_MAIN -c $< -o $@

$(SAN_UNITY_OBJ): tests/unity/unity.c tests/unity/unity.h
	@mkdir -p $(dir $@)
	$(CC) $(SAN_CFLAGS) $(DEP_FLAGS) -c tests/unity/unity.c -o $@

$(COV_OBJ_DIR)/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(COV_CFLAGS) $(DEP_FLAGS) -c $< -o $@

$(COV_MAIN_LIB): $(MAIN_SRC)
	@mkdir -p $(dir $@)
	$(CC) $(COV_CFLAGS) $(DEP_FLAGS) -DLLM_NO_MAIN -c $< -o $@

$(COV_UNITY_OBJ): tests/unity/unity.c tests/unity/unity.h
	@mkdir -p $(dir $@)
	$(CC) $(BASE_FLAGS) $(OPT_DEBUG) -g -Itests/unity $(DEP_FLAGS) \
		-c tests/unity/unity.c -o $@

-include $(DEPS)

$(TARGET): $(CORE_OBJS) $(MAIN_OBJ)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)
	@echo "Built ./$(TARGET) (USE_ACCELERATE=$(USE_ACCELERATE), \
USE_OPENBLAS=$(USE_OPENBLAS), USE_THREADS=$(USE_THREADS))"

$(TEST_DIR)/test_%: tests/unit/test_%.c $(CORE_OBJS) $(UNITY_OBJ) | $(TEST_DIR)
	$(CC) $(TEST_CFLAGS) $< $(CORE_OBJS) $(UNITY_OBJ) -o $@ $(LDFLAGS)

$(TEST_DIR)/test_main: tests/unit/test_main.c $(CORE_OBJS) $(MAIN_LIB_OBJ) $(UNITY_OBJ) \
	| $(TEST_DIR)
	$(CC) $(TEST_CFLAGS) $< $(CORE_OBJS) $(MAIN_LIB_OBJ) $(UNITY_OBJ) -o $@ $(LDFLAGS)

$(TEST_DIR)/test_train_resume: tests/integration/test_train_resume.c \
	$(CORE_OBJS) $(UNITY_OBJ) | $(TEST_DIR)
	$(CC) $(TEST_CFLAGS) $< $(CORE_OBJS) $(UNITY_OBJ) -o $@ $(LDFLAGS)

$(PARITY_BIN): tests/parity/gpt2_parity_runner.c $(CORE_OBJS) | $(TEST_DIR)
	$(CC) $(CFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(SAN_BIN_DIR)/test_%: tests/unit/test_%.c $(SAN_CORE_OBJS) $(SAN_UNITY_OBJ) | $(SAN_BIN_DIR)
	$(CC) $(SAN_CFLAGS) $< $(SAN_CORE_OBJS) $(SAN_UNITY_OBJ) -o $@ $(SAN_LDFLAGS)

$(SAN_BIN_DIR)/test_main: tests/unit/test_main.c \
	$(SAN_CORE_OBJS) $(SAN_MAIN_LIB) $(SAN_UNITY_OBJ) | $(SAN_BIN_DIR)
	$(CC) $(SAN_CFLAGS) $< $(SAN_CORE_OBJS) $(SAN_MAIN_LIB) $(SAN_UNITY_OBJ) \
		-o $@ $(SAN_LDFLAGS)

$(SAN_BIN_DIR)/test_train_resume: tests/integration/test_train_resume.c \
	$(SAN_CORE_OBJS) $(SAN_UNITY_OBJ) | $(SAN_BIN_DIR)
	$(CC) $(SAN_CFLAGS) $< $(SAN_CORE_OBJS) $(SAN_UNITY_OBJ) -o $@ $(SAN_LDFLAGS)

$(SAN_PARITY_BIN): tests/parity/gpt2_parity_runner.c $(SAN_CORE_OBJS) | $(SAN_BIN_DIR)
	$(CC) $(SAN_CFLAGS) $< $(SAN_CORE_OBJS) -o $@ $(SAN_LDFLAGS)

$(COV_BIN_DIR)/test_%: tests/unit/test_%.c $(COV_CORE_OBJS) $(COV_UNITY_OBJ) | $(COV_BIN_DIR)
	$(CC) $(COV_CFLAGS) $< $(COV_CORE_OBJS) $(COV_UNITY_OBJ) -o $@ $(LDFLAGS)

$(COV_BIN_DIR)/test_main: tests/unit/test_main.c \
	$(COV_CORE_OBJS) $(COV_MAIN_LIB) $(COV_UNITY_OBJ) | $(COV_BIN_DIR)
	$(CC) $(COV_CFLAGS) $< $(COV_CORE_OBJS) $(COV_MAIN_LIB) $(COV_UNITY_OBJ) \
		-o $@ $(LDFLAGS)

$(COV_BIN_DIR)/test_train_resume: tests/integration/test_train_resume.c \
	$(COV_CORE_OBJS) $(COV_UNITY_OBJ) | $(COV_BIN_DIR)
	$(CC) $(COV_CFLAGS) $< $(COV_CORE_OBJS) $(COV_UNITY_OBJ) -o $@ $(LDFLAGS)

test-c: $(TEST_BINS)
	@set -e; for bin in $(TEST_BINS); do ./$$bin; done; \
	echo "\nALL $(NUM_TEST_SUITES) C UNITY TEST SUITES PASSED!"

test-py: $(TARGET)
	python3 tests/integration/test_tools.py

test-parity: $(PARITY_BIN)
	python3 tests/parity/test_gpt2_parity.py

test: test-c test-py test-parity

sanitize: $(SAN_TEST_BINS) $(SAN_PARITY_BIN) | $(TEST_DIR)
	@set -e; for bin in $(SAN_TEST_BINS); do $(SAN_ENV) ./$$bin > /dev/null; done
	@cp $(SAN_PARITY_BIN) $(PARITY_BIN)
	python3 tests/parity/test_gpt2_parity.py
	@echo "ALL $(NUM_TEST_SUITES) C UNITY SUITES + PARITY PASSED UNDER SANITIZERS ($(SAN_FLAGS))!"

asan:
	$(MAKE) SAN_FLAGS="-fsanitize=address,undefined -fno-sanitize-recover=all" sanitize

coverage: $(COV_TEST_BINS) | $(COV_DIR)
	@rm -f $(COV_DIR)/*.profraw $(COV_DIR)/merged.profdata
	@set -e; for bin in $(COV_TEST_BINS); do \
		name=$$(basename $$bin); \
		LLVM_PROFILE_FILE=$(COV_DIR)/$$name.profraw ./$$bin > /dev/null; \
	done
	$(LLVM_PROFDATA) merge -sparse $(COV_DIR)/*.profraw -o $(COV_DIR)/merged.profdata
	@echo "\n=== Clang llvm-cov Coverage Report (src/) ==="
	$(LLVM_COV) report $(COV_BIN_DIR)/test_main $(COV_OBJECT_ARGS) \
		-instr-profile=$(COV_DIR)/merged.profdata --ignore-filename-regex='tests/'

clean:
	rm -rf $(BUILD_DIR) $(TARGET)
