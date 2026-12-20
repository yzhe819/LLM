CC      ?= cc
CFLAGS  := -std=c11 -O3 -Wall -Wextra -Werror -Iinclude
LDFLAGS := -lm

# Automatically enable Apple Accelerate BLAS on macOS unless USE_ACCELERATE=0
UNAME_S := $(shell uname -s)
USE_ACCELERATE ?= $(if $(filter Darwin,$(UNAME_S)),1,0)

ifeq ($(USE_ACCELERATE),1)
    CFLAGS  += -DUSE_ACCELERATE
    LDFLAGS += -framework Accelerate
endif

CORE_SRCS := \
    src/utils.c \
    src/tensor.c \
    src/layer_embedding.c \
    src/layer_layernorm.c \
    src/layer_matmul.c \
    src/layer_attention.c \
    src/layer_gelu.c \
    src/layer_residual.c \
    src/layer_loss.c \
    src/model.c \
    src/optimizer.c \
    src/dataloader.c \
    src/tokenizer.c \
    src/sampler.c \
    src/checkpoint.c \
    src/signal_handler.c \
    src/cli.c

# Classic Unity C unit test suites — one dedicated test file per source module
UNITY_TESTS := \
    test_config \
    test_utils \
    test_tensor \
    test_layer_embedding \
    test_layer_layernorm \
    test_layer_matmul \
    test_layer_attention \
    test_layer_gelu \
    test_layer_residual \
    test_layer_loss \
    test_model \
    test_optimizer \
    test_dataloader \
    test_tokenizer \
    test_sampler \
    test_checkpoint \
    test_signal_handler \
    test_cli \
    test_integration

BUILD_DIR   := build
TEST_DIR    := $(BUILD_DIR)/tests
COV_DIR     := $(BUILD_DIR)/cov
CORE_OBJS   := $(patsubst src/%.c,$(BUILD_DIR)/%.o,$(CORE_SRCS))
MAIN_OBJ    := $(BUILD_DIR)/main.o
MAIN_LIB_OBJ := $(BUILD_DIR)/main_lib.o
UNITY_OBJ   := $(BUILD_DIR)/unity.o
TEST_BINS   := $(addprefix $(TEST_DIR)/,$(UNITY_TESTS)) $(TEST_DIR)/test_main
TARGET      := llm

TEST_CFLAGS := $(CFLAGS) -Itests/unity

.PHONY: all pure test test-c test-py coverage clean

all: $(TARGET)

# Build strict pure-C version (no Accelerate framework)
pure:
	$(MAKE) clean
	$(MAKE) USE_ACCELERATE=0 all

$(BUILD_DIR) $(TEST_DIR) $(COV_DIR):
	@mkdir -p $@

$(BUILD_DIR)/%.o: src/%.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(MAIN_LIB_OBJ): src/main.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -DLLM_NO_MAIN -c $< -o $@

$(UNITY_OBJ): tests/unity/unity.c tests/unity/unity.h | $(BUILD_DIR)
	$(CC) $(TEST_CFLAGS) -c tests/unity/unity.c -o $@

$(TARGET): $(CORE_OBJS) $(MAIN_OBJ)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)
	@echo "Built ./$(TARGET) (USE_ACCELERATE=$(USE_ACCELERATE))"

# Pattern rule for all per-module Unity C tests
$(TEST_DIR)/test_%: tests/test_%.c $(CORE_OBJS) $(UNITY_OBJ) | $(TEST_DIR)
	$(CC) $(TEST_CFLAGS) $< $(CORE_OBJS) $(UNITY_OBJ) -o $@ $(LDFLAGS)

# test_main links against src/main.c compiled with -DLLM_NO_MAIN
$(TEST_DIR)/test_main: tests/test_main.c $(CORE_OBJS) $(MAIN_LIB_OBJ) $(UNITY_OBJ) | $(TEST_DIR)
	$(CC) $(TEST_CFLAGS) $< $(CORE_OBJS) $(MAIN_LIB_OBJ) $(UNITY_OBJ) -o $@ $(LDFLAGS)

test-c: $(TEST_BINS)
	@set -e; \
	for bin in $(TEST_BINS); do \
		./$$bin; \
	done; \
	echo ""; \
	echo "ALL 20 C UNITY TEST SUITES PASSED!"

test-py: $(TARGET)
	python3 tests/test_tools.py

test: test-c test-py

# Measure exact file & function coverage across all src/*.c using Clang llvm-cov
coverage: | $(COV_DIR)
	@rm -f $(COV_DIR)/*.profraw $(COV_DIR)/merged.profdata
	$(CC) -std=c11 -O0 -g -Wall -Wextra -Werror -Iinclude -Itests/unity \
		$(if $(filter 1,$(USE_ACCELERATE)),-DUSE_ACCELERATE,) \
		-fprofile-instr-generate -fcoverage-mapping \
		-DLLM_NO_MAIN \
		-c src/main.c -o $(COV_DIR)/main_lib.o
	@set -e; \
	for f in $(CORE_SRCS); do \
		base=$$(basename $$f .c); \
		$(CC) -std=c11 -O0 -g -Wall -Wextra -Werror -Iinclude \
			$(if $(filter 1,$(USE_ACCELERATE)),-DUSE_ACCELERATE,) \
			-fprofile-instr-generate -fcoverage-mapping \
			-c $$f -o $(COV_DIR)/$$base.o; \
	done; \
	$(CC) -std=c11 -O0 -g -Wall -Wextra -Werror -Iinclude -Itests/unity \
		-c tests/unity/unity.c -o $(COV_DIR)/unity.o; \
	COV_OBJS=$$(for f in $(CORE_SRCS); do echo $(COV_DIR)/$$(basename $$f .c).o; done); \
	COV_BINS=""; \
	for t in $(UNITY_TESTS); do \
		$(CC) -std=c11 -O0 -g -Wall -Wextra -Werror -Iinclude -Itests/unity \
			$(if $(filter 1,$(USE_ACCELERATE)),-DUSE_ACCELERATE,) \
			-fprofile-instr-generate -fcoverage-mapping \
			tests/$$t.c $$COV_OBJS $(COV_DIR)/unity.o -o $(COV_DIR)/$$t $(LDFLAGS); \
		LLVM_PROFILE_FILE=$(COV_DIR)/$$t.profraw $(COV_DIR)/$$t > /dev/null; \
		COV_BINS="$$COV_BINS -object=$(COV_DIR)/$$t"; \
	done; \
	$(CC) -std=c11 -O0 -g -Wall -Wextra -Werror -Iinclude -Itests/unity \
		$(if $(filter 1,$(USE_ACCELERATE)),-DUSE_ACCELERATE,) \
		-fprofile-instr-generate -fcoverage-mapping \
		tests/test_main.c $$COV_OBJS $(COV_DIR)/main_lib.o $(COV_DIR)/unity.o \
		-o $(COV_DIR)/test_main $(LDFLAGS); \
	LLVM_PROFILE_FILE=$(COV_DIR)/test_main.profraw $(COV_DIR)/test_main > /dev/null; \
	xcrun llvm-profdata merge -sparse $(COV_DIR)/*.profraw -o $(COV_DIR)/merged.profdata; \
	echo ""; \
	echo "=== Clang llvm-cov Coverage Report (src/*.c) ==="; \
	xcrun llvm-cov report $(COV_DIR)/test_main $$COV_BINS \
		-instr-profile=$(COV_DIR)/merged.profdata \
		--ignore-filename-regex='tests/'

clean:
	rm -rf $(BUILD_DIR) $(TARGET)
