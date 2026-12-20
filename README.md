# Modular `llm.c` — Clean GPT-2 Training & Inference in C11

A clean, modular, single-responsibility implementation of GPT-2 training and inference following [karpathy/llm.c](https://github.com/karpathy/llm.c), built for clarity, reliability, and Apple Silicon Macs (with optional Apple Accelerate BLAS speedup and a strict pure-C reference mode).

## Key Features

- **100% Binary Compatible with `karpathy/llm.c`**: Reads and writes standard `llm.c` v3 model weights (`.bin`, magic `20240326`), v2 tokenizers (`tokenizer.bin`, magic `20240328`), and v1 token shards (`train.bin` / `val.bin`, magic `20240520`).
- **Stop & Resume Training at Any Time**:
  - Press **Ctrl+C** once (or send `SIGTERM`, or `touch checkpoints/STOP`) during training to finish the current step cleanly, **atomically save** a full resumable `.ckpt` (weights + AdamW `m`/`v` moments + step + RNG + exact dataset cursor), and exit cleanly.
  - Press **Ctrl+C** twice to force immediate exit.
  - Atomic writes (`*.tmp` -> `fflush` -> `fsync` -> `rename`) ensure checkpoints are never corrupted.
- **Import Your Own Model OR Online Pretrained Models (Zero Python Dependencies!)**:
  - Download & import HuggingFace GPT-2 models (`gpt2`, `gpt2-medium`, `gpt2-large`, `gpt2-xl`, `distilgpt2`, or any GPT-2 HF repo / direct `.bin` URL) using only Python 3 standard library.
  - Import your own local `.safetensors`, local HuggingFace directory, PyTorch `.pt`/`.bin` (if `torch` is installed), or existing `llm.c` `.bin` file.
- **One File = One Responsibility**: Every neural layer, system component, and utility tool lives in its own short, readable file.

---

## Project Layout (Every File Has One Focus)

```text
llm/
├── Makefile                       # Build targets: make, make pure, make test, make coverage
├── llm.conf                       # Runtime key=value config file (pass via --config llm.conf)
├── include/                       # Public C11 headers (one per module)
│   ├── constants.h                # Central constants file (all magic numbers, indices & defaults)
│   ├── config.h                   # GPT2Config, TrainConfig, SampleConfig, PathConfig & loader API
│   ├── utils.h                    # Checked I/O, timers, deterministic xorshift64* PRNG
│   ├── tensor.h                   # Contiguous arena allocators for params/activations/grads
│   ├── layers.h                   # Forward & backward signatures for all 7 layers
│   ├── model.h                    # GPT2 lifecycle (init, forward, zero_grad, backward, free)
│   ├── optimizer.h                # AdamW step, gradient norm clipping, warmup + cosine LR
│   ├── dataloader.h               # Streaming uint16 token shard loader with exact seek
│   ├── tokenizer.h                # llm.c tokenizer.bin reader & safe UTF-8 decoder
│   ├── sampler.h                  # Greedy, temperature, top-k & top-p text generation
│   ├── checkpoint.h               # Atomic .bin (llm.c v3) & .ckpt (resumable) I/O
│   ├── signal_handler.h           # Graceful Ctrl+C / SIGTERM & stop-file handler
│   └── cli.h                      # Command-line argument parser
├── src/                           # C11 implementations (each file = one idea)
│   ├── config.c                   # Default init & key=value runtime config file parser (llm.conf)
│   ├── utils.c                    # Memory, file I/O, monotonic clock, PRNG
│   ├── tensor.c                   # Parameter & activation layout + single-buffer allocation
│   ├── layer_embedding.c          # Token + position embedding (forward & backward)
│   ├── layer_layernorm.c          # Layer normalization (forward & backward)
│   ├── layer_matmul.c             # Linear projection (Apple Accelerate BLAS or Pure C)
│   ├── layer_attention.c          # Multi-head causal self-attention (forward & backward)
│   ├── layer_gelu.c               # GELU activation (forward & backward)
│   ├── layer_residual.c           # Residual skip connection (forward & backward)
│   ├── layer_loss.c               # Softmax & fused cross-entropy loss
│   ├── model.c                    # Wires the 7 layers into the GPT-2 transformer
│   ├── optimizer.c                # AdamW update, gradient clipping, cosine LR schedule
│   ├── dataloader.c               # Batching & resumable dataset cursor
│   ├── tokenizer.c                # Binary vocabulary loader & decoder
│   ├── sampler.c                  # Autoregressive sampling loop
│   ├── checkpoint.c               # Atomic save/load/inspect for .bin & .ckpt files
│   ├── signal_handler.c           # POSIX sigaction() graceful interrupt handler
│   ├── cli.c                      # Parses train / generate / inspect subcommands
│   └── main.c                     # Clean top-level training & generation loop
├── tools/                         # Zero-dependency Python 3 tools
│   ├── constants.py               # Central Python constants (mirrors include/constants.h)
│   ├── llmc_format.py             # Binary format writers/readers (.bin model/tokenizer/data)
│   ├── safetensors_reader.py      # Pure-Python HuggingFace .safetensors parser (F32/F16/BF16)
│   ├── bpe_tokenizer.py           # Pure-Python GPT-2 BPE & Byte tokenizers
│   ├── import_online_model.py     # Download & convert HuggingFace GPT-2 models or direct URLs
│   ├── import_local_model.py      # Import local safetensors / HF dir / PyTorch / .bin models
│   └── prepare_dataset.py         # Tokenize plain text into train.bin & val.bin shards
├── tests/                         # Classic Unity C unit test framework + Python unittest
│   ├── unity/
│   │   ├── unity.h                # Classic Unity-style C test framework (setjmp/longjmp, assertions)
│   │   └── unity.c                # Unity runner, setUp()/tearDown() hooks, diagnostics
│   ├── test_config.c              # Covers include/config.h
│   ├── test_utils.c               # Covers src/utils.c
│   ├── test_tensor.c              # Covers src/tensor.c
│   ├── test_layer_embedding.c     # Covers src/layer_embedding.c
│   ├── test_layer_layernorm.c     # Covers src/layer_layernorm.c
│   ├── test_layer_matmul.c        # Covers src/layer_matmul.c
│   ├── test_layer_attention.c     # Covers src/layer_attention.c
│   ├── test_layer_gelu.c          # Covers src/layer_gelu.c
│   ├── test_layer_residual.c      # Covers src/layer_residual.c
│   ├── test_layer_loss.c          # Covers src/layer_loss.c
│   ├── test_model.c               # Covers src/model.c (incl. 16-tensor finite-diff grad check)
│   ├── test_optimizer.c           # Covers src/optimizer.c
│   ├── test_dataloader.c          # Covers src/dataloader.c
│   ├── test_tokenizer.c           # Covers src/tokenizer.c
│   ├── test_sampler.c             # Covers src/sampler.c
│   ├── test_checkpoint.c          # Covers src/checkpoint.c
│   ├── test_signal_handler.c      # Covers src/signal_handler.c
│   ├── test_cli.c                 # Covers src/cli.c
│   ├── test_main.c                # Covers src/main.c (train/val/sample/resume/generate/inspect)
│   ├── test_integration.c         # End-to-end convergence & bit-exact stop/resume equivalence
│   └── test_tools.py              # Python unittest suite covering all 6 tools/*.py + live SIGINT
├── data/sample.txt                # Bundled sample text for instant offline quickstart
└── checkpoints/                   # Default directory for resumable training checkpoints
```

---

## 1. Build & Verify

```bash
cd ~/Desktop/llm

# Build with Apple Accelerate BLAS (default on macOS — fast on Apple Silicon!)
make

# Or build strict pure-C reference version (no Accelerate):
# make pure

# Run all 20 Unity C test suites + Python unittest suite:
make test

# Run Clang llvm-cov report to inspect per-file & per-function C coverage (100% functions):
make coverage
```

---

## 2. Quick Start (Offline Scratch Training + Stop & Resume)

```bash
# Step 1: Prepare the bundled sample text into train.bin, val.bin, tokenizer.bin
python3 tools/prepare_dataset.py --input data/sample.txt --out-dir data/sample_byte

# Step 2: Train a small GPT-2 model from scratch (loads defaults from llm.conf; press Ctrl+C anytime!)
./llm train --config llm.conf --init-scratch \
    --train-data data/sample_byte/train.bin \
    --val-data data/sample_byte/val.bin \
    --tokenizer data/sample_byte/tokenizer.bin \
    --steps 0 --checkpoint checkpoints/sample.ckpt \
    --export checkpoints/sample_weights.bin
```

> **Note:** Setting `--steps 0` trains continuously until you stop it with **Ctrl+C** (or run `touch checkpoints/STOP` in another terminal). It finishes the active step, atomically saves `checkpoints/sample.ckpt`, and prints your resume command.

### Resume Right Where You Stopped

```bash
./llm train \
    --resume checkpoints/sample.ckpt \
    --train-data data/sample_byte/train.bin \
    --val-data data/sample_byte/val.bin \
    --tokenizer data/sample_byte/tokenizer.bin \
    -B 4 -T 64 --steps 200 \
    --checkpoint checkpoints/sample.ckpt
```

### Generate Text

```bash
./llm generate \
    --model checkpoints/sample.ckpt \
    --tokenizer data/sample_byte/tokenizer.bin \
    --prompt "Once upon a time" \
    --max-tokens 120 --temperature 0.8 --top-k 40
```

---

## 3. Import an Online Pretrained Model (HuggingFace or URL)

No PyTorch or `transformers` package needed — uses Python 3 standard library!

```bash
# Download & convert OpenAI GPT-2 (124M) from HuggingFace Hub
python3 tools/import_online_model.py --hf-model gpt2 --out-dir models/gpt2

# Other supported aliases: gpt2-medium, gpt2-large, gpt2-xl, distilgpt2,
# or any custom HuggingFace GPT-2 repo ID (e.g. username/my-gpt2)

# Or download an already-converted llm.c .bin file directly by URL:
# python3 tools/import_online_model.py --url https://.../gpt2_124M.bin --out-dir models/custom
```

### Run Inference on the Imported Online Model

```bash
./llm generate \
    --model models/gpt2/model.bin \
    --tokenizer models/gpt2/tokenizer.bin \
    --prompt "The meaning of life is" \
    --max-tokens 60 --temperature 0.8 --top-k 40
```

### Fine-Tune the Imported Online Model on Your Own Text

```bash
# Tokenize your text using the matching GPT-2 BPE vocabulary
python3 tools/prepare_dataset.py \
    --input data/sample.txt \
    --tokenizer gpt2 \
    --vocab-dir models/gpt2/raw \
    --out-dir data/sample_gpt2

# Fine-tune (press Ctrl+C anytime to stop & save!)
./llm train \
    --model models/gpt2/model.bin \
    --train-data data/sample_gpt2/train.bin \
    --val-data data/sample_gpt2/val.bin \
    --tokenizer models/gpt2/tokenizer.bin \
    -B 2 -T 64 --lr 1e-4 --steps 50 \
    --checkpoint checkpoints/gpt2_ft.ckpt \
    --export checkpoints/gpt2_ft_weights.bin
```

---

## 4. Import Your Own Local Model

```bash
# From a local HuggingFace folder (config.json + model.safetensors)
python3 tools/import_local_model.py --input /path/to/my_hf_gpt2 --out-dir models/my_model

# From a standalone .safetensors file with a separate config.json
python3 tools/import_local_model.py --input my_weights.safetensors --config config.json --out-dir models/my_model

# From a local karpathy/llm.c .bin file (validates & copies)
python3 tools/import_local_model.py --input /path/to/gpt2_124M.bin --out-dir models/my_model

# Inspect any .bin model or .ckpt checkpoint at any time:
./llm inspect models/my_model/model.bin
./llm inspect checkpoints/sample.ckpt
```
