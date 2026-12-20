# Modular `llm.c` — Clean GPT-2 Training & Inference in C11

A clean, modular, single-responsibility C11 implementation of GPT-2 training and inference following [karpathy/llm.c](https://github.com/karpathy/llm.c), designed for readability, numerical rigor, and portability across macOS (Apple Accelerate BLAS + POSIX `pthreads`) and Linux (pure C11 + `pthreads`).

## Key Features

- **100% Binary Compatible with `karpathy/llm.c`**: Reads and writes standard `llm.c` v3 model weights (`.bin`, magic `20240326`), v2 tokenizers (`tokenizer.bin`, magic `20240328`), and v1 token shards (`train.bin` / `val.bin`, magic `20240520`).
- **Stop & Resume Training at Any Time**:
  - Press **Ctrl+C** once (or send `SIGTERM`, or `touch checkpoints/STOP`) during training to finish the current step cleanly, **atomically save** a full resumable `.ckpt` (weights + AdamW `m`/`v` moments + step + RNG + exact dataset cursor), and exit cleanly.
  - Press **Ctrl+C** twice to force immediate exit.
  - Atomic writes (`*.tmp` -> `fflush` -> `fsync` -> `rename`) ensure checkpoints are never corrupted.
- **Import Your Own Model OR Online Pretrained Models (Zero Python Dependencies)**:
  - Download & import HuggingFace GPT-2 models (`gpt2`, `gpt2-medium`, `gpt2-large`, `gpt2-xl`, `distilgpt2`, or any GPT-2 HF repo / direct `.bin` URL) using only the Python 3 standard library.
  - Import your own local `.safetensors`, local HuggingFace directory, PyTorch `.pt`/`.bin` (if `torch` is installed), or existing `llm.c` `.bin` file.
- **Fast KV-Cached Inference & Multi-Threaded CPU Attention**:
  - Incremental single-token `KVCache` turns autoregressive generation from `O(T^2)` full recomputation into `O(T)` per generated token, with fast top-K selection and zero per-step heap allocations.
  - Multi-head attention forward/backward runs across CPU cores via POSIX `pthreads` (`USE_THREADS=1` default, or `USE_THREADS=0` for strict single-threaded execution).
- **Exact Pure-C GPT-2 Byte-Level BPE Encoder**: Pass `--merges models/gpt2/raw/merges.txt` to encode prompts identically to OpenAI GPT-2 BPE in pure C11 (with automatic hash-table fallback when `merges.txt` is omitted).
- **One File = One Responsibility & Strict C11 Hygiene**: Compiles cleanly with `-std=c11 -Wall -Wextra -Werror -Wpedantic -Wshadow -Wstrict-prototypes -Wmissing-prototypes -Wundef -Wcast-qual -Wformat=2 -Wpointer-arith` and reaches 100% function coverage across 22 pure-C Unity test suites, Python stdlib tool tests, and an independent FP64 OpenAI/HF GPT-2 numerical parity suite.

---

## Project Layout

```text
llm/
├── LICENSE                                  # MIT License
├── Makefile                                 # Build, test, sanitize, and llvm-cov targets
├── README.md                                # Project overview & quickstart
├── configs/
│   └── default.conf                         # Runtime key=value config (--config configs/default.conf)
├── include/                                 # Public C11 headers (one per module)
│   ├── bpe.h                                # Pure-C hash-table GPT-2 byte-level BPE encoder
│   ├── checkpoint.h                         # Atomic .bin (llm.c v3) & .ckpt (resumable) I/O
│   ├── cli.h                                # CLI parser & llm_run() entry point
│   ├── config.h                             # GPT2Config, TrainConfig, SampleConfig, PathConfig
│   ├── constants.h                          # Central constants (protocols, limits, defaults)
│   ├── dataloader.h                         # Streaming uint16 token shard loader with exact seek
│   ├── kv_cache.h                           # Incremental Key/Value cache for O(T) decoding
│   ├── layers.h                             # Forward & backward signatures for all 7 NN layers
│   ├── model.h                              # GPT2 lifecycle (init, forward, forward_step, backward)
│   ├── optimizer.h                          # Decoupled AdamW, grad-norm clip & cosine LR
│   ├── sampler.h                            # KV-cached greedy, temperature, fast top-k & top-p
│   ├── signal_handler.h                     # Graceful Ctrl+C / SIGTERM & stop-file controller
│   ├── tensor.h                             # Contiguous arena allocators for params/acts/grads
│   ├── tokenizer.h                          # llm.c tokenizer.bin reader & safe UTF-8 decoder
│   └── utils.h                              # Checked I/O, strict parsers, timer, xorshift64* PRNG
├── src/
│   ├── core/                                # Shared infrastructure & runtime primitives
│   │   ├── config.c                         # Default init & key=value runtime config loader
│   │   ├── signal_handler.c                 # POSIX sigaction() graceful interrupt handler
│   │   ├── tensor.c                         # Parameter & activation layout + contiguous allocation
│   │   └── utils.c                          # Checked memory/file I/O, parsers, clock, PRNG
│   ├── nn/                                  # Neural network building blocks (forward & backward)
│   │   ├── attention.c                      # Multi-head causal self-attention (pthreads + serial)
│   │   ├── cross_entropy.c                  # Softmax & fused cross-entropy loss
│   │   ├── embedding.c                      # Token + position embedding
│   │   ├── gelu.c                           # GELU activation
│   │   ├── layernorm.c                      # Layer normalization
│   │   ├── matmul.c                         # Linear projection (Accelerate BLAS or pure C11)
│   │   └── residual.c                       # Residual skip connection
│   ├── model/                               # Transformer architecture & inference cache
│   │   ├── kv_cache.c                       # Contiguous KV cache lifecycle & sliding window
│   │   └── model.c                          # Wires all 7 layers + incremental KV-cached step
│   ├── data/                                # Tokenization & dataset streaming
│   │   ├── bpe.c                            # Exact pure-C GPT-2 byte-level BPE encoder
│   │   ├── dataloader.c                     # Batching & resumable dataset cursor
│   │   └── tokenizer.c                      # Binary vocabulary loader & UTF-8 decoder
│   ├── train/                               # Optimization & atomic checkpointing
│   │   ├── checkpoint.c                     # Atomic save/load/inspect for .bin & .ckpt files
│   │   └── optimizer.c                      # AdamW (2D decay mask), grad clipping, cosine LR
│   ├── infer/                               # Autoregressive text generation
│   │   └── sampler.c                        # KV-cached sampling loop with fast top-K selection
│   └── cli/                                 # Command-line interface & entry point
│       ├── cli.c                            # Parses train / generate / inspect subcommands
│       └── main.c                           # Clean top-level training & generation loop
├── tools/                                   # Zero-dependency Python 3 stdlib import & data tools
│   ├── bpe_tokenizer.py                     # Pure-Python GPT-2 BPE & Byte tokenizers
│   ├── constants.py                         # Central Python constants (mirrors constants.h)
│   ├── import_local_model.py                # Import local safetensors / HF dir / PyTorch / .bin
│   ├── import_online_model.py               # Download & convert HuggingFace GPT-2 or direct URLs
│   ├── llmc_format.py                       # Binary format writers/readers (.bin)
│   ├── prepare_dataset.py                   # Tokenize plain text into train.bin & val.bin shards
│   └── safetensors_reader.py                # Pure-Python HuggingFace .safetensors parser
├── tests/
│   ├── unity/                               # Classic Unity pure-C unit test framework
│   │   ├── unity.h
│   │   └── unity.c
│   ├── unit/                                # 1-to-1 unit tests covering every C module (21 suites)
│   │   └── test_<module>.c
│   ├── integration/                         # End-to-end training/resume & tool integration tests
│   │   ├── test_train_resume.c              # Convergence & bit-exact stop/resume equivalence
│   │   └── test_tools.py                    # Python unittest suite covering tools/ + live SIGINT
│   └── parity/                              # Independent FP64 OpenAI/HF GPT-2 verification
│       ├── gpt2_parity_runner.c             # C runner invoked by test_gpt2_parity.py
│       └── test_gpt2_parity.py              # FP64 logits, KV-cache, loss & BPE parity suite
├── data/sample.txt                          # Bundled sample text for instant offline quickstart
└── checkpoints/                             # Default directory for resumable training checkpoints
```

---

## 1. Build & Verify

```bash
# Build with Apple Accelerate BLAS (macOS) + pthreads attention:
make

# Or build strict pure-C single-threaded reference version:
# make pure

# Run all 22 Unity C test suites + Python integration suite + FP64 OpenAI/HF parity suite:
make test

# Run all 22 Unity C suites under sanitizers (UBSan + GuardEdges on macOS, ASan+UBSan on Linux):
make sanitize

# Run Clang llvm-cov report to inspect per-file & per-function C coverage (100% functions):
make coverage
```

---

## 2. Quick Start (Offline Scratch Training + Stop & Resume)

```bash
# Step 1: Prepare the bundled sample text into train.bin, val.bin, tokenizer.bin
python3 tools/prepare_dataset.py --input data/sample.txt --out-dir data/sample_byte

# Step 2: Train a small GPT-2 model from scratch (loads defaults from configs/default.conf)
./llm train --config configs/default.conf --init-scratch \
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

No PyTorch or `transformers` package needed — uses only the Python 3 standard library!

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
    --merges models/gpt2/raw/merges.txt \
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

## License

MIT License — see [LICENSE](LICENSE).
