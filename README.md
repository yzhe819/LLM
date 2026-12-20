<img src="./assets/cover.png" alt="llm cover" align="right" width="360" />

# llm — A Clean, Readable GPT-2 in C

[English](./README.md) · [中文](./README_zh.md)

Train and run a GPT-2 language model right on your computer — built in plain C11,
with no heavy AI frameworks to install.

Inspired by [karpathy/llm.c](https://github.com/karpathy/llm.c), this project breaks an
entire language model down into small, focused files so anyone can try it out, read how
it works, or extend it without getting lost.

---

## What You Can Do

- **Train your own mini AI** on any plain `.txt` file (a book, notes, or the bundled
  sample text)
- **Stop and resume anytime** — press `Ctrl+C` whenever you like; your progress is saved
  safely so you can continue later
- **Run real pretrained GPT-2 models** — download GPT-2 from HuggingFace or load local
  `.safetensors` / `.bin` weights without installing PyTorch
- **Read the code like a map** — every layer, cache, optimizer, and tool lives in its own
  short, self-contained file

<br clear="right" />

---

## Quick Start

### Option A — Train a Mini Model on the Sample Text

```bash
# Build, prepare the bundled sample text, and start training (Ctrl+C anytime to pause & save)
make
python3 tools/prepare_dataset.py --input data/sample.txt --out-dir data/sample_byte
./llm train --init-scratch \
    --train-data data/sample_byte/train.bin \
    --val-data data/sample_byte/val.bin \
    --steps 0
```

Inspect your saved checkpoint, resume training, or let your model write text:

```bash
# Inspect checkpoint architecture and training progress
./llm inspect checkpoints/latest.ckpt

# Resume from the saved checkpoint
./llm train --resume checkpoints/latest.ckpt \
    --train-data data/sample_byte/train.bin \
    --val-data data/sample_byte/val.bin \
    --steps 200

# Generate text
./llm generate --model checkpoints/latest.ckpt \
    --tokenizer data/sample_byte/tokenizer.bin \
    --prompt "Once upon a time"
```

### Option B — Run Real Pretrained GPT-2

```bash
# Build, download OpenAI GPT-2 (built-in Python only), inspect, and generate text
make
python3 tools/import_online_model.py --hf-model gpt2 --out-dir models/gpt2
./llm inspect models/gpt2/model.bin
./llm generate --model models/gpt2/model.bin \
    --tokenizer models/gpt2/tokenizer.bin \
    --merges models/gpt2/raw/merges.txt \
    --prompt "The meaning of life is"
```

### Tips

- **Acceleration & threads:** macOS enables Apple Accelerate BLAS and multi-threading
  automatically; on Linux build with `make USE_OPENBLAS=1` (override CPU threads anytime
  via `LLM_NUM_THREADS=4`).
- **Datasets & BPE shards:** pass `--download-shakespeare` to `tools/prepare_dataset.py`
  to fetch Tiny Shakespeare, or `--tokenizer gpt2 --vocab-dir models/gpt2/raw` for GPT-2
  BPE shards.
- **Model imports:** import local HuggingFace folders, `.safetensors`, or `.bin` files via
  `python3 tools/import_local_model.py --input <path>`; `import_online_model.py` also
  supports aliases (`gpt2-medium`, `distilgpt2`), `--url <direct.bin>`, and `HF_TOKEN`.
- **Config & CLI flags:** defaults live in [`configs/default.conf`](./configs/default.conf);
  run `./llm --help` for `--shuffle`, `--grad-accum`, `--log-file`, and wildcard shards.

---

## Code Map & Developer Guide

Each folder owns one clear responsibility with strictly layered dependencies
(`core -> nn -> model -> train/infer -> cli`):

```text
llm/
│
├── src/core/        Config loader, tensor arenas, persistent thread pool, graceful stop
├── src/nn/          The 7 standalone neural network layers (BLAS & SIMD isolated here)
├── src/model/       Backend-agnostic GPT-2 forward/backward + head-major KV cache
├── src/train/       AdamW optimizer, CSV metrics logger, atomic checkpoints (.bin / .ckpt)
├── src/infer/       Autoregressive sampler (greedy, temperature, Top-K / Top-P)
├── src/data/        Multi-shard dataset loader, tokenizer reader, pure-C BPE encoder
├── src/cli/         Command-line app (`train`, `generate`, `inspect`)
│
├── include/         Public headers documenting every module's contract
├── configs/         Editable training & generation defaults (default.conf)
├── tools/           Zero-dependency Python scripts to prepare data or import models
└── tests/           24 C Unity test suites, Python integration tests, and FP64 parity check
```

Useful developer commands (header dependencies are tracked automatically):

```bash
make test       # Run all 24 C test suites, Python integration tests, and FP64 GPT-2 parity
make sanitize   # Run C & parity tests under sanitizers (ASan/UBSan on Linux, UBSan on macOS)
make coverage   # Generate Clang llvm-cov report across src/ (100% function coverage)
make pure       # Build portable single-threaded C11 without BLAS or pthreads
```

---

## References & Acknowledgments

- Inspired by [karpathy/llm.c](https://github.com/karpathy/llm.c)
- Model architecture: [OpenAI GPT-2](https://github.com/openai/gpt-2)
- Cover stickers from [@fenxer](https://github.com/fenxer)'s
  [LLM Things](https://df.fenx.work/llm-things/) — special thanks for the awesome artwork!
- License: [MIT](./LICENSE)
