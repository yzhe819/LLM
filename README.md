# llm — A Clean, Readable GPT-2 in C

[English](./README.md) · [中文](./README_zh.md)

Train and run a GPT-2 language model right on your computer — built in plain C, with no heavy AI frameworks to install.

Inspired by [karpathy/llm.c](https://github.com/karpathy/llm.c), this project breaks an entire language model down into small, focused files so anyone can try it out, read how it works, or modify it without getting lost.

---

## What You Can Do

- **Train your own mini AI** on any plain `.txt` file (a book, notes, or the bundled sample text)
- **Stop and resume anytime** — press `Ctrl+C` whenever you like; your progress is saved safely so you can continue later
- **Run real pretrained GPT-2 models** — download GPT-2 from HuggingFace or load your own model files without installing PyTorch
- **Read the code like a map** — every part of the model lives in its own short, self-contained file

---

## Quick Start

### Option A — Train a Mini Model on the Sample Text

```bash
# Build, prepare the bundled sample text, and start training (Ctrl+C anytime to pause & save)
make
python3 tools/prepare_dataset.py --input data/sample.txt --out-dir data/sample_byte
./llm train --init-scratch --train-data data/sample_byte/train.bin --steps 0
```

Pick up where you stopped, or let your trained model write text:

```bash
# Resume from the saved checkpoint
./llm train --resume checkpoints/latest.ckpt --train-data data/sample_byte/train.bin --steps 200

# Generate text
./llm generate --model checkpoints/latest.ckpt --tokenizer data/sample_byte/tokenizer.bin --prompt "Once upon a time"
```

### Option B — Run Real Pretrained GPT-2

```bash
# Build, download OpenAI GPT-2 (built-in Python only), and generate text
make
python3 tools/import_online_model.py --hf-model gpt2 --out-dir models/gpt2
./llm generate --model models/gpt2/model.bin \
    --tokenizer models/gpt2/tokenizer.bin \
    --merges models/gpt2/raw/merges.txt \
    --prompt "The meaning of life is"
```

> **Tips:** On Linux, build with `make USE_OPENBLAS=1` for BLAS acceleration (macOS uses Apple Accelerate automatically). Already have a local model folder or `.safetensors` file? Run `python3 tools/import_local_model.py --input <path>`. All defaults live in [`configs/default.conf`](./configs/default.conf); see `./llm --help` for options like `--shuffle`, `--grad-accum`, `--log-file`, and wildcard shards.

---

## Where to Look in the Code

Curious how a language model actually works? Each folder handles one clear job:

```text
llm/
│
├── src/nn/          The 7 core neural network layers (attention, embeddings, math)
├── src/model/       How those layers connect into GPT-2 + fast generation cache
├── src/train/       How the model learns, logs CSV metrics, and saves checkpoints safely
├── src/infer/       How the model chooses the next word when writing text
├── src/data/        Reading datasets and converting text to/from tokens
├── src/cli/         Command-line app (`train`, `generate`, `inspect`)
│
├── include/         Clean header files showing every module's public API
├── configs/         Editable training & generation settings (default.conf)
├── tools/           Helper scripts to prepare text or import models
└── tests/           Full test suite — run `make test` to verify everything
```

---

## References

- Inspired by [karpathy/llm.c](https://github.com/karpathy/llm.c)
- Model architecture: [OpenAI GPT-2](https://github.com/openai/gpt-2)
- License: [MIT](./LICENSE)
