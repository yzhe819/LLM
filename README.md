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

## Try It in 2 Minutes

### 1. Build

```bash
make                # macOS uses Apple Accelerate automatically; on Linux use `make USE_OPENBLAS=1`
```

### 2. Train on the Sample Text

```bash
# Turn the included sample text into training data
python3 tools/prepare_dataset.py --input data/sample.txt --out-dir data/sample_byte

# Start training (press Ctrl+C anytime to pause and save; supports wildcards, --shuffle, --grad-accum, --log-file)
./llm train --config configs/default.conf --init-scratch \
    --train-data data/sample_byte/train.bin \
    --tokenizer data/sample_byte/tokenizer.bin \
    --shuffle --grad-accum 2 --log-file checkpoints/train.csv \
    --steps 0 --checkpoint checkpoints/sample.ckpt
```

Want to continue later? Pick up right where you stopped:

```bash
./llm train --resume checkpoints/sample.ckpt \
    --train-data data/sample_byte/train.bin \
    --steps 200 --checkpoint checkpoints/sample.ckpt
```

### 3. Generate Text

```bash
./llm generate --model checkpoints/sample.ckpt \
    --tokenizer data/sample_byte/tokenizer.bin \
    --prompt "Once upon a time"
```

### Or Try a Real Pretrained GPT-2

```bash
# Download OpenAI GPT-2 automatically (uses built-in Python only)
python3 tools/import_online_model.py --hf-model gpt2 --out-dir models/gpt2

# Generate text from it
./llm generate --model models/gpt2/model.bin \
    --tokenizer models/gpt2/tokenizer.bin \
    --merges models/gpt2/raw/merges.txt \
    --prompt "The meaning of life is"
```

> Already have a local model folder or `.safetensors` file? Use `python3 tools/import_local_model.py --input <path> --out-dir models/my_model`.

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
