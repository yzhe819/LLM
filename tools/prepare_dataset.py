#!/usr/bin/env python3
"""
Prepare a text file into karpathy/llm.c train/val `.bin` dataset shards.

Two tokenizer modes (both zero-dependency pure Python!):
  1. `--tokenizer byte` (default):
     256-token UTF-8 byte-level tokenizer — works completely offline in <1s,
     great for training a small GPT-2 model from scratch on any `.txt` file.
  2. `--tokenizer gpt2 --vocab-dir models/gpt2/raw`:
     Full GPT-2 BPE tokenizer matching pretrained HuggingFace GPT-2 models,
     used when fine-tuning an imported/online GPT-2 model on your own text.

Example:
  python3 tools/prepare_dataset.py --input data/sample.txt --out-dir data/sample_byte
  python3 tools/prepare_dataset.py --input my_book.txt --tokenizer gpt2 --vocab-dir models/gpt2/raw --out-dir data/book_gpt2
"""

from __future__ import annotations

import argparse
import os
import urllib.request

from bpe_tokenizer import ByteTokenizer, GPT2BPETokenizer
from constants import (
    DEFAULT_VAL_RATIO,
    MIN_DATASET_CHARS,
    MIN_DATASET_TOKENS,
    MIN_SPLIT_TOKENS,
    TINY_SHAKESPEARE_URL,
)
from llmc_format import write_llmc_dataset


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Tokenize a plain-text file into llm.c train.bin and val.bin shards."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="Path to local UTF-8 plain-text file")
    src.add_argument(
        "--download-shakespeare",
        action="store_true",
        help="Download Karpathy's Tiny Shakespeare (~1.1 MB) automatically",
    )
    parser.add_argument(
        "--out-dir",
        default="data/prepared",
        help="Output directory for train.bin, val.bin, and tokenizer.bin",
    )
    parser.add_argument(
        "--tokenizer",
        choices=("byte", "gpt2"),
        default="byte",
        help="Tokenizer mode: 'byte' (256 vocab, offline) or 'gpt2' (BPE matching HF GPT-2)",
    )
    parser.add_argument(
        "--vocab-dir",
        default=None,
        help="Directory with vocab.json + merges.txt (or tokenizer.json) when --tokenizer gpt2",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=DEFAULT_VAL_RATIO,
        help="Fraction of tokens reserved for val.bin",
    )

    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.download_shakespeare:
        input_path = os.path.join(args.out_dir, "tiny_shakespeare.txt")
        if not os.path.isfile(input_path):
            print(f"[DOWN]  Downloading Tiny Shakespeare -> {input_path}")
            urllib.request.urlretrieve(TINY_SHAKESPEARE_URL, input_path)
    else:
        input_path = args.input

    with open(input_path, "r", encoding="utf-8") as fp:
        text = fp.read()

    if len(text) < MIN_DATASET_CHARS:
        raise ValueError(f"Input text '{input_path}' is too short ({len(text)} chars).")

    if args.tokenizer == "byte":
        tok = ByteTokenizer()
        tokens = tok.encode(text)
    else:
        if not args.vocab_dir:
            raise ValueError("--tokenizer gpt2 requires --vocab-dir <dir with vocab.json & merges.txt>")
        tok = GPT2BPETokenizer.from_dir(args.vocab_dir)
        tokens = tok.encode(text)

    if len(tokens) < MIN_DATASET_TOKENS:
        raise ValueError(f"Encoded dataset has only {len(tokens)} tokens — need more text.")

    split_idx = int(len(tokens) * (1.0 - args.val_ratio))
    split_idx = max(MIN_SPLIT_TOKENS, min(len(tokens) - MIN_SPLIT_TOKENS, split_idx))

    train_tokens = tokens[:split_idx]
    val_tokens = tokens[split_idx:]

    train_path = os.path.join(args.out_dir, "train.bin")
    val_path = os.path.join(args.out_dir, "val.bin")
    tok_path = os.path.join(args.out_dir, "tokenizer.bin")

    n_train = write_llmc_dataset(train_path, train_tokens)
    n_val = write_llmc_dataset(val_path, val_tokens)
    tok.export_llmc(tok_path)

    print(f"[OK]    Prepared dataset from '{input_path}' ({args.tokenizer} tokenizer, vocab={tok.vocab_size}):")
    print(f"          train.bin     : {n_train:,} tokens -> {train_path}")
    print(f"          val.bin       : {n_val:,} tokens -> {val_path}")
    print(f"          tokenizer.bin : {tok.vocab_size} tokens -> {tok_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
