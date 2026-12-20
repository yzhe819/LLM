#!/usr/bin/env python3
"""Tokenize plain text into karpathy/llm.c train.bin, val.bin, and tokenizer.bin shards."""

from __future__ import annotations

import argparse
import os

from bpe_tokenizer import ByteTokenizer, GPT2BPETokenizer
from constants import (
    DEFAULT_VAL_RATIO,
    MIN_DATASET_CHARS,
    MIN_DATASET_TOKENS,
    MIN_SPLIT_TOKENS,
    TINY_SHAKESPEARE_URL,
)
from import_online_model import download_file
from llmc_format import write_llmc_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Tokenize text into llm.c train/val .bin shards.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="Local UTF-8 plain-text file")
    source.add_argument("--download-shakespeare", action="store_true", help="Download Tiny Shakespeare")
    parser.add_argument("--out-dir", default="data/prepared")
    parser.add_argument("--tokenizer", choices=("byte", "gpt2"), default="byte")
    parser.add_argument("--vocab-dir", default=None)
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO)
    args = parser.parse_args()

    if not (0.0 < args.val_ratio < 1.0):
        raise ValueError(f"--val-ratio must be strictly in (0, 1), got {args.val_ratio}")

    os.makedirs(args.out_dir, exist_ok=True)
    if args.download_shakespeare:
        input_path = os.path.join(args.out_dir, "tiny_shakespeare.txt")
        download_file(TINY_SHAKESPEARE_URL, input_path)
    else:
        input_path = args.input

    with open(input_path, "r", encoding="utf-8") as fp:
        text = fp.read()
    if len(text) < MIN_DATASET_CHARS:
        raise ValueError(f"Input text '{input_path}' is too short ({len(text)} chars).")

    if args.tokenizer == "byte":
        tokenizer = ByteTokenizer()
    else:
        if not args.vocab_dir:
            raise ValueError("--tokenizer gpt2 requires --vocab-dir")
        tokenizer = GPT2BPETokenizer.from_dir(args.vocab_dir)

    tokens = tokenizer.encode(text)
    if len(tokens) < MIN_DATASET_TOKENS:
        raise ValueError(f"Encoded dataset has only {len(tokens)} tokens — need more text.")

    raw_split = int(len(tokens) * (1.0 - args.val_ratio))
    split_index = max(MIN_SPLIT_TOKENS, min(len(tokens) - MIN_SPLIT_TOKENS, raw_split))

    train_path = os.path.join(args.out_dir, "train.bin")
    val_path = os.path.join(args.out_dir, "val.bin")
    tok_path = os.path.join(args.out_dir, "tokenizer.bin")

    n_train = write_llmc_dataset(train_path, tokens[:split_index])
    n_val = write_llmc_dataset(val_path, tokens[split_index:])
    tokenizer.export_llmc(tok_path)

    print(
        f"[OK]    Prepared '{input_path}' ({args.tokenizer}, vocab={tokenizer.vocab_size}): "
        f"train={n_train:,}, val={n_val:,} -> {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
