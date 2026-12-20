#!/usr/bin/env python3
"""Tokenize plain text into karpathy/llm.c train.bin, val.bin, and tokenizer.bin shards."""

from __future__ import annotations

import argparse
import os
from typing import Optional

from bpe_tokenizer import ByteTokenizer, GPT2BPETokenizer
from constants import (
    DEFAULT_PREPARED_DATA_DIR,
    DEFAULT_VAL_RATIO,
    MIN_DATASET_CHARS,
    MIN_DATASET_TOKENS,
    MIN_SPLIT_TOKENS,
    TINY_SHAKESPEARE_FILENAME,
    TINY_SHAKESPEARE_URL,
    TOKENIZER_BIN_FILENAME,
    TRAIN_BIN_FILENAME,
    VAL_BIN_FILENAME,
)
from http_utils import download_file
from llmc_format import write_llmc_dataset


def _validate_val_ratio(val_ratio: float) -> None:
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"--val-ratio must be strictly in (0, 1), got {val_ratio}")


def _build_dataset_tokenizer(
    tokenizer_kind: str,
    vocab_dir: Optional[str],
) -> ByteTokenizer | GPT2BPETokenizer:
    if tokenizer_kind == "byte":
        return ByteTokenizer()
    if tokenizer_kind == "gpt2":
        if not vocab_dir:
            raise ValueError("--tokenizer gpt2 requires --vocab-dir")
        return GPT2BPETokenizer.from_dir(vocab_dir)
    raise ValueError(f"Unsupported tokenizer '{tokenizer_kind}' (expected 'byte' or 'gpt2')")


def prepare_dataset(
    input_path: str,
    out_dir: str,
    tokenizer_kind: str = "byte",
    vocab_dir: Optional[str] = None,
    val_ratio: float = DEFAULT_VAL_RATIO,
) -> tuple[int, int]:
    """Encode input_path into train.bin, val.bin, and tokenizer.bin and return token counts."""
    _validate_val_ratio(val_ratio)
    os.makedirs(out_dir, exist_ok=True)

    with open(input_path, "r", encoding="utf-8") as text_file:
        text = text_file.read()
    if len(text) < MIN_DATASET_CHARS:
        raise ValueError(f"Input text '{input_path}' is too short ({len(text)} chars).")

    tokenizer = _build_dataset_tokenizer(tokenizer_kind, vocab_dir)
    token_ids = tokenizer.encode(text)
    if len(token_ids) < MIN_DATASET_TOKENS:
        raise ValueError(f"Encoded dataset has only {len(token_ids)} tokens — need more text.")

    raw_split = int(len(token_ids) * (1.0 - val_ratio))
    split_index = max(MIN_SPLIT_TOKENS, min(len(token_ids) - MIN_SPLIT_TOKENS, raw_split))

    train_output_path = os.path.join(out_dir, TRAIN_BIN_FILENAME)
    val_output_path = os.path.join(out_dir, VAL_BIN_FILENAME)
    tokenizer_output_path = os.path.join(out_dir, TOKENIZER_BIN_FILENAME)

    num_train_tokens = write_llmc_dataset(train_output_path, token_ids[:split_index])
    num_val_tokens = write_llmc_dataset(val_output_path, token_ids[split_index:])
    tokenizer.export_llmc(tokenizer_output_path)

    print(
        f"[OK]    Prepared '{input_path}' ({tokenizer_kind}, vocab={tokenizer.vocab_size}): "
        f"train={num_train_tokens:,}, val={num_val_tokens:,} -> {out_dir}"
    )
    return num_train_tokens, num_val_tokens


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Tokenize text into llm.c train/val .bin shards."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="Local UTF-8 plain-text file")
    source.add_argument(
        "--download-shakespeare",
        action="store_true",
        help="Download Tiny Shakespeare corpus before tokenizing",
    )
    parser.add_argument("--out-dir", default=DEFAULT_PREPARED_DATA_DIR)
    parser.add_argument("--tokenizer", choices=("byte", "gpt2"), default="byte")
    parser.add_argument("--vocab-dir", default=None)
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO)
    args = parser.parse_args()

    _validate_val_ratio(args.val_ratio)
    os.makedirs(args.out_dir, exist_ok=True)
    if args.download_shakespeare:
        input_path = os.path.join(args.out_dir, TINY_SHAKESPEARE_FILENAME)
        download_file(TINY_SHAKESPEARE_URL, input_path)
    else:
        input_path = args.input

    prepare_dataset(
        input_path=input_path,
        out_dir=args.out_dir,
        tokenizer_kind=args.tokenizer,
        vocab_dir=args.vocab_dir,
        val_ratio=args.val_ratio,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
