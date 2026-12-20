"""Shared Python test bootstrap and synthetic HuggingFace/llm.c fixture builders."""

from __future__ import annotations

import array
import json
import math
import os
import struct
import sys
from typing import Iterable, Mapping, Sequence

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(TESTS_DIR)
TOOLS_DIR = os.path.join(ROOT_DIR, "tools")
LLM_BIN_PATH = os.path.join(ROOT_DIR, "llm")
PARITY_BIN_PATH = os.path.join(ROOT_DIR, "build", "tests", "gpt2_parity_runner")
SAMPLE_TEXT_PATH = os.path.join(ROOT_DIR, "data", "sample.txt")

for _search_dir in (TOOLS_DIR, ROOT_DIR):
    if _search_dir not in sys.path:
        sys.path.insert(0, _search_dir)

from bpe_tokenizer import bytes_to_unicode
from constants import (
    BYTE_VOCAB_SIZE,
    GPT2_BLOCK_TENSOR_SPECS,
    GPT2_EOT_TOKEN_STR,
    MERGES_TXT_FILENAME,
    STRUCT_LE_UINT64,
    VOCAB_JSON_FILENAME,
)
from llmc_format import encode_float32_array_le, encode_float32_to_bf16_bytes

SafetensorsSpecMap = Mapping[str, tuple[str, Sequence[int], bytes]]

_BF16_SYNTHETIC_SUFFIXES = frozenset({"attn.c_attn.weight", "mlp.c_proj.weight"})


def floats_to_le_bytes(values: Iterable[float]) -> bytes:
    """Pack an iterable of floats into little-endian IEEE-754 float32 bytes."""
    return encode_float32_array_le(array.array("f", values))


def floats_to_bf16_bytes(values: Sequence[float]) -> bytes:
    """Pack a sequence of floats into little-endian IEEE-754 BF16 bytes."""
    return encode_float32_to_bf16_bytes(values)


def write_safetensors_fixture(output_path: str, tensors: SafetensorsSpecMap) -> None:
    """Write a minimal HuggingFace .safetensors binary fixture from (dtype, shape, raw_bytes)."""
    header: dict[str, dict[str, object]] = {}
    body = bytearray()
    for name, (dtype, shape, raw_bytes) in tensors.items():
        start_offset = len(body)
        body.extend(raw_bytes)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [start_offset, len(body)],
        }

    header_bytes = json.dumps(header).encode("utf-8")
    with open(output_path, "wb") as file_handle:
        file_handle.write(struct.pack(STRUCT_LE_UINT64, len(header_bytes)))
        file_handle.write(header_bytes)
        file_handle.write(body)


def write_tiny_gpt2_vocab(
    directory: str,
    include_world_merges: bool = False,
) -> tuple[str, str]:
    """Write a miniature byte-level GPT-2 vocab.json and merges.txt pair into directory."""
    os.makedirs(directory, exist_ok=True)
    byte_to_unicode = bytes_to_unicode()
    unicode_space = byte_to_unicode[ord(" ")]

    vocab = {byte_to_unicode[byte_val]: byte_val for byte_val in range(BYTE_VOCAB_SIZE)}
    vocab[byte_to_unicode[ord("h")] + byte_to_unicode[ord("e")]] = 256
    vocab[byte_to_unicode[ord("l")] + byte_to_unicode[ord("l")]] = 257
    vocab["hell"] = 258

    merge_lines = [
        "#version: 0.2",
        "h e",
        "l l",
        "he ll",
    ]
    if include_world_merges:
        vocab[f"{unicode_space}world"] = 259
        vocab[GPT2_EOT_TOKEN_STR] = 260
        merge_lines.extend(
            [
                f"{unicode_space} w",
                f"{unicode_space}w o",
                f"{unicode_space}wo r",
                f"{unicode_space}wor l",
                f"{unicode_space}worl d",
            ]
        )
    else:
        vocab[GPT2_EOT_TOKEN_STR] = 259

    vocab_path = os.path.join(directory, VOCAB_JSON_FILENAME)
    merges_path = os.path.join(directory, MERGES_TXT_FILENAME)
    with open(vocab_path, "w", encoding="utf-8") as file_handle:
        json.dump(vocab, file_handle)
    with open(merges_path, "w", encoding="utf-8") as file_handle:
        file_handle.write("\n".join(merge_lines) + "\n")
    return vocab_path, merges_path


def build_tiny_hf_tensors(
    vocab_size: int = 260,
    num_layers: int = 2,
    channels: int = 16,
    max_seq_len: int = 32,
    conv1d: bool = True,
    prefix: str = "",
) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    """Build a mixed F32/BF16 synthetic GPT-2 safetensors dictionary for importer tests."""
    wte_values = [0.01] * (vocab_size * channels)
    wpe_values = [0.02] * (max_seq_len * channels)
    norm_ones = [1.0] * channels
    norm_zeros = [0.0] * channels

    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        f"{prefix}wte.weight": ("F32", (vocab_size, channels), floats_to_le_bytes(wte_values)),
        f"{prefix}wpe.weight": (
            "BF16",
            (max_seq_len, channels),
            floats_to_bf16_bytes(wpe_values),
        ),
        f"{prefix}ln_f.weight": ("F32", (channels,), floats_to_le_bytes(norm_ones)),
        f"{prefix}ln_f.bias": ("F32", (channels,), floats_to_le_bytes(norm_zeros)),
    }

    for layer_idx in range(num_layers):
        for spec in GPT2_BLOCK_TENSOR_SPECS:
            shape = spec.conv1d_shape(channels) if conv1d else spec.linear_shape(channels)
            element_count = math.prod(shape)
            if spec.is_norm_weight:
                fill_value = 1.0
            elif spec.is_linear:
                fill_value = 0.01
            else:
                fill_value = 0.0

            values = [fill_value] * element_count
            use_bf16 = spec.suffix in _BF16_SYNTHETIC_SUFFIXES
            dtype = "BF16" if use_bf16 else "F32"
            encoded = floats_to_bf16_bytes(values) if use_bf16 else floats_to_le_bytes(values)
            tensors[f"{prefix}h.{layer_idx}.{spec.suffix}"] = (dtype, shape, encoded)

    return tensors
