"""
Binary format specification for karpathy/llm.c compatibility.

Single source of truth for reading and writing:
  1. Model weights  (.bin) : magic 20240326, version 3 (FP32, 16 tensors)
  2. Tokenizer      (.bin) : magic 20240328, version 2 (uint8 len + bytes)
  3. Dataset shards (.bin) : magic 20240520, version 1 (uint16 token IDs)

Zero external dependencies (pure Python 3 standard library).
"""

from __future__ import annotations

import array
import os
import struct
import sys
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

LLMC_MODEL_MAGIC = 20240326
LLMC_MODEL_VERSION = 3

LLMC_TOKENIZER_MAGIC = 20240328
LLMC_TOKENIZER_VERSION = 2

LLMC_DATA_MAGIC = 20240520
LLMC_DATA_VERSION = 1

HEADER_INTS = 256


@dataclass(frozen=True)
class GPT2Config:
    max_seq_len: int
    vocab_size: int
    num_layers: int
    num_heads: int
    channels: int
    padded_vocab_size: int

    @staticmethod
    def pad_vocab(vocab_size: int, align: int = 128) -> int:
        if align <= 1:
            return vocab_size
        return ((vocab_size + align - 1) // align) * align

    def total_parameters(self) -> int:
        vp = self.padded_vocab_size
        c = self.channels
        t = self.max_seq_len
        l = self.num_layers
        return (
            vp * c                  # wte
            + t * c                 # wpe
            + l * c                 # ln1w
            + l * c                 # ln1b
            + l * (3 * c) * c       # qkvw
            + l * (3 * c)           # qkvb
            + l * c * c             # attprojw
            + l * c                 # attprojb
            + l * c                 # ln2w
            + l * c                 # ln2b
            + l * (4 * c) * c       # fcw
            + l * (4 * c)           # fcb
            + l * c * (4 * c)       # fcprojw
            + l * c                 # fcprojb
            + c                     # lnfw
            + c                     # lnfb
        )


def bytes_to_f32_array(raw: bytes, dtype: str) -> array.array:
    """Convert raw little-endian bytes (F32, BF16, or F16) into an array('f')."""
    if dtype == "F32":
        arr = array.array("f")
        arr.frombytes(raw)
        if sys.byteorder != "little":
            arr.byteswap()
        return arr

    if dtype == "BF16":
        # Fast C-level strided copy: BF16 bytes sit in the upper 16 bits of IEEE FP32.
        out = bytearray(len(raw) * 2)
        out[2::4] = raw[0::2]
        out[3::4] = raw[1::2]
        arr = array.array("f")
        arr.frombytes(out)
        if sys.byteorder != "little":
            arr.byteswap()
        return arr

    if dtype == "F16":
        count = len(raw) // 2
        values = struct.unpack(f"<{count}e", raw)
        return array.array("f", values)

    raise ValueError(f"Unsupported tensor dtype '{dtype}' (supported: F32, BF16, F16)")


def f32_array_to_le_bytes(arr: array.array) -> bytes:
    """Serialize an array('f') as little-endian raw bytes."""
    if sys.byteorder != "little":
        copy = array.array("f", arr)
        copy.byteswap()
        return copy.tobytes()
    return arr.tobytes()


def transpose_2d_f32(arr: array.array, rows: int, cols: int) -> array.array:
    """
    Fast pure-Python 2D float32 transpose: (rows, cols) -> (cols, rows).
    Uses C-level strided slicing on array('f') so large GPT-2 matrices transpose in ms.
    """
    if len(arr) != rows * cols:
        raise ValueError(f"Cannot transpose length {len(arr)} as ({rows}, {cols})")
    out = array.array("f", [0.0]) * (rows * cols)
    for col in range(cols):
        out[col * rows : (col + 1) * rows] = arr[col::cols]
    return out


def pad_2d_rows_f32(arr: array.array, rows: int, target_rows: int, cols: int) -> array.array:
    """Zero-pad rows of a (rows, cols) matrix up to (target_rows, cols)."""
    if target_rows < rows:
        raise ValueError(f"target_rows ({target_rows}) < rows ({rows})")
    if target_rows == rows:
        return arr
    pad_count = (target_rows - rows) * cols
    out = array.array("f", arr)
    out.extend(array.array("f", [0.0]) * pad_count)
    return out


def _atomic_write(path: str, write_fn: Callable) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = path + ".tmp"
    try:
        with open(tmp_path, "wb") as fp:
            write_fn(fp)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def write_llmc_model(
    output_path: str,
    config: GPT2Config,
    get_tensor: Callable[[str], Tuple[array.array, Tuple[int, ...]]],
    transpose_conv1d: Optional[bool] = None,
) -> None:
    """
    Write a GPT-2 model into karpathy/llm.c v3 binary format (.bin).

    `get_tensor(suffix)` resolves a tensor by its canonical GPT-2 suffix, e.g.:
      - "wte.weight", "wpe.weight", "ln_f.weight", "ln_f.bias"
      - "h.{i}.ln_1.weight", "h.{i}.attn.c_attn.weight", ...
    and returns (float32_array, shape_tuple).

    If `transpose_conv1d` is None, automatically detects HuggingFace Conv1D
    orientation (C, 3*C) vs PyTorch nn.Linear orientation (3*C, C).
    """
    c = config.channels
    l = config.num_layers
    v = config.vocab_size
    vp = config.padded_vocab_size
    max_t = config.max_seq_len

    # Auto-detect whether attention/MLP weights are stored in HF Conv1D (in, out) layout
    if transpose_conv1d is None:
        _, sample_shape = get_tensor("h.0.attn.c_attn.weight")
        if sample_shape == (c, 3 * c):
            transpose_conv1d = True
        elif sample_shape == (3 * c, c):
            transpose_conv1d = False
        else:
            raise ValueError(
                f"Unexpected h.0.attn.c_attn.weight shape {sample_shape} for channels={c}"
            )

    def fetch_1d(name: str, expected_len: int) -> array.array:
        arr, shape = get_tensor(name)
        if shape != (expected_len,):
            raise ValueError(f"Tensor '{name}' has shape {shape}, expected ({expected_len},)")
        return arr

    def fetch_linear(name: str, out_dim: int, in_dim: int) -> array.array:
        arr, shape = get_tensor(name)
        if transpose_conv1d:
            if shape != (in_dim, out_dim):
                raise ValueError(
                    f"Conv1D tensor '{name}' has shape {shape}, expected ({in_dim}, {out_dim})"
                )
            return transpose_2d_f32(arr, in_dim, out_dim)
        if shape != (out_dim, in_dim):
            raise ValueError(
                f"Linear tensor '{name}' has shape {shape}, expected ({out_dim}, {in_dim})"
            )
        return arr

    def _writer(fp) -> None:
        header = [0] * HEADER_INTS
        header[0] = LLMC_MODEL_MAGIC
        header[1] = LLMC_MODEL_VERSION
        header[2] = max_t
        header[3] = v
        header[4] = l
        header[5] = config.num_heads
        header[6] = c
        header[7] = vp
        fp.write(struct.pack(f"<{HEADER_INTS}i", *header))

        # 0. wte: (V, C) padded to (Vp, C)
        wte, wte_shape = get_tensor("wte.weight")
        if wte_shape != (v, c):
            raise ValueError(f"wte.weight has shape {wte_shape}, expected ({v}, {c})")
        wte_padded = pad_2d_rows_f32(wte, v, vp, c)
        fp.write(f32_array_to_le_bytes(wte_padded))

        # 1. wpe: (maxT, C)
        wpe, wpe_shape = get_tensor("wpe.weight")
        if wpe_shape != (max_t, c):
            raise ValueError(f"wpe.weight has shape {wpe_shape}, expected ({max_t}, {c})")
        fp.write(f32_array_to_le_bytes(wpe))

        # 2-13. Transformer block tensors in exact llm.c ParameterTensors order
        for i in range(l):
            fp.write(f32_array_to_le_bytes(fetch_1d(f"h.{i}.ln_1.weight", c)))
        for i in range(l):
            fp.write(f32_array_to_le_bytes(fetch_1d(f"h.{i}.ln_1.bias", c)))
        for i in range(l):
            fp.write(f32_array_to_le_bytes(fetch_linear(f"h.{i}.attn.c_attn.weight", 3 * c, c)))
        for i in range(l):
            fp.write(f32_array_to_le_bytes(fetch_1d(f"h.{i}.attn.c_attn.bias", 3 * c)))
        for i in range(l):
            fp.write(f32_array_to_le_bytes(fetch_linear(f"h.{i}.attn.c_proj.weight", c, c)))
        for i in range(l):
            fp.write(f32_array_to_le_bytes(fetch_1d(f"h.{i}.attn.c_proj.bias", c)))
        for i in range(l):
            fp.write(f32_array_to_le_bytes(fetch_1d(f"h.{i}.ln_2.weight", c)))
        for i in range(l):
            fp.write(f32_array_to_le_bytes(fetch_1d(f"h.{i}.ln_2.bias", c)))
        for i in range(l):
            fp.write(f32_array_to_le_bytes(fetch_linear(f"h.{i}.mlp.c_fc.weight", 4 * c, c)))
        for i in range(l):
            fp.write(f32_array_to_le_bytes(fetch_1d(f"h.{i}.mlp.c_fc.bias", 4 * c)))
        for i in range(l):
            fp.write(f32_array_to_le_bytes(fetch_linear(f"h.{i}.mlp.c_proj.weight", c, 4 * c)))
        for i in range(l):
            fp.write(f32_array_to_le_bytes(fetch_1d(f"h.{i}.mlp.c_proj.bias", c)))

        # 14-15. Final LayerNorm
        fp.write(f32_array_to_le_bytes(fetch_1d("ln_f.weight", c)))
        fp.write(f32_array_to_le_bytes(fetch_1d("ln_f.bias", c)))

    _atomic_write(output_path, _writer)


def read_llmc_model_header(path: str) -> GPT2Config:
    """Validate and read the header of a karpathy/llm.c .bin model file."""
    with open(path, "rb") as fp:
        raw = fp.read(HEADER_INTS * 4)
    if len(raw) != HEADER_INTS * 4:
        raise ValueError(f"File '{path}' is too small to be an llm.c model.")
    header = struct.unpack(f"<{HEADER_INTS}i", raw)
    if header[0] != LLMC_MODEL_MAGIC:
        raise ValueError(f"Bad magic in '{path}': got {header[0]}, expected {LLMC_MODEL_MAGIC}")
    version = header[1]
    if version not in (1, LLMC_MODEL_VERSION):
        raise ValueError(f"Unsupported llm.c model version {version} in '{path}'")
    vp = header[7] if version == 3 else header[3]
    return GPT2Config(
        max_seq_len=header[2],
        vocab_size=header[3],
        num_layers=header[4],
        num_heads=header[5],
        channels=header[6],
        padded_vocab_size=vp,
    )


def write_llmc_tokenizer(output_path: str, token_bytes: Sequence[bytes], eot_token: int) -> None:
    """Write a karpathy/llm.c v2 tokenizer.bin file."""
    n = len(token_bytes)

    def _writer(fp) -> None:
        header = [0] * HEADER_INTS
        header[0] = LLMC_TOKENIZER_MAGIC
        header[1] = LLMC_TOKENIZER_VERSION
        header[2] = n
        header[3] = eot_token
        fp.write(struct.pack(f"<{HEADER_INTS}I", *header))
        for idx, piece in enumerate(token_bytes):
            if len(piece) >= 256:
                raise ValueError(f"Token {idx} exceeds 255 bytes (len={len(piece)})")
            fp.write(struct.pack("<B", len(piece)))
            fp.write(piece)

    _atomic_write(output_path, _writer)


def write_llmc_dataset(output_path: str, token_ids: Iterable[int]) -> int:
    """Write token IDs into a karpathy/llm.c v1 uint16 dataset shard (.bin)."""
    tokens = array.array("H")
    for tid in token_ids:
        if tid < 0 or tid > 65535:
            raise ValueError(f"Token ID {tid} out of uint16 range [0, 65535]")
        tokens.append(tid)
    if sys.byteorder != "little":
        tokens.byteswap()
    count = len(tokens)

    def _writer(fp) -> None:
        header = [0] * HEADER_INTS
        header[0] = LLMC_DATA_MAGIC
        header[1] = LLMC_DATA_VERSION
        header[2] = count
        fp.write(struct.pack(f"<{HEADER_INTS}i", *header))
        fp.write(tokens.tobytes())

    _atomic_write(output_path, _writer)
    return count
