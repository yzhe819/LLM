"""Binary format I/O compatible with karpathy/llm.c (.bin models, tokenizers, and datasets)."""

from __future__ import annotations

import array
import json
import os
import struct
import sys
from dataclasses import dataclass
from typing import BinaryIO, Callable, Iterable, Optional, Sequence

from constants import (
    DEFAULT_MAX_SEQ_LEN,
    DEFAULT_VOCAB_ALIGN,
    DTYPE_ITEMSIZE,
    HDR_CHANNELS,
    HDR_MAGIC,
    HDR_MAX_SEQ_LEN,
    HDR_NUM_HEADS,
    HDR_NUM_LAYERS,
    HDR_PADDED_VOCAB,
    HDR_VERSION,
    HDR_VOCAB_SIZE,
    HEADER_INTS,
    INT32_BYTES,
    LLMC_DATA_MAGIC,
    LLMC_DATA_VERSION,
    LLMC_MODEL_MAGIC,
    LLMC_MODEL_VERSION,
    LLMC_MODEL_VERSION_V1,
    LLMC_TOKENIZER_MAGIC,
    LLMC_TOKENIZER_VERSION,
    MAX_TOKEN_BYTES,
    MLP_EXPANSION,
    QKV_FACTOR,
    UINT16_MAX,
)


@dataclass(frozen=True)
class GPT2Config:
    """Architecture parameters stored in an llm.c model header."""

    max_seq_len: int
    vocab_size: int
    num_layers: int
    num_heads: int
    channels: int
    padded_vocab_size: int

    @staticmethod
    def pad_vocab(vocab_size: int, align: int = DEFAULT_VOCAB_ALIGN) -> int:
        if align <= 1:
            return vocab_size
        return ((vocab_size + align - 1) // align) * align

    def total_parameters(self) -> int:
        vp = self.padded_vocab_size
        c = self.channels
        t = self.max_seq_len
        layers = self.num_layers
        per_layer = 12 * c * c + 13 * c
        return vp * c + t * c + 2 * c + layers * per_layer

    def summary(self) -> str:
        return (
            f"L={self.num_layers}, NH={self.num_heads}, C={self.channels}, "
            f"V={self.vocab_size} (padded={self.padded_vocab_size}), maxT={self.max_seq_len}"
        )


def parse_hf_gpt2_config(config_path: str, vocab_align: int = DEFAULT_VOCAB_ALIGN) -> GPT2Config:
    """Parse a HuggingFace GPT-2 config.json into a GPT2Config."""
    with open(config_path, "r", encoding="utf-8") as fp:
        cfg = json.load(fp)

    model_type = cfg.get("model_type", "gpt2")
    if model_type != "gpt2":
        print(f"[WARN]  config.json reports model_type='{model_type}' (expected 'gpt2').")

    vocab_size = int(cfg["vocab_size"])
    max_seq_len = int(cfg.get("n_positions") or cfg.get("n_ctx") or DEFAULT_MAX_SEQ_LEN)
    return GPT2Config(
        max_seq_len=max_seq_len,
        vocab_size=vocab_size,
        num_layers=int(cfg["n_layer"]),
        num_heads=int(cfg["n_head"]),
        channels=int(cfg["n_embd"]),
        padded_vocab_size=GPT2Config.pad_vocab(vocab_size, vocab_align),
    )


def _le_bytes_to_f32(raw: bytes | bytearray) -> array.array:
    arr = array.array("f")
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def bytes_to_f32_array(raw: bytes, dtype: str) -> array.array:
    """Convert raw little-endian F32, F16, or BF16 tensor bytes to a float32 array."""
    itemsize = DTYPE_ITEMSIZE.get(dtype)
    if itemsize is None:
        raise ValueError(f"Unsupported tensor dtype '{dtype}'")
    if len(raw) % itemsize != 0:
        raise ValueError(f"{dtype} buffer length {len(raw)} not divisible by {itemsize}")

    if dtype == "F32":
        return _le_bytes_to_f32(raw)

    if dtype == "BF16":
        # BF16 is the upper 16 bits of IEEE-754 float32; place into bytes [2, 3] of each 4-byte slot.
        padded = bytearray(len(raw) * 2)
        padded[2::4] = raw[0::2]
        padded[3::4] = raw[1::2]
        return _le_bytes_to_f32(padded)

    count = len(raw) // itemsize
    return array.array("f", struct.unpack(f"<{count}e", raw))


def f32_array_to_le_bytes(arr: array.array) -> bytes:
    """Serialize a float32 array to little-endian bytes."""
    if sys.byteorder != "little":
        arr = array.array("f", arr)
        arr.byteswap()
    return arr.tobytes()


def transpose_2d_f32(arr: array.array, rows: int, cols: int) -> array.array:
    """Transpose a flat (rows, cols) float32 matrix into (cols, rows)."""
    if len(arr) != rows * cols:
        raise ValueError(f"Cannot transpose length {len(arr)} as ({rows}, {cols})")

    out = array.array("f", [0.0]) * (rows * cols)
    for col in range(cols):
        out[col * rows : (col + 1) * rows] = arr[col::cols]
    return out


def pad_2d_rows_f32(arr: array.array, rows: int, target_rows: int, cols: int) -> array.array:
    """Zero-pad a (rows, cols) matrix to (target_rows, cols)."""
    if target_rows < rows:
        raise ValueError(f"target_rows ({target_rows}) < rows ({rows})")
    if target_rows == rows:
        return arr

    out = array.array("f", arr)
    pad_count = (target_rows - rows) * cols
    out.extend(array.array("f", [0.0]) * pad_count)
    return out


def _pack_header(fmt_char: str, *values: int) -> bytes:
    header = [0] * HEADER_INTS
    header[: len(values)] = values
    return struct.pack(f"<{HEADER_INTS}{fmt_char}", *header)


def _atomic_write(path: str, write_fn: Callable[[BinaryIO], None]) -> None:
    """Write via a temporary sibling file, fsync, and atomically rename into place."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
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
    get_tensor: Callable[[str], tuple[array.array, tuple[int, ...]]],
    transpose_conv1d: Optional[bool] = None,
) -> None:
    """
    Export GPT-2 weights in karpathy/llm.c v3 binary format:
      - Header: 256 x int32 (magic=20240326, version=3, maxT, V, L, NH, C, Vp)
      - Body: 16 parameter groups laid out tensor-major (all L layers contiguous per group)
    """
    c = config.channels
    num_layers = config.num_layers
    vocab_size = config.vocab_size
    padded_vocab = config.padded_vocab_size
    max_seq_len = config.max_seq_len

    # Auto-detect HuggingFace Conv1D orientation (in_dim, out_dim) vs PyTorch Linear (out_dim, in_dim).
    if transpose_conv1d is None:
        _, qkv_shape = get_tensor("h.0.attn.c_attn.weight")
        if qkv_shape == (c, QKV_FACTOR * c):
            transpose_conv1d = True
        elif qkv_shape == (QKV_FACTOR * c, c):
            transpose_conv1d = False
        else:
            raise ValueError(f"Unexpected h.0.attn.c_attn.weight shape {qkv_shape} for C={c}")

    def fetch(name: str, expected: tuple[int, ...], is_linear: bool = False) -> array.array:
        arr, shape = get_tensor(name)
        if is_linear and transpose_conv1d:
            out_dim, in_dim = expected
            if shape != (in_dim, out_dim):
                raise ValueError(f"Conv1D '{name}' shape {shape} != ({in_dim}, {out_dim})")
            return transpose_2d_f32(arr, in_dim, out_dim)
        if shape != expected:
            raise ValueError(f"Tensor '{name}' shape {shape} != {expected}")
        return arr

    # Tensor order matches ParameterTensors in include/model.h.
    layer_specs = (
        ("ln_1.weight", (c,), False),
        ("ln_1.bias", (c,), False),
        ("attn.c_attn.weight", (QKV_FACTOR * c, c), True),
        ("attn.c_attn.bias", (QKV_FACTOR * c,), False),
        ("attn.c_proj.weight", (c, c), True),
        ("attn.c_proj.bias", (c,), False),
        ("ln_2.weight", (c,), False),
        ("ln_2.bias", (c,), False),
        ("mlp.c_fc.weight", (MLP_EXPANSION * c, c), True),
        ("mlp.c_fc.bias", (MLP_EXPANSION * c,), False),
        ("mlp.c_proj.weight", (c, MLP_EXPANSION * c), True),
        ("mlp.c_proj.bias", (c,), False),
    )

    def _writer(fp: BinaryIO) -> None:
        header = _pack_header(
            "i",
            LLMC_MODEL_MAGIC,
            LLMC_MODEL_VERSION,
            max_seq_len,
            vocab_size,
            num_layers,
            config.num_heads,
            c,
            padded_vocab,
        )
        fp.write(header)

        wte = pad_2d_rows_f32(fetch("wte.weight", (vocab_size, c)), vocab_size, padded_vocab, c)
        fp.write(f32_array_to_le_bytes(wte))
        fp.write(f32_array_to_le_bytes(fetch("wpe.weight", (max_seq_len, c))))

        for suffix, shape, is_linear in layer_specs:
            for layer_idx in range(num_layers):
                tensor = fetch(f"h.{layer_idx}.{suffix}", shape, is_linear=is_linear)
                fp.write(f32_array_to_le_bytes(tensor))

        fp.write(f32_array_to_le_bytes(fetch("ln_f.weight", (c,))))
        fp.write(f32_array_to_le_bytes(fetch("ln_f.bias", (c,))))

    _atomic_write(output_path, _writer)


def read_llmc_model_header(path: str) -> GPT2Config:
    """Read and validate the 256-int32 header of an llm.c model .bin file."""
    header_bytes = HEADER_INTS * INT32_BYTES
    with open(path, "rb") as fp:
        raw = fp.read(header_bytes)
    if len(raw) != header_bytes:
        raise ValueError(f"File '{path}' is too small to be an llm.c model.")

    hdr = struct.unpack(f"<{HEADER_INTS}i", raw)
    magic = hdr[HDR_MAGIC]
    version = hdr[HDR_VERSION]
    if magic != LLMC_MODEL_MAGIC or version not in (LLMC_MODEL_VERSION_V1, LLMC_MODEL_VERSION):
        raise ValueError(f"Invalid llm.c model header in '{path}'")

    padded_vocab = hdr[HDR_PADDED_VOCAB] if version == LLMC_MODEL_VERSION else hdr[HDR_VOCAB_SIZE]
    cfg = GPT2Config(
        max_seq_len=hdr[HDR_MAX_SEQ_LEN],
        vocab_size=hdr[HDR_VOCAB_SIZE],
        num_layers=hdr[HDR_NUM_LAYERS],
        num_heads=hdr[HDR_NUM_HEADS],
        channels=hdr[HDR_CHANNELS],
        padded_vocab_size=padded_vocab,
    )

    dims = (cfg.max_seq_len, cfg.vocab_size, cfg.num_layers, cfg.num_heads, cfg.channels)
    if min(dims) <= 0 or cfg.channels % cfg.num_heads != 0 or cfg.padded_vocab_size < cfg.vocab_size:
        raise ValueError(f"Invalid GPT-2 config header in '{path}': {cfg.summary()}")
    return cfg


def write_llmc_tokenizer(output_path: str, token_bytes: Sequence[bytes], eot_token: int) -> None:
    """Write a karpathy/llm.c v2 tokenizer.bin file."""
    def _writer(fp: BinaryIO) -> None:
        header = _pack_header(
            "I",
            LLMC_TOKENIZER_MAGIC,
            LLMC_TOKENIZER_VERSION,
            len(token_bytes),
            eot_token,
        )
        fp.write(header)
        for idx, piece in enumerate(token_bytes):
            if len(piece) > MAX_TOKEN_BYTES:
                raise ValueError(f"Token {idx} exceeds {MAX_TOKEN_BYTES} bytes")
            fp.write(struct.pack("<B", len(piece)))
            fp.write(piece)

    _atomic_write(output_path, _writer)


def write_llmc_dataset(output_path: str, token_ids: Iterable[int]) -> int:
    """Write a karpathy/llm.c v1 uint16 dataset shard (.bin) and return token count."""
    tokens = array.array("H")
    for token_id in token_ids:
        if token_id < 0 or token_id > UINT16_MAX:
            raise ValueError(f"Token ID {token_id} out of uint16 range [0, {UINT16_MAX}]")
        tokens.append(token_id)

    if sys.byteorder != "little":
        tokens.byteswap()

    def _writer(fp: BinaryIO) -> None:
        header = _pack_header("i", LLMC_DATA_MAGIC, LLMC_DATA_VERSION, len(tokens))
        fp.write(header)
        fp.write(tokens.tobytes())

    _atomic_write(output_path, _writer)
    return len(tokens)
