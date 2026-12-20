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
    DEFAULT_MAX_SEQ_LEN, DEFAULT_VOCAB_ALIGN, DTYPE_ITEMSIZE,
    HDR_CHANNELS, HDR_MAGIC, HDR_MAX_SEQ_LEN, HDR_NUM_HEADS, HDR_NUM_LAYERS,
    HDR_PADDED_VOCAB, HDR_VERSION, HDR_VOCAB_SIZE, HEADER_INTS, INT32_BYTES,
    LLMC_DATA_MAGIC, LLMC_DATA_VERSION, LLMC_MODEL_MAGIC, LLMC_MODEL_VERSION,
    LLMC_MODEL_VERSION_V1, LLMC_TOKENIZER_MAGIC, LLMC_TOKENIZER_VERSION,
    MAX_TOKEN_BYTES, MLP_EXPANSION, QKV_FACTOR, UINT16_MAX,
)


@dataclass(frozen=True)
class GPT2Config:
    max_seq_len: int
    vocab_size: int
    num_layers: int
    num_heads: int
    channels: int
    padded_vocab_size: int

    @staticmethod
    def pad_vocab(vocab_size: int, align: int = DEFAULT_VOCAB_ALIGN) -> int:
        return vocab_size if align <= 1 else ((vocab_size + align - 1) // align) * align

    def total_parameters(self) -> int:
        vp, c, t, l = self.padded_vocab_size, self.channels, self.max_seq_len, self.num_layers
        return vp * c + t * c + 2 * c + l * (12 * c * c + 13 * c)

    def summary(self) -> str:
        return (f"L={self.num_layers}, NH={self.num_heads}, C={self.channels}, "
                f"V={self.vocab_size} (padded={self.padded_vocab_size}), maxT={self.max_seq_len}")


def parse_hf_gpt2_config(config_path: str, vocab_align: int = DEFAULT_VOCAB_ALIGN) -> GPT2Config:
    with open(config_path, "r", encoding="utf-8") as fp:
        cfg = json.load(fp)
    if cfg.get("model_type", "gpt2") != "gpt2":
        print(f"[WARN]  config.json reports model_type='{cfg.get('model_type')}' (expected 'gpt2').")
    v = int(cfg["vocab_size"])
    return GPT2Config(
        max_seq_len=int(cfg.get("n_positions") or cfg.get("n_ctx") or DEFAULT_MAX_SEQ_LEN),
        vocab_size=v, num_layers=int(cfg["n_layer"]), num_heads=int(cfg["n_head"]),
        channels=int(cfg["n_embd"]), padded_vocab_size=GPT2Config.pad_vocab(v, vocab_align),
    )


def _le_f32(raw: bytes | bytearray) -> array.array:
    arr = array.array("f")
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def bytes_to_f32_array(raw: bytes, dtype: str) -> array.array:
    itemsize = DTYPE_ITEMSIZE.get(dtype)
    if itemsize is None:
        raise ValueError(f"Unsupported tensor dtype '{dtype}'")
    if len(raw) % itemsize != 0:
        raise ValueError(f"{dtype} buffer length {len(raw)} not divisible by {itemsize}")
    if dtype == "F32":
        return _le_f32(raw)
    if dtype == "BF16":
        out = bytearray(len(raw) * 2)
        out[2::4], out[3::4] = raw[0::2], raw[1::2]
        return _le_f32(out)
    return array.array("f", struct.unpack(f"<{len(raw) // itemsize}e", raw))


def f32_array_to_le_bytes(arr: array.array) -> bytes:
    if sys.byteorder != "little":
        arr = array.array("f", arr)
        arr.byteswap()
    return arr.tobytes()


def transpose_2d_f32(arr: array.array, rows: int, cols: int) -> array.array:
    if len(arr) != rows * cols:
        raise ValueError(f"Cannot transpose length {len(arr)} as ({rows}, {cols})")
    out = array.array("f", [0.0]) * (rows * cols)
    for col in range(cols):
        out[col * rows : (col + 1) * rows] = arr[col::cols]
    return out


def pad_2d_rows_f32(arr: array.array, rows: int, target_rows: int, cols: int) -> array.array:
    if target_rows < rows:
        raise ValueError(f"target_rows ({target_rows}) < rows ({rows})")
    if target_rows == rows:
        return arr
    out = array.array("f", arr)
    out.extend(array.array("f", [0.0]) * ((target_rows - rows) * cols))
    return out


def _pack_header(fmt: str, *values: int) -> bytes:
    hdr = [0] * HEADER_INTS
    hdr[: len(values)] = values
    return struct.pack(f"<{HEADER_INTS}{fmt}", *hdr)


def _atomic_write(path: str, write_fn: Callable[[BinaryIO], None]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as fp:
            write_fn(fp)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def write_llmc_model(
    output_path: str,
    config: GPT2Config,
    get_tensor: Callable[[str], tuple[array.array, tuple[int, ...]]],
    transpose_conv1d: Optional[bool] = None,
) -> None:
    c, l, v, vp, max_t = (
        config.channels, config.num_layers, config.vocab_size,
        config.padded_vocab_size, config.max_seq_len,
    )
    if transpose_conv1d is None:
        _, sh = get_tensor("h.0.attn.c_attn.weight")
        if sh == (c, QKV_FACTOR * c):
            transpose_conv1d = True
        elif sh == (QKV_FACTOR * c, c):
            transpose_conv1d = False
        else:
            raise ValueError(f"Unexpected h.0.attn.c_attn.weight shape {sh} for C={c}")

    def fetch(name: str, expected: tuple[int, ...], linear: bool = False) -> array.array:
        arr, shape = get_tensor(name)
        if linear and transpose_conv1d:
            out_d, in_d = expected
            if shape != (in_d, out_d):
                raise ValueError(f"Conv1D '{name}' shape {shape} != ({in_d}, {out_d})")
            return transpose_2d_f32(arr, in_d, out_d)
        if shape != expected:
            raise ValueError(f"Tensor '{name}' shape {shape} != {expected}")
        return arr

    layer_specs = (
        ("ln_1.weight", (c,), False), ("ln_1.bias", (c,), False),
        ("attn.c_attn.weight", (QKV_FACTOR * c, c), True), ("attn.c_attn.bias", (QKV_FACTOR * c,), False),
        ("attn.c_proj.weight", (c, c), True), ("attn.c_proj.bias", (c,), False),
        ("ln_2.weight", (c,), False), ("ln_2.bias", (c,), False),
        ("mlp.c_fc.weight", (MLP_EXPANSION * c, c), True), ("mlp.c_fc.bias", (MLP_EXPANSION * c,), False),
        ("mlp.c_proj.weight", (c, MLP_EXPANSION * c), True), ("mlp.c_proj.bias", (c,), False),
    )

    def _writer(fp: BinaryIO) -> None:
        fp.write(_pack_header("i", LLMC_MODEL_MAGIC, LLMC_MODEL_VERSION, max_t, v, l, config.num_heads, c, vp))
        fp.write(f32_array_to_le_bytes(pad_2d_rows_f32(fetch("wte.weight", (v, c)), v, vp, c)))
        fp.write(f32_array_to_le_bytes(fetch("wpe.weight", (max_t, c))))
        for suffix, shape, is_lin in layer_specs:
            for i in range(l):
                fp.write(f32_array_to_le_bytes(fetch(f"h.{i}.{suffix}", shape, linear=is_lin)))
        fp.write(f32_array_to_le_bytes(fetch("ln_f.weight", (c,))))
        fp.write(f32_array_to_le_bytes(fetch("ln_f.bias", (c,))))

    _atomic_write(output_path, _writer)


def read_llmc_model_header(path: str) -> GPT2Config:
    with open(path, "rb") as fp:
        raw = fp.read(HEADER_INTS * INT32_BYTES)
    if len(raw) != HEADER_INTS * INT32_BYTES:
        raise ValueError(f"File '{path}' is too small to be an llm.c model.")
    h = struct.unpack(f"<{HEADER_INTS}i", raw)
    if h[HDR_MAGIC] != LLMC_MODEL_MAGIC or h[HDR_VERSION] not in (LLMC_MODEL_VERSION_V1, LLMC_MODEL_VERSION):
        raise ValueError(f"Invalid llm.c model header in '{path}'")
    cfg = GPT2Config(
        max_seq_len=h[HDR_MAX_SEQ_LEN], vocab_size=h[HDR_VOCAB_SIZE],
        num_layers=h[HDR_NUM_LAYERS], num_heads=h[HDR_NUM_HEADS], channels=h[HDR_CHANNELS],
        padded_vocab_size=h[HDR_PADDED_VOCAB] if h[HDR_VERSION] == LLMC_MODEL_VERSION else h[HDR_VOCAB_SIZE],
    )
    if (min(cfg.max_seq_len, cfg.vocab_size, cfg.num_layers, cfg.num_heads, cfg.channels) <= 0
            or cfg.channels % cfg.num_heads != 0 or cfg.padded_vocab_size < cfg.vocab_size):
        raise ValueError(f"Invalid GPT-2 config header in '{path}': {cfg.summary()}")
    return cfg


def write_llmc_tokenizer(output_path: str, token_bytes: Sequence[bytes], eot_token: int) -> None:
    def _writer(fp: BinaryIO) -> None:
        fp.write(_pack_header("I", LLMC_TOKENIZER_MAGIC, LLMC_TOKENIZER_VERSION, len(token_bytes), eot_token))
        for idx, piece in enumerate(token_bytes):
            if len(piece) > MAX_TOKEN_BYTES:
                raise ValueError(f"Token {idx} exceeds {MAX_TOKEN_BYTES} bytes")
            fp.write(struct.pack("<B", len(piece)) + piece)

    _atomic_write(output_path, _writer)


def write_llmc_dataset(output_path: str, token_ids: Iterable[int]) -> int:
    tokens = array.array("H")
    for tid in token_ids:
        if tid < 0 or tid > UINT16_MAX:
            raise ValueError(f"Token ID {tid} out of uint16 range [0, {UINT16_MAX}]")
        tokens.append(tid)
    if sys.byteorder != "little":
        tokens.byteswap()
    _atomic_write(output_path, lambda fp: (
        fp.write(_pack_header("i", LLMC_DATA_MAGIC, LLMC_DATA_VERSION, len(tokens))),
        fp.write(tokens.tobytes()),
    ))
    return len(tokens)
