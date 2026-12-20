"""Binary format I/O compatible with karpathy/llm.c (.bin models, tokenizers, and datasets)."""

from __future__ import annotations

import array
import json
import math
import os
import struct
import sys
from dataclasses import dataclass
from typing import BinaryIO, Callable, Collection, Iterable, Optional, Sequence

from constants import (
    BF16_BYTES,
    BF16_F32_HIGH_BYTE,
    BF16_F32_LOW_BYTE,
    BF16_RAW_HIGH_BYTE,
    BF16_RAW_LOW_BYTE,
    BYTES_PER_MB,
    DEFAULT_MAX_SEQ_LEN,
    DEFAULT_VOCAB_ALIGN,
    DTYPE_ITEMSIZE,
    FINAL_LAYERNORM_PARAM_GROUPS,
    FLOAT32_BYTES,
    GPT2_BLOCK_TENSOR_SPECS,
    GPT2_KEY_PREFIXES,
    HEADER_INTS,
    HEADER_SLOT_CHANNELS,
    HEADER_SLOT_MAGIC,
    HEADER_SLOT_MAX_SEQ_LEN,
    HEADER_SLOT_NUM_HEADS,
    HEADER_SLOT_NUM_LAYERS,
    HEADER_SLOT_PADDED_VOCAB,
    HEADER_SLOT_VERSION,
    HEADER_SLOT_VOCAB_SIZE,
    INT32_BYTES,
    LLMC_DATA_MAGIC,
    LLMC_DATA_VERSION,
    LLMC_MODEL_MAGIC,
    LLMC_MODEL_VERSION,
    LLMC_MODEL_VERSION_V1,
    LLMC_TOKENIZER_MAGIC,
    LLMC_TOKENIZER_VERSION,
    MAX_PREVIEW_KEYS,
    MAX_TOKEN_BYTES,
    MODEL_BIN_FILENAME,
    QKV_FACTOR,
    STRUCT_FMT_INT32,
    STRUCT_FMT_UINT32,
    STRUCT_LE_UINT8,
    TEMP_FILE_SUFFIX,
    TOKENIZER_BIN_FILENAME,
    UINT16_MAX,
)

TensorLoader = Callable[[str], tuple[array.array, tuple[int, ...]]]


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
        padded_vocab = self.padded_vocab_size
        channels = self.channels
        max_seq_len = self.max_seq_len
        token_embedding_params = padded_vocab * channels
        position_embedding_params = max_seq_len * channels
        final_norm_params = FINAL_LAYERNORM_PARAM_GROUPS * channels
        per_layer_params = sum(
            math.prod(spec.linear_shape(channels)) for spec in GPT2_BLOCK_TENSOR_SPECS
        )
        return (
            token_embedding_params
            + position_embedding_params
            + final_norm_params
            + self.num_layers * per_layer_params
        )

    def summary(self) -> str:
        return (
            f"L={self.num_layers}, NH={self.num_heads}, C={self.channels}, "
            f"V={self.vocab_size} (padded={self.padded_vocab_size}), maxT={self.max_seq_len}"
        )


def parse_hf_gpt2_config(config_path: str, vocab_align: int = DEFAULT_VOCAB_ALIGN) -> GPT2Config:
    """Parse a HuggingFace GPT-2 config.json into a GPT2Config."""
    with open(config_path, "r", encoding="utf-8") as file_handle:
        raw_config = json.load(file_handle)

    model_type = raw_config.get("model_type", "gpt2")
    if model_type != "gpt2":
        print(f"[WARN]  config.json reports model_type='{model_type}' (expected 'gpt2').")

    vocab_size = int(raw_config["vocab_size"])
    max_seq_len = int(
        raw_config.get("n_positions") or raw_config.get("n_ctx") or DEFAULT_MAX_SEQ_LEN
    )
    return GPT2Config(
        max_seq_len=max_seq_len,
        vocab_size=vocab_size,
        num_layers=int(raw_config["n_layer"]),
        num_heads=int(raw_config["n_head"]),
        channels=int(raw_config["n_embd"]),
        padded_vocab_size=GPT2Config.pad_vocab(vocab_size, vocab_align),
    )


def resolve_gpt2_tensor_key(suffix: str, available_keys: Collection[str]) -> str:
    """Resolve a canonical GPT-2 parameter suffix across standard HuggingFace/PyTorch prefixes."""
    for prefix in GPT2_KEY_PREFIXES:
        candidate = f"{prefix}{suffix}"
        if candidate in available_keys:
            return candidate
    preview_keys = list(available_keys)[:MAX_PREVIEW_KEYS]
    raise KeyError(f"Tensor '{suffix}' not found (available: {preview_keys})")


def decode_le_float32_array(raw_bytes: bytes | bytearray) -> array.array:
    """Deserialize raw little-endian IEEE-754 float32 bytes into an array.array."""
    floats = array.array("f")
    floats.frombytes(raw_bytes)
    if sys.byteorder != "little":
        floats.byteswap()
    return floats


def decode_tensor_to_float32_array(raw_bytes: bytes, dtype: str) -> array.array:
    """Convert raw little-endian F32, F16, or BF16 tensor bytes to a float32 array."""
    itemsize = DTYPE_ITEMSIZE.get(dtype)
    if itemsize is None:
        raise ValueError(f"Unsupported tensor dtype '{dtype}'")
    if len(raw_bytes) % itemsize != 0:
        raise ValueError(f"{dtype} buffer length {len(raw_bytes)} not divisible by {itemsize}")

    if dtype == "F32":
        return decode_le_float32_array(raw_bytes)

    if dtype == "BF16":
        # IEEE-754 BF16 occupies the upper two byte lanes [2, 3] of each 4-byte LE float32 word.
        num_elements = len(raw_bytes) // BF16_BYTES
        expanded_f32 = bytearray(num_elements * FLOAT32_BYTES)
        expanded_f32[BF16_F32_LOW_BYTE::FLOAT32_BYTES] = raw_bytes[BF16_RAW_LOW_BYTE::BF16_BYTES]
        expanded_f32[BF16_F32_HIGH_BYTE::FLOAT32_BYTES] = raw_bytes[BF16_RAW_HIGH_BYTE::BF16_BYTES]
        return decode_le_float32_array(expanded_f32)

    element_count = len(raw_bytes) // itemsize
    return array.array("f", struct.unpack(f"<{element_count}e", raw_bytes))


def encode_float32_array_le(floats: array.array) -> bytes:
    """Serialize a float32 array to little-endian bytes."""
    if sys.byteorder != "little":
        floats = array.array("f", floats)
        floats.byteswap()
    return floats.tobytes()


def encode_float32_to_bf16_bytes(values: Sequence[float] | array.array) -> bytes:
    """Truncate float32 values into little-endian IEEE-754 BF16 upper-16-bit byte lanes."""
    float_array = values if isinstance(values, array.array) else array.array("f", values)
    f32_le_bytes = encode_float32_array_le(float_array)
    bf16_bytes = bytearray(len(float_array) * BF16_BYTES)
    bf16_bytes[BF16_RAW_LOW_BYTE::BF16_BYTES] = f32_le_bytes[BF16_F32_LOW_BYTE::FLOAT32_BYTES]
    bf16_bytes[BF16_RAW_HIGH_BYTE::BF16_BYTES] = f32_le_bytes[BF16_F32_HIGH_BYTE::FLOAT32_BYTES]
    return bytes(bf16_bytes)


def transpose_2d_f32(values: array.array, rows: int, cols: int) -> array.array:
    """Transpose a flat (rows, cols) float32 matrix into (cols, rows)."""
    if len(values) != rows * cols:
        raise ValueError(f"Cannot transpose length {len(values)} as ({rows}, {cols})")

    transposed = array.array("f", [0.0]) * (rows * cols)
    for col_idx in range(cols):
        transposed[col_idx * rows : (col_idx + 1) * rows] = values[col_idx::cols]
    return transposed


def pad_2d_rows_f32(values: array.array, rows: int, target_rows: int, cols: int) -> array.array:
    """Zero-pad a (rows, cols) matrix to (target_rows, cols)."""
    if target_rows < rows:
        raise ValueError(f"target_rows ({target_rows}) < rows ({rows})")
    if target_rows == rows:
        return values

    padded = array.array("f", values)
    pad_count = (target_rows - rows) * cols
    padded.extend(array.array("f", [0.0]) * pad_count)
    return padded


def _pack_header(fmt_char: str, *values: int) -> bytes:
    header_words = [0] * HEADER_INTS
    header_words[: len(values)] = values
    return struct.pack(f"<{HEADER_INTS}{fmt_char}", *header_words)


def _atomic_write(output_path: str, write_fn: Callable[[BinaryIO], None]) -> None:
    """Write via a temporary sibling file, fsync, and atomically rename into place."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    temp_path = output_path + TEMP_FILE_SUFFIX
    try:
        with open(temp_path, "wb") as file_handle:
            write_fn(file_handle)
            file_handle.flush()
            os.fsync(file_handle.fileno())
        os.replace(temp_path, output_path)
    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise


def _detect_conv1d_transpose(get_tensor: TensorLoader, channels: int) -> bool:
    """Auto-detect HuggingFace Conv1D (in_dim, out_dim) vs PyTorch Linear (out_dim, in_dim)."""
    _, qkv_shape = get_tensor("h.0.attn.c_attn.weight")
    if qkv_shape == (channels, QKV_FACTOR * channels):
        return True
    if qkv_shape == (QKV_FACTOR * channels, channels):
        return False
    raise ValueError(
        f"Unexpected h.0.attn.c_attn.weight shape {qkv_shape} for C={channels}"
    )


def _load_validated_tensor(
    get_tensor: TensorLoader,
    name: str,
    expected_shape: tuple[int, ...],
    transpose_linear: bool = False,
) -> array.array:
    """Fetch one named tensor, validate its dimensions, and transpose Conv1D weights if needed."""
    values, actual_shape = get_tensor(name)
    if transpose_linear:
        out_dim, in_dim = expected_shape
        if actual_shape != (in_dim, out_dim):
            raise ValueError(f"Conv1D '{name}' shape {actual_shape} != ({in_dim}, {out_dim})")
        return transpose_2d_f32(values, in_dim, out_dim)
    if actual_shape != expected_shape:
        raise ValueError(f"Tensor '{name}' shape {actual_shape} != {expected_shape}")
    return values


def write_llmc_model(
    output_path: str,
    model_config: GPT2Config,
    get_tensor: TensorLoader,
    transpose_conv1d: Optional[bool] = None,
) -> None:
    """
    Export GPT-2 weights in karpathy/llm.c v3 binary format:
      - Header: 256 x int32 (magic=20240326, version=3, maxT, V, L, NH, C, Vp)
      - Body: 16 parameter groups laid out tensor-major (all L layers contiguous per group)
    """
    channels = model_config.channels
    num_layers = model_config.num_layers
    vocab_size = model_config.vocab_size
    padded_vocab = model_config.padded_vocab_size
    max_seq_len = model_config.max_seq_len

    should_transpose = (
        _detect_conv1d_transpose(get_tensor, channels)
        if transpose_conv1d is None
        else transpose_conv1d
    )

    def _writer(file_handle: BinaryIO) -> None:
        header_bytes = _pack_header(
            STRUCT_FMT_INT32,
            LLMC_MODEL_MAGIC,
            LLMC_MODEL_VERSION,
            max_seq_len,
            vocab_size,
            num_layers,
            model_config.num_heads,
            channels,
            padded_vocab,
        )
        file_handle.write(header_bytes)

        raw_token_embeddings = _load_validated_tensor(
            get_tensor, "wte.weight", (vocab_size, channels)
        )
        padded_token_embeddings = pad_2d_rows_f32(
            raw_token_embeddings, vocab_size, padded_vocab, channels
        )
        file_handle.write(encode_float32_array_le(padded_token_embeddings))

        position_embeddings = _load_validated_tensor(
            get_tensor, "wpe.weight", (max_seq_len, channels)
        )
        file_handle.write(encode_float32_array_le(position_embeddings))

        for spec in GPT2_BLOCK_TENSOR_SPECS:
            expected_shape = spec.linear_shape(channels)
            transpose_this = spec.is_linear and should_transpose
            for layer_idx in range(num_layers):
                layer_tensor = _load_validated_tensor(
                    get_tensor,
                    f"h.{layer_idx}.{spec.suffix}",
                    expected_shape,
                    transpose_linear=transpose_this,
                )
                file_handle.write(encode_float32_array_le(layer_tensor))

        final_norm_weight = _load_validated_tensor(get_tensor, "ln_f.weight", (channels,))
        final_norm_bias = _load_validated_tensor(get_tensor, "ln_f.bias", (channels,))
        file_handle.write(encode_float32_array_le(final_norm_weight))
        file_handle.write(encode_float32_array_le(final_norm_bias))

    _atomic_write(output_path, _writer)


def export_safetensors_bundle(
    safetensors_path: str,
    tokenizer_dir: str,
    out_dir: str,
    model_config: GPT2Config,
    transpose_conv1d: Optional[bool] = None,
) -> str:
    """Convert safetensors weights and any sibling HF tokenizer into an llm.c output directory."""
    from bpe_tokenizer import export_tokenizer_if_present
    from safetensors_reader import SafetensorsReader

    os.makedirs(out_dir, exist_ok=True)
    model_bin_path = os.path.join(out_dir, MODEL_BIN_FILENAME)
    tokenizer_bin_path = os.path.join(out_dir, TOKENIZER_BIN_FILENAME)

    with SafetensorsReader.from_path(safetensors_path) as reader:
        write_llmc_model(
            model_bin_path,
            model_config,
            reader.read_gpt2_tensor_f32,
            transpose_conv1d=transpose_conv1d,
        )

    size_mb = os.path.getsize(model_bin_path) / BYTES_PER_MB
    print(f"[OK]    Wrote {model_bin_path} ({size_mb:.2f} MB)")
    export_tokenizer_if_present(tokenizer_dir, tokenizer_bin_path)
    return model_bin_path


def read_llmc_model_header(path: str) -> GPT2Config:
    """Read and validate the 256-int32 header of an llm.c model .bin file."""
    header_byte_len = HEADER_INTS * INT32_BYTES
    with open(path, "rb") as file_handle:
        raw_header = file_handle.read(header_byte_len)
    if len(raw_header) != header_byte_len:
        raise ValueError(f"File '{path}' is too small to be an llm.c model.")

    header_words = struct.unpack(f"<{HEADER_INTS}{STRUCT_FMT_INT32}", raw_header)
    magic = header_words[HEADER_SLOT_MAGIC]
    version = header_words[HEADER_SLOT_VERSION]
    if magic != LLMC_MODEL_MAGIC or version not in (LLMC_MODEL_VERSION_V1, LLMC_MODEL_VERSION):
        raise ValueError(f"Invalid llm.c model header in '{path}'")

    padded_vocab = (
        header_words[HEADER_SLOT_PADDED_VOCAB]
        if version == LLMC_MODEL_VERSION
        else header_words[HEADER_SLOT_VOCAB_SIZE]
    )
    model_config = GPT2Config(
        max_seq_len=header_words[HEADER_SLOT_MAX_SEQ_LEN],
        vocab_size=header_words[HEADER_SLOT_VOCAB_SIZE],
        num_layers=header_words[HEADER_SLOT_NUM_LAYERS],
        num_heads=header_words[HEADER_SLOT_NUM_HEADS],
        channels=header_words[HEADER_SLOT_CHANNELS],
        padded_vocab_size=padded_vocab,
    )

    core_dims = (
        model_config.max_seq_len,
        model_config.vocab_size,
        model_config.num_layers,
        model_config.num_heads,
        model_config.channels,
    )
    has_invalid_dims = (
        min(core_dims) <= 0
        or model_config.channels % model_config.num_heads != 0
        or model_config.padded_vocab_size < model_config.vocab_size
    )
    if has_invalid_dims:
        raise ValueError(f"Invalid GPT-2 config header in '{path}': {model_config.summary()}")
    return model_config


def write_llmc_tokenizer(output_path: str, token_bytes: Sequence[bytes], eot_token: int) -> None:
    """Write a karpathy/llm.c v2 tokenizer.bin file."""

    def _writer(file_handle: BinaryIO) -> None:
        header_bytes = _pack_header(
            STRUCT_FMT_UINT32,
            LLMC_TOKENIZER_MAGIC,
            LLMC_TOKENIZER_VERSION,
            len(token_bytes),
            eot_token,
        )
        file_handle.write(header_bytes)
        for token_id, piece in enumerate(token_bytes):
            if len(piece) > MAX_TOKEN_BYTES:
                raise ValueError(f"Token {token_id} exceeds {MAX_TOKEN_BYTES} bytes")
            file_handle.write(struct.pack(STRUCT_LE_UINT8, len(piece)))
            file_handle.write(piece)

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

    def _writer(file_handle: BinaryIO) -> None:
        header_bytes = _pack_header(
            STRUCT_FMT_INT32,
            LLMC_DATA_MAGIC,
            LLMC_DATA_VERSION,
            len(tokens),
        )
        file_handle.write(header_bytes)
        file_handle.write(tokens.tobytes())

    _atomic_write(output_path, _writer)
    return len(tokens)
