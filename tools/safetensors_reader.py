"""Zero-dependency pure-Python reader for HuggingFace `.safetensors` files."""

from __future__ import annotations

import array
import json
import math
import os
import struct
from dataclasses import dataclass
from typing import Any, BinaryIO

from constants import (
    DTYPE_ITEMSIZE,
    MAX_SAFETENSORS_HEADER_BYTES,
    SAFETENSORS_EXTENSION,
    SAFETENSORS_HEADER_LEN_BYTES,
    SAFETENSORS_INDEX_FILE,
    SAFETENSORS_INDEX_SUFFIX,
    SAFETENSORS_METADATA_KEY,
    SAFETENSORS_SINGLE_FILE,
    STRUCT_LE_UINT64,
)
from llmc_format import decode_tensor_to_float32_array, resolve_gpt2_tensor_key


@dataclass(frozen=True)
class _TensorEntry:
    path: str
    data_base: int
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int


def resolve_safetensors_shards(index_path: str) -> list[tuple[str, str]]:
    """Parse index.json and return validated (relative_shard_name, resolved_shard_path) pairs."""
    base_dir = os.path.realpath(os.path.dirname(os.path.abspath(index_path)))
    with open(index_path, "r", encoding="utf-8") as file_handle:
        weight_map = json.load(file_handle)["weight_map"]

    shard_pairs: list[tuple[str, str]] = []
    for relative_shard_name in sorted(set(weight_map.values())):
        resolved_shard_path = os.path.realpath(os.path.join(base_dir, relative_shard_name))
        if os.path.commonpath([base_dir, resolved_shard_path]) != base_dir:
            raise ValueError(f"Unsafe shard path traversal rejected: '{relative_shard_name}'")
        shard_pairs.append((relative_shard_name, resolved_shard_path))
    return shard_pairs


def _read_safetensors_header(path: str) -> tuple[dict[str, Any], int, int]:
    """Read and validate the JSON metadata header of a single .safetensors file."""
    file_size = os.path.getsize(path)
    with open(path, "rb") as file_handle:
        raw_header_len = file_handle.read(SAFETENSORS_HEADER_LEN_BYTES)
        if len(raw_header_len) != SAFETENSORS_HEADER_LEN_BYTES:
            raise ValueError(f"Invalid safetensors file (too short): {path}")

        (header_len,) = struct.unpack(STRUCT_LE_UINT64, raw_header_len)
        data_base = SAFETENSORS_HEADER_LEN_BYTES + header_len
        if header_len > MAX_SAFETENSORS_HEADER_BYTES or data_base > file_size:
            raise ValueError(f"Invalid safetensors header length in: {path}")

        header = json.loads(file_handle.read(header_len).decode("utf-8"))
    return header, data_base, file_size


class SafetensorsReader:
    """On-demand reader for single or sharded `.safetensors` checkpoints."""

    def __init__(self, paths: list[str]) -> None:
        self._index: dict[str, _TensorEntry] = {}
        self._handles: dict[str, BinaryIO] = {}
        if not paths:
            raise ValueError("SafetensorsReader requires at least one file path.")
        for path in paths:
            self._register_file(path)

    def __enter__(self) -> SafetensorsReader:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        for file_handle in self._handles.values():
            file_handle.close()
        self._handles.clear()

    def __del__(self) -> None:
        self.close()

    @classmethod
    def from_path(cls, path: str) -> SafetensorsReader:
        """Open a directory, an index.json, or a single .safetensors file."""
        if os.path.isdir(path):
            for candidate_name in (SAFETENSORS_INDEX_FILE, SAFETENSORS_SINGLE_FILE):
                candidate_path = os.path.join(path, candidate_name)
                if os.path.isfile(candidate_path):
                    path = candidate_path
                    break
            else:
                shard_files = sorted(
                    os.path.join(path, name)
                    for name in os.listdir(path)
                    if name.endswith(SAFETENSORS_EXTENSION)
                )
                if not shard_files:
                    raise FileNotFoundError(f"No .safetensors files found in '{path}'")
                return cls(shard_files)

        if path.endswith(SAFETENSORS_INDEX_SUFFIX):
            shard_paths = [
                resolved_shard_path
                for _, resolved_shard_path in resolve_safetensors_shards(path)
            ]
            return cls(shard_paths)

        return cls([path])

    def _register_tensor_entry(
        self,
        path: str,
        data_base: int,
        file_size: int,
        name: str,
        tensor_meta: dict[str, Any],
    ) -> None:
        dtype = tensor_meta["dtype"]
        shape = tuple(int(dim) for dim in tensor_meta["shape"])
        start = int(tensor_meta["data_offsets"][0])
        end = int(tensor_meta["data_offsets"][1])

        if any(dim < 0 for dim in shape) or start < 0 or end < start:
            raise ValueError(f"Invalid shape or offsets for tensor '{name}' in '{path}'")
        if data_base + end > file_size:
            raise ValueError(f"Tensor '{name}' exceeds file bounds in '{path}'")

        if dtype in DTYPE_ITEMSIZE:
            expected_bytes = math.prod(shape) * DTYPE_ITEMSIZE[dtype]
            if (end - start) != expected_bytes:
                raise ValueError(f"Byte size mismatch for '{name}' in '{path}'")

        self._index[name] = _TensorEntry(
            path=path,
            data_base=data_base,
            dtype=dtype,
            shape=shape,
            start=start,
            end=end,
        )

    def _register_file(self, path: str) -> None:
        header, data_base, file_size = _read_safetensors_header(path)
        for name, tensor_meta in header.items():
            if name == SAFETENSORS_METADATA_KEY:
                continue
            self._register_tensor_entry(path, data_base, file_size, name, tensor_meta)

    def keys(self) -> list[str]:
        return list(self._index)

    def has_key(self, name: str) -> bool:
        return name in self._index

    def resolve_gpt2_key(self, suffix: str) -> str:
        return resolve_gpt2_tensor_key(suffix, self._index)

    def read_tensor_f32(self, name: str) -> tuple[array.array, tuple[int, ...]]:
        entry = self._index.get(name)
        if entry is None:
            raise KeyError(f"Tensor '{name}' not found.")

        file_handle = self._handles.get(entry.path)
        if file_handle is None or file_handle.closed:
            file_handle = open(entry.path, "rb")
            self._handles[entry.path] = file_handle

        byte_len = entry.end - entry.start
        file_handle.seek(entry.data_base + entry.start)
        raw_bytes = file_handle.read(byte_len)
        if len(raw_bytes) != byte_len:
            raise IOError(f"Truncated read for tensor '{name}' in '{entry.path}'")
        return decode_tensor_to_float32_array(raw_bytes, entry.dtype), entry.shape

    def read_gpt2_tensor_f32(self, suffix: str) -> tuple[array.array, tuple[int, ...]]:
        return self.read_tensor_f32(self.resolve_gpt2_key(suffix))
