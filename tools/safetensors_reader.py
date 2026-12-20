"""Zero-dependency pure-Python reader for HuggingFace `.safetensors` files."""

from __future__ import annotations

import array
import json
import math
import os
import struct
from dataclasses import dataclass
from typing import BinaryIO

from constants import (
    DTYPE_ITEMSIZE,
    GPT2_KEY_PREFIXES,
    MAX_SAFETENSORS_HEADER_BYTES,
    SAFETENSORS_HEADER_LEN_BYTES,
    SAFETENSORS_INDEX_FILE,
    SAFETENSORS_SINGLE_FILE,
)
from llmc_format import bytes_to_f32_array


@dataclass(frozen=True)
class _TensorEntry:
    path: str
    data_base: int
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int


def resolve_safetensors_shards(index_path: str) -> list[tuple[str, str]]:
    """Parse an index.json and return validated (shard_rel, resolved_abs) pairs."""
    base_dir = os.path.realpath(os.path.dirname(os.path.abspath(index_path)))
    with open(index_path, "r", encoding="utf-8") as fp:
        weight_map = json.load(fp)["weight_map"]

    results: list[tuple[str, str]] = []
    for shard_rel in sorted(set(weight_map.values())):
        resolved_abs = os.path.realpath(os.path.join(base_dir, shard_rel))
        if os.path.commonpath([base_dir, resolved_abs]) != base_dir:
            raise ValueError(f"Unsafe shard path traversal rejected: '{shard_rel}'")
        results.append((shard_rel, resolved_abs))
    return results


class SafetensorsReader:
    """On-demand reader for single or sharded `.safetensors` checkpoints."""

    def __init__(self, paths: list[str]) -> None:
        if not paths:
            raise ValueError("SafetensorsReader requires at least one file path.")
        self._index: dict[str, _TensorEntry] = {}
        self._handles: dict[str, BinaryIO] = {}
        for path in paths:
            self._register_file(path)

    def __enter__(self) -> SafetensorsReader:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def close(self) -> None:
        for fp in self._handles.values():
            fp.close()
        self._handles.clear()

    def __del__(self) -> None:
        self.close()

    @classmethod
    def from_path(cls, path: str) -> SafetensorsReader:
        """Open a directory, an index.json, or a single .safetensors file."""
        if os.path.isdir(path):
            for candidate_name in (SAFETENSORS_INDEX_FILE, SAFETENSORS_SINGLE_FILE):
                candidate = os.path.join(path, candidate_name)
                if os.path.isfile(candidate):
                    path = candidate
                    break
            else:
                files = sorted(
                    os.path.join(path, name)
                    for name in os.listdir(path)
                    if name.endswith(".safetensors")
                )
                if not files:
                    raise FileNotFoundError(f"No .safetensors files found in '{path}'")
                return cls(files)

        if path.endswith(".index.json"):
            shard_paths = [resolved for _, resolved in resolve_safetensors_shards(path)]
            return cls(shard_paths)

        return cls([path])

    def _register_file(self, path: str) -> None:
        file_size = os.path.getsize(path)
        with open(path, "rb") as fp:
            raw_len = fp.read(SAFETENSORS_HEADER_LEN_BYTES)
            if len(raw_len) != SAFETENSORS_HEADER_LEN_BYTES:
                raise ValueError(f"Invalid safetensors file (too short): {path}")

            (header_len,) = struct.unpack("<Q", raw_len)
            if (
                header_len > MAX_SAFETENSORS_HEADER_BYTES
                or SAFETENSORS_HEADER_LEN_BYTES + header_len > file_size
            ):
                raise ValueError(f"Invalid safetensors header length in: {path}")

            header = json.loads(fp.read(header_len).decode("utf-8"))

        data_base = SAFETENSORS_HEADER_LEN_BYTES + header_len
        for name, meta in header.items():
            if name == "__metadata__":
                continue

            dtype = meta["dtype"]
            shape = tuple(int(dim) for dim in meta["shape"])
            start = int(meta["data_offsets"][0])
            end = int(meta["data_offsets"][1])

            if any(dim < 0 for dim in shape) or start < 0 or end < start:
                raise ValueError(f"Invalid metadata for tensor '{name}' in '{path}'")
            if data_base + end > file_size:
                raise ValueError(f"Invalid metadata for tensor '{name}' in '{path}'")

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

    def keys(self) -> list[str]:
        return list(self._index)

    def has_key(self, name: str) -> bool:
        return name in self._index

    def resolve_gpt2_key(self, suffix: str) -> str:
        for prefix in GPT2_KEY_PREFIXES:
            candidate = f"{prefix}{suffix}"
            if candidate in self._index:
                return candidate
        sample_keys = list(self._index)[:8]
        raise KeyError(f"Tensor '{suffix}' not found (available: {sample_keys})")

    def get_f32(self, name: str) -> tuple[array.array, tuple[int, ...]]:
        entry = self._index.get(name)
        if entry is None:
            raise KeyError(f"Tensor '{name}' not found.")

        fp = self._handles.get(entry.path)
        if fp is None or fp.closed:
            fp = open(entry.path, "rb")
            self._handles[entry.path] = fp

        byte_len = entry.end - entry.start
        fp.seek(entry.data_base + entry.start)
        raw = fp.read(byte_len)
        if len(raw) != byte_len:
            raise IOError(f"Truncated read for tensor '{name}' in '{entry.path}'")
        return bytes_to_f32_array(raw, entry.dtype), entry.shape

    def get_gpt2_f32(self, suffix: str) -> tuple[array.array, tuple[int, ...]]:
        return self.get_f32(self.resolve_gpt2_key(suffix))
