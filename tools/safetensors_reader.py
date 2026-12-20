"""
Zero-dependency pure-Python reader for HuggingFace `.safetensors` files.

Validates tensor byte offsets against dtype & shape, guards sharded
`model.safetensors.index.json` against path traversal, and reuses open file
handles per shard instead of reopening the file on every tensor read.
"""

from __future__ import annotations

import array
import json
import math
import os
import struct
from typing import BinaryIO, Dict, List, Tuple

from constants import (
    GPT2_KEY_PREFIXES,
    SAFETENSORS_HEADER_LEN_BYTES,
    SAFETENSORS_INDEX_FILE,
    SAFETENSORS_SINGLE_FILE,
)
from llmc_format import bytes_to_f32_array

_DTYPE_ITEMSIZE: Dict[str, int] = {"F32": 4, "F16": 2, "BF16": 2}


class SafetensorsReader:
    """Read tensors on demand from one or more .safetensors files."""

    def __init__(self, paths: List[str]):
        self._index: Dict[str, Tuple[str, int, str, Tuple[int, ...], int, int]] = {}
        self._handles: Dict[str, BinaryIO] = {}
        if not paths:
            raise ValueError("SafetensorsReader requires at least one file path.")
        for path in paths:
            self._register_file(path)

    def __enter__(self) -> "SafetensorsReader":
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
    def from_path(cls, path: str) -> "SafetensorsReader":
        """Open a single .safetensors file, index.json, or directory containing them."""
        if os.path.isdir(path):
            index_file = os.path.join(path, SAFETENSORS_INDEX_FILE)
            single_file = os.path.join(path, SAFETENSORS_SINGLE_FILE)
            if os.path.isfile(index_file):
                path = index_file
            elif os.path.isfile(single_file):
                path = single_file
            else:
                st_files = sorted(
                    os.path.join(path, f)
                    for f in os.listdir(path)
                    if f.endswith(".safetensors")
                )
                if not st_files:
                    raise FileNotFoundError(f"No .safetensors files found in '{path}'")
                return cls(st_files)

        if path.endswith(".index.json"):
            base_dir = os.path.realpath(os.path.dirname(os.path.abspath(path)))
            with open(path, "r", encoding="utf-8") as fp:
                index_data = json.load(fp)
            shard_paths: List[str] = []
            for shard in sorted(set(index_data["weight_map"].values())):
                resolved = os.path.realpath(os.path.join(base_dir, shard))
                if os.path.commonpath([base_dir, resolved]) != base_dir:
                    raise ValueError(f"Unsafe shard path traversal rejected: '{shard}'")
                shard_paths.append(resolved)
            return cls(shard_paths)

        return cls([path])

    def _register_file(self, path: str) -> None:
        file_size = os.path.getsize(path)
        with open(path, "rb") as fp:
            header_len_raw = fp.read(SAFETENSORS_HEADER_LEN_BYTES)
            if len(header_len_raw) != SAFETENSORS_HEADER_LEN_BYTES:
                raise ValueError(f"Invalid safetensors file (too short): {path}")
            (header_len,) = struct.unpack("<Q", header_len_raw)
            if SAFETENSORS_HEADER_LEN_BYTES + header_len > file_size:
                raise ValueError(f"Invalid safetensors header length in: {path}")
            header = json.loads(fp.read(header_len).decode("utf-8"))

        data_base = SAFETENSORS_HEADER_LEN_BYTES + header_len
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dtype = meta["dtype"]
            shape = tuple(int(d) for d in meta["shape"])
            start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            if start < 0 or end < start or data_base + end > file_size:
                raise ValueError(f"Invalid data_offsets [{start}, {end}] for '{name}' in '{path}'")
            if dtype in _DTYPE_ITEMSIZE:
                expected_bytes = math.prod(shape) * _DTYPE_ITEMSIZE[dtype]
                if (end - start) != expected_bytes:
                    raise ValueError(
                        f"Byte size mismatch for '{name}': offsets span {end - start}, "
                        f"expected {expected_bytes} for {dtype} {shape}"
                    )
            self._index[name] = (path, data_base, dtype, shape, start, end)

    def keys(self) -> List[str]:
        return list(self._index.keys())

    def has_key(self, name: str) -> bool:
        return name in self._index

    def resolve_gpt2_key(self, suffix: str) -> str:
        for prefix in GPT2_KEY_PREFIXES:
            cand = f"{prefix}{suffix}"
            if cand in self._index:
                return cand
        raise KeyError(
            f"Tensor '{suffix}' not found in safetensors file. "
            f"Sample available keys: {list(self._index.keys())[:8]}"
        )

    def get_f32(self, name: str) -> Tuple[array.array, Tuple[int, ...]]:
        """Load tensor `name` on demand and return (array('f'), shape)."""
        if name not in self._index:
            raise KeyError(f"Tensor '{name}' not found.")
        path, data_base, dtype, shape, start, end = self._index[name]
        fp = self._handles.get(path)
        if fp is None or fp.closed:
            fp = open(path, "rb")
            self._handles[path] = fp
        fp.seek(data_base + start)
        raw = fp.read(end - start)
        if len(raw) != (end - start):
            raise IOError(f"Truncated read for tensor '{name}' in '{path}'")
        return bytes_to_f32_array(raw, dtype), shape

    def get_gpt2_f32(self, suffix: str) -> Tuple[array.array, Tuple[int, ...]]:
        return self.get_f32(self.resolve_gpt2_key(suffix))
