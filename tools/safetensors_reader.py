"""
Zero-dependency pure-Python reader for HuggingFace `.safetensors` files.

Safetensors layout (https://huggingface.co/docs/safetensors):
  - Bytes [0..8)                  : uint64 little-endian header length `N`
  - Bytes [8..8+N)                : UTF-8 JSON mapping tensor_name ->
                                    {"dtype": "F32"|"F16"|"BF16",
                                     "shape": [...],
                                     "data_offsets": [start, end]}
  - Bytes [8+N .. EOF]            : Contiguous raw little-endian tensor bytes

Supports both single-file `model.safetensors` and sharded
`model.safetensors.index.json` repositories.
"""

from __future__ import annotations

import array
import json
import os
import struct
from typing import Dict, List, Tuple

from constants import (
    GPT2_KEY_PREFIXES,
    SAFETENSORS_HEADER_LEN_BYTES,
    SAFETENSORS_INDEX_FILE,
    SAFETENSORS_SINGLE_FILE,
)
from llmc_format import bytes_to_f32_array


class SafetensorsReader:
    """Read tensors on demand from one or more .safetensors files."""

    def __init__(self, paths: List[str]):
        if not paths:
            raise ValueError("SafetensorsReader requires at least one file path.")
        self._index: Dict[str, Tuple[str, int, str, Tuple[int, ...], int, int]] = {}
        for path in paths:
            self._register_file(path)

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
            base_dir = os.path.dirname(os.path.abspath(path))
            with open(path, "r", encoding="utf-8") as fp:
                index_data = json.load(fp)
            shard_names = sorted(set(index_data["weight_map"].values()))
            return cls([os.path.join(base_dir, s) for s in shard_names])

        return cls([path])

    def _register_file(self, path: str) -> None:
        with open(path, "rb") as fp:
            header_len_raw = fp.read(SAFETENSORS_HEADER_LEN_BYTES)
            if len(header_len_raw) != SAFETENSORS_HEADER_LEN_BYTES:
                raise ValueError(f"Invalid safetensors file (too short): {path}")
            (header_len,) = struct.unpack("<Q", header_len_raw)
            header_json = fp.read(header_len).decode("utf-8")
            header = json.loads(header_json)

        data_base = SAFETENSORS_HEADER_LEN_BYTES + header_len
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dtype = meta["dtype"]
            shape = tuple(int(d) for d in meta["shape"])
            start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            self._index[name] = (path, data_base, dtype, shape, start, end)

    def keys(self) -> List[str]:
        return list(self._index.keys())

    def has_key(self, name: str) -> bool:
        return name in self._index

    def resolve_gpt2_key(self, suffix: str) -> str:
        """
        Resolve canonical GPT-2 tensor suffix whether stored with or without the
        `transformer.` prefix (HuggingFace GPT-2 repos use both conventions).
        """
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
        with open(path, "rb") as fp:
            fp.seek(data_base + start)
            raw = fp.read(end - start)
        if len(raw) != (end - start):
            raise IOError(f"Truncated read for tensor '{name}' in '{path}'")
        return bytes_to_f32_array(raw, dtype), shape

    def get_gpt2_f32(self, suffix: str) -> Tuple[array.array, Tuple[int, ...]]:
        """Resolve GPT-2 key suffix (with/without `transformer.` prefix) and return float32 array."""
        return self.get_f32(self.resolve_gpt2_key(suffix))
