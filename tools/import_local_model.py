#!/usr/bin/env python3
"""
Import your own local model (HuggingFace folder, `.safetensors`, PyTorch `.pt`/`.bin`,
or existing `llm.c` `.bin`) into karpathy/llm.c v3 format.
"""

from __future__ import annotations

import argparse
import array
import os
import shutil
from typing import Optional, Tuple

from bpe_tokenizer import export_tokenizer_if_present
from constants import (
    BYTES_PER_MB,
    DEFAULT_VOCAB_ALIGN,
    GPT2_KEY_PREFIXES,
    PYTORCH_CHECKPOINT_NAMES,
    SAFETENSORS_INDEX_FILE,
)
from llmc_format import (
    GPT2Config,
    parse_hf_gpt2_config,
    read_llmc_model_header,
    write_llmc_model,
)
from safetensors_reader import SafetensorsReader


def _import_pytorch_checkpoint(
    ckpt_path: str,
    config: GPT2Config,
    output_bin: str,
    transpose_conv1d: Optional[bool],
) -> None:
    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch (`torch`) is required to read .pt/.pth/pytorch_model.bin files.\n"
            "Export to `.safetensors` (zero dependencies) or install PyTorch (`pip3 install torch`)."
        ) from exc

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "state_dict" in raw:
        state_dict = raw["state_dict"]
    elif isinstance(raw, dict) and isinstance(raw.get("model"), dict):
        state_dict = raw["model"]
    elif isinstance(raw, dict):
        state_dict = raw
    else:
        raise ValueError(f"Unrecognized PyTorch checkpoint structure in '{ckpt_path}'")

    def get_tensor(suffix: str) -> Tuple[array.array, Tuple[int, ...]]:
        for prefix in GPT2_KEY_PREFIXES:
            key = f"{prefix}{suffix}"
            if key in state_dict:
                t = state_dict[key].detach().to(torch.float32).contiguous().cpu()
                arr = array.array("f")
                arr.frombytes(t.numpy().tobytes() if hasattr(t, "numpy") else bytes(t.untyped_storage()))
                return arr, tuple(int(d) for d in t.shape)
        raise KeyError(f"Tensor '{suffix}' not found in PyTorch state_dict.")

    write_llmc_model(output_bin, config, get_tensor, transpose_conv1d=transpose_conv1d)


def _has_safetensors(path: str) -> bool:
    if os.path.isfile(path):
        return path.endswith(".safetensors") or path.endswith(".index.json")
    return os.path.isdir(path) and any(
        f.endswith(".safetensors") or f == SAFETENSORS_INDEX_FILE
        for f in os.listdir(path)
    )


def import_local_model(
    input_path: str,
    out_dir: str,
    config_path: Optional[str] = None,
    vocab_align: int = DEFAULT_VOCAB_ALIGN,
    transpose_conv1d: Optional[bool] = None,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    model_bin = os.path.join(out_dir, "model.bin")
    tok_bin = os.path.join(out_dir, "tokenizer.bin")

    # Case 1: Already an llm.c .bin file -> validate & copy
    if os.path.isfile(input_path) and input_path.endswith(".bin"):
        try:
            cfg = read_llmc_model_header(input_path)
            if os.path.abspath(input_path) != os.path.abspath(model_bin):
                shutil.copy2(input_path, model_bin)
            print(f"[OK]    Validated & imported llm.c model -> {model_bin} ({cfg.summary()})")
            return
        except ValueError:
            pass  # Fall through for PyTorch pytorch_model.bin

    base_dir = input_path if os.path.isdir(input_path) else os.path.dirname(os.path.abspath(input_path))
    resolved_config = config_path or os.path.join(base_dir, "config.json")
    if not os.path.isfile(resolved_config):
        raise FileNotFoundError(f"Missing config.json at '{resolved_config}'. Pass --config <path>.")

    config = parse_hf_gpt2_config(resolved_config, vocab_align=vocab_align)
    print(f"[CONF]  {config.summary()}")

    # Case 2: Safetensors (zero dependencies) vs Case 3: PyTorch checkpoint
    if _has_safetensors(input_path):
        print(f"[CONV]  Converting local safetensors -> {model_bin} ...")
        with SafetensorsReader.from_path(input_path) as reader:
            write_llmc_model(model_bin, config, reader.get_gpt2_f32, transpose_conv1d=transpose_conv1d)
    else:
        pt_path = input_path
        if os.path.isdir(input_path):
            for name in PYTORCH_CHECKPOINT_NAMES:
                cand = os.path.join(input_path, name)
                if os.path.isfile(cand):
                    pt_path = cand
                    break
        if not os.path.isfile(pt_path):
            raise FileNotFoundError(f"No recognized model weights found at '{input_path}'")
        print(f"[CONV]  Converting local PyTorch checkpoint '{pt_path}' -> {model_bin} ...")
        _import_pytorch_checkpoint(pt_path, config, model_bin, transpose_conv1d)

    print(f"[OK]    Wrote {model_bin} ({os.path.getsize(model_bin) / BYTES_PER_MB:.2f} MB, {config.total_parameters():,} params)")
    export_tokenizer_if_present(base_dir, tok_bin)


def main() -> int:
    parser = argparse.ArgumentParser(description="Import a local GPT-2 model into llm.c format.")
    parser.add_argument("--input", required=True, help="Local model dir, .safetensors, .pt/.bin, or llm.c .bin")
    parser.add_argument("--out-dir", default=os.path.join("models", "local_imported"), help="Output directory")
    parser.add_argument("--config", default=None, help="Explicit path to config.json")
    parser.add_argument("--vocab-align", type=int, default=DEFAULT_VOCAB_ALIGN, help="Vocab padding alignment")
    orient = parser.add_mutually_exclusive_group()
    orient.add_argument("--transpose-conv1d", action="store_true", help="Force HF Conv1D (in, out) transpose")
    orient.add_argument("--no-transpose-conv1d", action="store_true", help="Treat weights as nn.Linear (out, in)")
    args = parser.parse_args()

    transpose = True if args.transpose_conv1d else (False if args.no_transpose_conv1d else None)
    import_local_model(args.input, args.out_dir, args.config, args.vocab_align, transpose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
