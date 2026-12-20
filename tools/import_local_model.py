#!/usr/bin/env python3
"""Import a local GPT-2 model (HF folder, .safetensors, PyTorch .pt/.bin, or llm.c .bin)."""

from __future__ import annotations

import argparse
import array
import os
import shutil
from typing import Optional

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


def _extract_state_dict(raw: object, ckpt_path: str) -> dict:
    if not isinstance(raw, dict):
        raise ValueError(f"Unrecognized PyTorch checkpoint structure in '{ckpt_path}'")
    if "state_dict" in raw:
        return raw["state_dict"]
    if isinstance(raw.get("model"), dict):
        return raw["model"]
    return raw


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
            "PyTorch is required for .pt/.pth files. Prefer `.safetensors` (zero deps)."
        ) from exc

    # Use weights_only=True to prevent arbitrary pickle code execution on untrusted checkpoints.
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = _extract_state_dict(raw, ckpt_path)

    def get_tensor(suffix: str) -> tuple[array.array, tuple[int, ...]]:
        for prefix in GPT2_KEY_PREFIXES:
            key = f"{prefix}{suffix}"
            if key not in state_dict:
                continue
            tensor = state_dict[key].detach().to(torch.float32).contiguous().cpu()
            raw_bytes = (
                tensor.numpy().tobytes()
                if hasattr(tensor, "numpy")
                else bytes(tensor.untyped_storage())
            )
            arr = array.array("f")
            arr.frombytes(raw_bytes)
            return arr, tuple(int(dim) for dim in tensor.shape)
        raise KeyError(f"Tensor '{suffix}' not found in PyTorch state_dict.")

    write_llmc_model(output_bin, config, get_tensor, transpose_conv1d=transpose_conv1d)


def _has_safetensors(path: str) -> bool:
    if os.path.isfile(path):
        return path.endswith((".safetensors", ".index.json"))
    if not os.path.isdir(path):
        return False
    return any(
        name.endswith(".safetensors") or name == SAFETENSORS_INDEX_FILE
        for name in os.listdir(path)
    )


def _find_pytorch_checkpoint(input_path: str) -> str:
    if os.path.isdir(input_path):
        for filename in PYTORCH_CHECKPOINT_NAMES:
            candidate = os.path.join(input_path, filename)
            if os.path.isfile(candidate):
                return candidate
    return input_path


def import_local_model(
    input_path: str,
    out_dir: str,
    config_path: Optional[str] = None,
    vocab_align: int = DEFAULT_VOCAB_ALIGN,
    transpose_conv1d: Optional[bool] = None,
) -> None:
    """Convert or copy a local GPT-2 model into out_dir/model.bin (+ tokenizer.bin)."""
    os.makedirs(out_dir, exist_ok=True)
    model_bin = os.path.join(out_dir, "model.bin")
    tok_bin = os.path.join(out_dir, "tokenizer.bin")

    # Fast path: input is already a valid karpathy/llm.c .bin file.
    if os.path.isfile(input_path) and input_path.endswith(".bin"):
        try:
            cfg = read_llmc_model_header(input_path)
            if os.path.abspath(input_path) != os.path.abspath(model_bin):
                shutil.copy2(input_path, model_bin)
            print(f"[OK]    Imported llm.c model -> {model_bin} ({cfg.summary()})")
            return
        except ValueError:
            pass

    base_dir = (
        input_path if os.path.isdir(input_path) else os.path.dirname(os.path.abspath(input_path))
    )
    resolved_cfg = config_path or os.path.join(base_dir, "config.json")
    if not os.path.isfile(resolved_cfg):
        raise FileNotFoundError(f"Missing config.json at '{resolved_cfg}'. Pass --config <path>.")

    config = parse_hf_gpt2_config(resolved_cfg, vocab_align=vocab_align)
    print(f"[CONF]  {config.summary()}")

    if _has_safetensors(input_path):
        with SafetensorsReader.from_path(input_path) as reader:
            write_llmc_model(
                model_bin, config, reader.get_gpt2_f32, transpose_conv1d=transpose_conv1d
            )
    else:
        pt_path = _find_pytorch_checkpoint(input_path)
        if not os.path.isfile(pt_path):
            raise FileNotFoundError(f"No recognized model weights found at '{input_path}'")
        _import_pytorch_checkpoint(pt_path, config, model_bin, transpose_conv1d)

    size_mb = os.path.getsize(model_bin) / BYTES_PER_MB
    print(f"[OK]    Wrote {model_bin} ({size_mb:.2f} MB)")
    export_tokenizer_if_present(base_dir, tok_bin)


def main() -> int:
    parser = argparse.ArgumentParser(description="Import a local GPT-2 model into llm.c format.")
    parser.add_argument(
        "--input", required=True, help="Local model dir, .safetensors, .pt/.bin, or llm.c .bin"
    )
    parser.add_argument("--out-dir", default=os.path.join("models", "local_imported"))
    parser.add_argument("--config", default=None)
    parser.add_argument("--vocab-align", type=int, default=DEFAULT_VOCAB_ALIGN)
    orient = parser.add_mutually_exclusive_group()
    orient.add_argument("--transpose-conv1d", action="store_true")
    orient.add_argument("--no-transpose-conv1d", action="store_true")
    args = parser.parse_args()

    transpose: Optional[bool] = None
    if args.transpose_conv1d:
        transpose = True
    elif args.no_transpose_conv1d:
        transpose = False

    import_local_model(args.input, args.out_dir, args.config, args.vocab_align, transpose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
