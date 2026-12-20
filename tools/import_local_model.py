#!/usr/bin/env python3
"""
Import your own local model into karpathy/llm.c `.bin` format.

Supported local sources:
  1. Local HuggingFace directory (`config.json` + `model.safetensors` or sharded safetensors)
  2. Standalone `.safetensors` file (provide `--config path/to/config.json`)
  3. Local PyTorch checkpoint (`.pt`, `.pth`, or `pytorch_model.bin`, if PyTorch is installed)
  4. Existing `llm.c` `.bin` model file (validates integrity and copies to output path)

Example:
  python3 tools/import_local_model.py --input /path/to/my-gpt2-folder --out-dir models/my_model
"""

from __future__ import annotations

import argparse
import array
import json
import os
import shutil
from typing import Dict, Optional, Tuple

from bpe_tokenizer import GPT2BPETokenizer
from import_online_model import parse_hf_gpt2_config
from llmc_format import GPT2Config, read_llmc_model_header, write_llmc_model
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
            "Options:\n"
            "  1. Export your model to `.safetensors` (supported with ZERO dependencies!), OR\n"
            "  2. Install PyTorch: `pip3 install torch`"
        ) from exc

    raw_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(raw_obj, dict) and "state_dict" in raw_obj:
        state_dict = raw_obj["state_dict"]
    elif isinstance(raw_obj, dict) and "model" in raw_obj and isinstance(raw_obj["model"], dict):
        state_dict = raw_obj["model"]
    elif isinstance(raw_obj, dict):
        state_dict = raw_obj
    else:
        raise ValueError(f"Unrecognized PyTorch checkpoint structure in '{ckpt_path}'")

    def get_tensor(suffix: str) -> Tuple[array.array, Tuple[int, ...]]:
        for candidate in (suffix, f"transformer.{suffix}", f"model.{suffix}", f"_orig_mod.transformer.{suffix}"):
            if candidate in state_dict:
                t = state_dict[candidate].detach().to(torch.float32).contiguous().cpu()
                arr = array.array("f")
                arr.frombytes(t.numpy().tobytes() if hasattr(t, "numpy") else bytes(t.untyped_storage()))
                return arr, tuple(int(d) for d in t.shape)
        raise KeyError(f"Tensor '{suffix}' not found in PyTorch state_dict.")

    write_llmc_model(output_bin, config, get_tensor, transpose_conv1d=transpose_conv1d)


def import_local_model(
    input_path: str,
    out_dir: str,
    config_path: Optional[str] = None,
    vocab_align: int = 128,
    transpose_conv1d: Optional[bool] = None,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    model_bin_path = os.path.join(out_dir, "model.bin")
    tok_bin_path = os.path.join(out_dir, "tokenizer.bin")

    # Case 1: Already an llm.c .bin file -> validate & copy
    if os.path.isfile(input_path) and input_path.endswith(".bin"):
        try:
            cfg = read_llmc_model_header(input_path)
            if os.path.abspath(input_path) != os.path.abspath(model_bin_path):
                shutil.copy2(input_path, model_bin_path)
            print(
                f"[OK]    Validated & imported llm.c model -> {model_bin_path}\n"
                f"        L={cfg.num_layers}, NH={cfg.num_heads}, C={cfg.channels}, "
                f"V={cfg.vocab_size} (padded={cfg.padded_vocab_size})"
            )
            return
        except ValueError:
            pass  # Not an llm.c header -> fall through to PyTorch pytorch_model.bin

    # Locate config.json
    base_dir = input_path if os.path.isdir(input_path) else os.path.dirname(os.path.abspath(input_path))
    resolved_config = config_path or os.path.join(base_dir, "config.json")
    if not os.path.isfile(resolved_config):
        raise FileNotFoundError(
            f"Could not find config.json at '{resolved_config}'. Pass --config <path/to/config.json>."
        )
    config = parse_hf_gpt2_config(resolved_config, vocab_align=vocab_align)
    print(
        f"[CONF]  L={config.num_layers}, NH={config.num_heads}, C={config.channels}, "
        f"V={config.vocab_size} (padded={config.padded_vocab_size}), maxT={config.max_seq_len}"
    )

    # Case 2: Safetensors (directory, .safetensors file, or .index.json)
    use_safetensors = False
    if os.path.isfile(input_path) and (
        input_path.endswith(".safetensors") or input_path.endswith(".index.json")
    ):
        use_safetensors = True
    elif os.path.isdir(input_path):
        if os.path.isfile(os.path.join(input_path, "model.safetensors")) or os.path.isfile(
            os.path.join(input_path, "model.safetensors.index.json")
        ) or any(f.endswith(".safetensors") for f in os.listdir(input_path)):
            use_safetensors = True

    if use_safetensors:
        reader = SafetensorsReader.from_path(input_path)
        print(f"[CONV]  Converting local safetensors -> {model_bin_path} ...")
        write_llmc_model(
            model_bin_path, config, reader.get_gpt2_f32, transpose_conv1d=transpose_conv1d
        )
    else:
        # Case 3: PyTorch checkpoint
        pt_path = input_path
        if os.path.isdir(input_path):
            for name in ("pytorch_model.bin", "model.pt", "model.pth", "checkpoint.pt"):
                candidate = os.path.join(input_path, name)
                if os.path.isfile(candidate):
                    pt_path = candidate
                    break
        if not os.path.isfile(pt_path):
            raise FileNotFoundError(f"No recognized model weights found at '{input_path}'")
        print(f"[CONV]  Converting local PyTorch checkpoint '{pt_path}' -> {model_bin_path} ...")
        _import_pytorch_checkpoint(pt_path, config, model_bin_path, transpose_conv1d)

    size_mb = os.path.getsize(model_bin_path) / (1024 * 1024)
    print(f"[OK]    Wrote {model_bin_path} ({size_mb:.2f} MB, {config.total_parameters():,} params)")

    # Export tokenizer.bin if tokenizer files exist alongside the model
    try:
        tok = GPT2BPETokenizer.from_dir(base_dir)
        tok.export_llmc(tok_bin_path)
        print(f"[OK]    Wrote {tok_bin_path} (vocab={tok.vocab_size}, eot={tok.eot_token})")
    except FileNotFoundError:
        print("[INFO]  No HuggingFace tokenizer files found in source folder; skipped tokenizer.bin.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Import a local GPT-2 model (safetensors, PyTorch, or llm.c .bin) into llm.c format."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to local model folder, .safetensors file, .pt/.bin file, or llm.c .bin file",
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.join("models", "local_imported"),
        help="Output directory for converted model.bin and tokenizer.bin",
    )
    parser.add_argument("--config", default=None, help="Explicit path to config.json (if separate)")
    parser.add_argument("--vocab-align", type=int, default=128, help="Vocab padding alignment (default: 128)")
    orient = parser.add_mutually_exclusive_group()
    orient.add_argument(
        "--transpose-conv1d",
        action="store_true",
        help="Force transposing HF Conv1D (in, out) weights to (out, in)",
    )
    orient.add_argument(
        "--no-transpose-conv1d",
        action="store_true",
        help="Treat weights as already in nn.Linear (out, in) layout",
    )

    args = parser.parse_args()
    transpose: Optional[bool] = None
    if args.transpose_conv1d:
        transpose = True
    elif args.no_transpose_conv1d:
        transpose = False

    import_local_model(
        input_path=args.input,
        out_dir=args.out_dir,
        config_path=args.config,
        vocab_align=args.vocab_align,
        transpose_conv1d=transpose,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
