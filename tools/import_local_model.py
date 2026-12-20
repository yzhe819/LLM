#!/usr/bin/env python3
"""Import a local GPT-2 model (HF folder, .safetensors, PyTorch .pt/.bin, or llm.c .bin)."""

from __future__ import annotations

import argparse
import array
import os
import shutil
from typing import Any, Optional

from bpe_tokenizer import export_tokenizer_if_present
from constants import (
    BYTES_PER_MB,
    CONFIG_JSON_FILENAME,
    DEFAULT_LOCAL_IMPORT_SUBDIR,
    DEFAULT_VOCAB_ALIGN,
    LLMC_BIN_EXTENSION,
    MODEL_BIN_FILENAME,
    MODELS_ROOT_DIR,
    PYTORCH_CHECKPOINT_NAMES,
    SAFETENSORS_EXTENSION,
    SAFETENSORS_INDEX_FILE,
    SAFETENSORS_INDEX_SUFFIX,
    TOKENIZER_BIN_FILENAME,
)
from llmc_format import (
    GPT2Config,
    export_safetensors_bundle,
    parse_hf_gpt2_config,
    read_llmc_model_header,
    resolve_gpt2_tensor_key,
    write_llmc_model,
)


def _extract_state_dict(raw_checkpoint: object, checkpoint_path: str) -> dict[str, Any]:
    if not isinstance(raw_checkpoint, dict):
        raise ValueError(f"Unrecognized PyTorch checkpoint structure in '{checkpoint_path}'")
    if "state_dict" in raw_checkpoint:
        return raw_checkpoint["state_dict"]
    if isinstance(raw_checkpoint.get("model"), dict):
        return raw_checkpoint["model"]
    return raw_checkpoint


def _pytorch_tensor_to_float32_array(tensor: Any) -> array.array:
    """Convert a contiguous CPU float32 PyTorch tensor to array.array without storage leaks."""
    if hasattr(tensor, "numpy"):
        try:
            values = array.array("f")
            values.frombytes(tensor.numpy().tobytes())
            return values
        except (RuntimeError, ImportError, TypeError, AttributeError):
            pass
    return array.array("f", tensor.reshape(-1).tolist())


def _import_pytorch_checkpoint(
    checkpoint_path: str,
    model_config: GPT2Config,
    output_bin_path: str,
    transpose_conv1d: Optional[bool],
) -> None:
    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for .pt/.pth files. Prefer `.safetensors` (zero deps)."
        ) from exc

    # Use weights_only=True to prevent arbitrary pickle code execution on untrusted checkpoints.
    raw_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = _extract_state_dict(raw_checkpoint, checkpoint_path)

    def get_tensor(suffix: str) -> tuple[array.array, tuple[int, ...]]:
        resolved_key = resolve_gpt2_tensor_key(suffix, state_dict)
        tensor = state_dict[resolved_key].detach().to(torch.float32).contiguous().cpu()
        values = _pytorch_tensor_to_float32_array(tensor)
        shape = tuple(int(dim) for dim in tensor.shape)
        return values, shape

    write_llmc_model(
        output_bin_path, model_config, get_tensor, transpose_conv1d=transpose_conv1d
    )


def _has_safetensors(path: str) -> bool:
    if os.path.isfile(path):
        return path.endswith((SAFETENSORS_EXTENSION, SAFETENSORS_INDEX_SUFFIX))
    if not os.path.isdir(path):
        return False
    return any(
        name.endswith(SAFETENSORS_EXTENSION) or name == SAFETENSORS_INDEX_FILE
        for name in os.listdir(path)
    )


def _find_pytorch_checkpoint(input_path: str) -> str:
    if os.path.isdir(input_path):
        for filename in PYTORCH_CHECKPOINT_NAMES:
            candidate_path = os.path.join(input_path, filename)
            if os.path.isfile(candidate_path):
                return candidate_path
    return input_path


def _try_copy_existing_llmc_bin(
    input_path: str,
    model_bin_path: str,
    tokenizer_bin_path: str,
) -> bool:
    """Fast-path import when input_path is already a valid karpathy/llm.c .bin file."""
    if not (os.path.isfile(input_path) and input_path.endswith(LLMC_BIN_EXTENSION)):
        return False

    try:
        model_config = read_llmc_model_header(input_path)
    except ValueError:
        return False

    if os.path.abspath(input_path) != os.path.abspath(model_bin_path):
        shutil.copy2(input_path, model_bin_path)

    source_dir = os.path.dirname(os.path.abspath(input_path))
    sibling_tokenizer = os.path.join(source_dir, TOKENIZER_BIN_FILENAME)
    if os.path.isfile(sibling_tokenizer) and (
        os.path.abspath(sibling_tokenizer) != os.path.abspath(tokenizer_bin_path)
    ):
        shutil.copy2(sibling_tokenizer, tokenizer_bin_path)

    print(f"[OK]    Imported llm.c model -> {model_bin_path} ({model_config.summary()})")
    return True


def _convert_pytorch_model(
    input_path: str,
    tokenizer_dir: str,
    model_bin_path: str,
    tokenizer_bin_path: str,
    model_config: GPT2Config,
    transpose_conv1d: Optional[bool],
) -> None:
    pytorch_path = _find_pytorch_checkpoint(input_path)
    if not os.path.isfile(pytorch_path):
        raise FileNotFoundError(f"No recognized model weights found at '{input_path}'")

    _import_pytorch_checkpoint(pytorch_path, model_config, model_bin_path, transpose_conv1d)
    size_mb = os.path.getsize(model_bin_path) / BYTES_PER_MB
    print(f"[OK]    Wrote {model_bin_path} ({size_mb:.2f} MB)")
    export_tokenizer_if_present(tokenizer_dir, tokenizer_bin_path)


def import_local_model(
    input_path: str,
    out_dir: str,
    config_path: Optional[str] = None,
    vocab_align: int = DEFAULT_VOCAB_ALIGN,
    transpose_conv1d: Optional[bool] = None,
) -> None:
    """Convert or copy a local GPT-2 model into out_dir/model.bin (+ tokenizer.bin)."""
    os.makedirs(out_dir, exist_ok=True)
    model_bin_path = os.path.join(out_dir, MODEL_BIN_FILENAME)
    tokenizer_bin_path = os.path.join(out_dir, TOKENIZER_BIN_FILENAME)

    if _try_copy_existing_llmc_bin(input_path, model_bin_path, tokenizer_bin_path):
        return

    base_dir = (
        input_path
        if os.path.isdir(input_path)
        else os.path.dirname(os.path.abspath(input_path))
    )
    resolved_config_path = config_path or os.path.join(base_dir, CONFIG_JSON_FILENAME)
    if not os.path.isfile(resolved_config_path):
        raise FileNotFoundError(
            f"Missing config.json at '{resolved_config_path}'. Pass --config <path>."
        )

    model_config = parse_hf_gpt2_config(resolved_config_path, vocab_align=vocab_align)
    print(f"[CONF]  {model_config.summary()}")

    if _has_safetensors(input_path):
        export_safetensors_bundle(
            input_path,
            base_dir,
            out_dir,
            model_config,
            transpose_conv1d=transpose_conv1d,
        )
    else:
        _convert_pytorch_model(
            input_path,
            base_dir,
            model_bin_path,
            tokenizer_bin_path,
            model_config,
            transpose_conv1d,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Import a local GPT-2 model into llm.c format.")
    parser.add_argument(
        "--input",
        required=True,
        help="Local model dir, .safetensors, .pt/.bin, or llm.c .bin",
    )
    default_out_dir = os.path.join(MODELS_ROOT_DIR, DEFAULT_LOCAL_IMPORT_SUBDIR)
    parser.add_argument("--out-dir", default=default_out_dir)
    parser.add_argument("--config", default=None)
    parser.add_argument("--vocab-align", type=int, default=DEFAULT_VOCAB_ALIGN)
    orientation_group = parser.add_mutually_exclusive_group()
    orientation_group.add_argument("--transpose-conv1d", action="store_true")
    orientation_group.add_argument("--no-transpose-conv1d", action="store_true")
    args = parser.parse_args()

    transpose_conv1d: Optional[bool] = None
    if args.transpose_conv1d:
        transpose_conv1d = True
    elif args.no_transpose_conv1d:
        transpose_conv1d = False

    import_local_model(
        args.input, args.out_dir, args.config, args.vocab_align, transpose_conv1d
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
