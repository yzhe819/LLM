#!/usr/bin/env python3
"""Download and import an online pretrained GPT-2 model (HuggingFace or direct .bin URL)."""

from __future__ import annotations

import argparse
import os
import re
import urllib.parse
from typing import Optional

from constants import (
    CONFIG_JSON_FILENAME,
    DEFAULT_DOWNLOADED_SUBDIR,
    DEFAULT_HF_REVISION,
    DEFAULT_VOCAB_ALIGN,
    HF_ALIASES,
    HF_BASE_URL_TEMPLATE,
    HF_RAW_SUBDIR,
    MERGES_TXT_FILENAME,
    MODEL_BIN_FILENAME,
    MODELS_ROOT_DIR,
    SAFETENSORS_INDEX_FILE,
    SAFETENSORS_SINGLE_FILE,
    TOKENIZER_JSON_FILENAME,
    VOCAB_JSON_FILENAME,
)
from http_utils import download_file
from llmc_format import (
    export_safetensors_bundle,
    parse_hf_gpt2_config,
    read_llmc_model_header,
)
from safetensors_reader import resolve_safetensors_shards

__all__ = [
    "download_file",
    "import_from_direct_url",
    "import_from_huggingface",
    "main",
]

_SAFE_HF_PART_RE = re.compile(r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)?$")


def _validate_hf_id(value: str, label: str) -> None:
    if not _SAFE_HF_PART_RE.match(value) or ".." in value.split("/"):
        raise ValueError(f"Invalid HuggingFace {label}: '{value}'")


def _download_hf_tokenizer_artifacts(
    base_url: str,
    raw_dir: str,
    token: Optional[str],
) -> None:
    """Download vocab.json + merges.txt (or fallback tokenizer.json) into raw_dir."""
    has_vocab = download_file(
        f"{base_url}/{VOCAB_JSON_FILENAME}",
        os.path.join(raw_dir, VOCAB_JSON_FILENAME),
        token=token,
        optional=True,
    )
    has_merges = download_file(
        f"{base_url}/{MERGES_TXT_FILENAME}",
        os.path.join(raw_dir, MERGES_TXT_FILENAME),
        token=token,
        optional=True,
    )
    if not (has_vocab and has_merges):
        download_file(
            f"{base_url}/{TOKENIZER_JSON_FILENAME}",
            os.path.join(raw_dir, TOKENIZER_JSON_FILENAME),
            token=token,
            optional=True,
        )


def _download_hf_safetensors_artifacts(
    base_url: str,
    raw_dir: str,
    resolved_repo: str,
    token: Optional[str],
) -> str:
    """Download single-file or sharded safetensors weights and return the local reader path."""
    single_safetensors_path = os.path.join(raw_dir, SAFETENSORS_SINGLE_FILE)
    single_safetensors_url = f"{base_url}/{SAFETENSORS_SINGLE_FILE}"
    if download_file(single_safetensors_url, single_safetensors_path, token=token, optional=True):
        return single_safetensors_path

    index_path = os.path.join(raw_dir, SAFETENSORS_INDEX_FILE)
    index_url = f"{base_url}/{SAFETENSORS_INDEX_FILE}"
    if not download_file(index_url, index_path, token=token, optional=True):
        raise RuntimeError(
            f"Repository '{resolved_repo}' does not publish safetensors weights."
        )

    for relative_shard_name, resolved_shard_path in resolve_safetensors_shards(index_path):
        quoted_shard = urllib.parse.quote(relative_shard_name, safe="/")
        download_file(f"{base_url}/{quoted_shard}", resolved_shard_path, token=token)
    return index_path


def import_from_huggingface(
    repo_id: str,
    out_dir: str,
    revision: str = DEFAULT_HF_REVISION,
    token: Optional[str] = None,
    vocab_align: int = DEFAULT_VOCAB_ALIGN,
) -> None:
    """Download GPT-2 safetensors & tokenizer from HuggingFace and convert to llm.c .bin."""
    resolved_repo = HF_ALIASES.get(repo_id.lower(), repo_id)
    _validate_hf_id(resolved_repo, "repo_id")
    _validate_hf_id(revision, "revision")

    base_url = HF_BASE_URL_TEMPLATE.format(repo=resolved_repo, revision=revision)
    raw_dir = os.path.join(out_dir, HF_RAW_SUBDIR)
    os.makedirs(raw_dir, exist_ok=True)

    config_path = os.path.join(raw_dir, CONFIG_JSON_FILENAME)
    download_file(f"{base_url}/{CONFIG_JSON_FILENAME}", config_path, token=token)
    model_config = parse_hf_gpt2_config(config_path, vocab_align=vocab_align)
    print(f"[CONF]  {model_config.summary()}")

    _download_hf_tokenizer_artifacts(base_url, raw_dir, token)
    safetensors_path = _download_hf_safetensors_artifacts(
        base_url, raw_dir, resolved_repo, token
    )
    export_safetensors_bundle(safetensors_path, raw_dir, out_dir, model_config)


def import_from_direct_url(url: str, out_dir: str) -> None:
    """Download a pre-converted llm.c .bin model directly and verify its header."""
    os.makedirs(out_dir, exist_ok=True)
    model_bin_path = os.path.join(out_dir, MODEL_BIN_FILENAME)
    download_file(url, model_bin_path)
    model_config = read_llmc_model_header(model_bin_path)
    print(f"[OK]    Verified llm.c model: {model_config.summary()}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download & import an online GPT-2 model into llm.c format."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--hf-model",
        help="HuggingFace repo or alias (gpt2, gpt2-medium, distilgpt2, user/repo)",
    )
    source.add_argument("--url", help="Direct http(s) URL to a karpathy/llm.c .bin model file")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--revision", default=DEFAULT_HF_REVISION)
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--vocab-align", type=int, default=DEFAULT_VOCAB_ALIGN)
    args = parser.parse_args()

    if args.hf_model:
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", args.hf_model).strip(".") or "model"
        out_dir = args.out_dir or os.path.join(MODELS_ROOT_DIR, safe_name)
        import_from_huggingface(
            args.hf_model, out_dir, args.revision, args.token, args.vocab_align
        )
    else:
        out_dir = args.out_dir or os.path.join(MODELS_ROOT_DIR, DEFAULT_DOWNLOADED_SUBDIR)
        import_from_direct_url(args.url, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
