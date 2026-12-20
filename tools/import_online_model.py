#!/usr/bin/env python3
"""
Download and import an online pretrained GPT-2 model into llm.c format.

Supports any GPT-2 HuggingFace repo (gpt2, gpt2-medium, gpt2-large, gpt2-xl,
distilgpt2, or custom repo ID) as well as direct `.bin` URLs — zero external packages.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import List, Optional

from bpe_tokenizer import export_tokenizer_if_present
from constants import (
    BYTES_PER_MB,
    DEFAULT_VOCAB_ALIGN,
    DOWNLOAD_CHUNK_BYTES,
    HF_ALIASES,
    HF_BASE_URL_TEMPLATE,
    HTTP_OPTIONAL_MISSING_CODES,
    HTTP_TIMEOUT_SEC,
    HTTP_USER_AGENT,
    SAFETENSORS_INDEX_FILE,
    SAFETENSORS_SINGLE_FILE,
)
from llmc_format import (
    parse_hf_gpt2_config,
    read_llmc_model_header,
    write_llmc_model,
)
from safetensors_reader import SafetensorsReader


def download_file(
    url: str,
    dest_path: str,
    token: Optional[str] = None,
    optional: bool = False,
) -> bool:
    """Download `url` to `dest_path` atomically with a live progress display."""
    if os.path.isfile(dest_path) and os.path.getsize(dest_path) > 0:
        print(f"[CACHE] Using existing {dest_path}")
        return True

    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    headers = {"User-Agent": HTTP_USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, headers=headers)
    tmp_path = dest_path + ".part"

    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SEC) as resp:
            total = resp.headers.get("Content-Length")
            total_bytes = int(total) if total and total.isdigit() else 0
            downloaded = 0

            print(f"[DOWN]  {url}")
            with open(tmp_path, "wb") as out:
                while chunk := resp.read(DOWNLOAD_CHUNK_BYTES):
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total_bytes > 0:
                        pct = 100.0 * downloaded / total_bytes
                        sys.stdout.write(
                            f"\r        {downloaded / BYTES_PER_MB:7.2f} / {total_bytes / BYTES_PER_MB:7.2f} MB ({pct:5.1f}%)"
                        )
                        sys.stdout.flush()
            if total_bytes > 0:
                sys.stdout.write("\n")
            os.replace(tmp_path, dest_path)
            return True
    except urllib.error.HTTPError as err:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        if optional and err.code in HTTP_OPTIONAL_MISSING_CODES:
            return False
        raise RuntimeError(f"HTTP {err.code} downloading {url}: {err.reason}") from err
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def import_from_huggingface(
    repo_id: str,
    out_dir: str,
    revision: str = "main",
    token: Optional[str] = None,
    vocab_align: int = DEFAULT_VOCAB_ALIGN,
) -> None:
    resolved_repo = HF_ALIASES.get(repo_id.lower(), repo_id)
    base_url = HF_BASE_URL_TEMPLATE.format(repo=resolved_repo, revision=revision)
    raw_dir = os.path.join(out_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    print(f"=== Importing HuggingFace model: {resolved_repo} ===")

    config_path = os.path.join(raw_dir, "config.json")
    download_file(f"{base_url}/config.json", config_path, token=token)
    config = parse_hf_gpt2_config(config_path, vocab_align=vocab_align)
    print(f"[CONF]  {config.summary()}")

    # Tokenizer files
    vocab_ok = download_file(f"{base_url}/vocab.json", os.path.join(raw_dir, "vocab.json"), token=token, optional=True)
    merges_ok = download_file(f"{base_url}/merges.txt", os.path.join(raw_dir, "merges.txt"), token=token, optional=True)
    if not (vocab_ok and merges_ok):
        download_file(f"{base_url}/tokenizer.json", os.path.join(raw_dir, "tokenizer.json"), token=token, optional=True)

    # Weights (single or sharded safetensors)
    single_st = os.path.join(raw_dir, SAFETENSORS_SINGLE_FILE)
    if download_file(f"{base_url}/{SAFETENSORS_SINGLE_FILE}", single_st, token=token, optional=True):
        reader_path = single_st
    else:
        index_path = os.path.join(raw_dir, SAFETENSORS_INDEX_FILE)
        if not download_file(f"{base_url}/{SAFETENSORS_INDEX_FILE}", index_path, token=token, optional=True):
            raise RuntimeError(
                f"Repository '{resolved_repo}' does not publish safetensors weights. "
                "Download locally and use tools/import_local_model.py."
            )
        raw_real = os.path.realpath(raw_dir)
        with open(index_path, "r", encoding="utf-8") as fp:
            shards: List[str] = sorted(set(json.load(fp)["weight_map"].values()))
        for shard in shards:
            shard_dest = os.path.realpath(os.path.join(raw_real, shard))
            if os.path.commonpath([raw_real, shard_dest]) != raw_real:
                raise ValueError(f"Unsafe shard path traversal rejected: '{shard}'")
            download_file(f"{base_url}/{shard}", shard_dest, token=token)
        reader_path = index_path

    model_bin = os.path.join(out_dir, "model.bin")
    print(f"[CONV]  Converting weights -> {model_bin} ...")
    with SafetensorsReader.from_path(reader_path) as reader:
        write_llmc_model(model_bin, config, reader.get_gpt2_f32)
    print(f"[OK]    Wrote {model_bin} ({os.path.getsize(model_bin) / BYTES_PER_MB:.2f} MB, {config.total_parameters():,} params)")

    tok_bin = os.path.join(out_dir, "tokenizer.bin")
    export_tokenizer_if_present(raw_dir, tok_bin)

    merges_path = os.path.join(raw_dir, "merges.txt")
    merges_flag = f" --merges {merges_path}" if os.path.isfile(merges_path) else ""
    print(f'\nReady!\n  ./llm generate --model {model_bin} --tokenizer {tok_bin}{merges_flag} --prompt "Hello world"')
    print(f"  ./llm train    --model {model_bin} --train-data data/train.bin --steps 50")


def import_from_direct_url(url: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    model_bin = os.path.join(out_dir, "model.bin")
    download_file(url, model_bin)
    cfg = read_llmc_model_header(model_bin)
    print(f"[OK]    Verified llm.c model: {cfg.summary()}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download & import an online GPT-2 model into llm.c format.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf-model", help="HuggingFace repo or alias (gpt2, gpt2-medium, distilgpt2, user/repo)")
    src.add_argument("--url", help="Direct URL to a karpathy/llm.c .bin model file")
    parser.add_argument("--out-dir", default=None, help="Output directory")
    parser.add_argument("--revision", default="main", help="HuggingFace branch/tag")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"), help="HuggingFace token")
    parser.add_argument("--vocab-align", type=int, default=DEFAULT_VOCAB_ALIGN, help="Vocab padding alignment")
    args = parser.parse_args()

    if args.hf_model:
        out_dir = args.out_dir or os.path.join("models", args.hf_model.replace("/", "_"))
        import_from_huggingface(args.hf_model, out_dir, args.revision, args.token, args.vocab_align)
    else:
        import_from_direct_url(args.url, args.out_dir or os.path.join("models", "downloaded"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
