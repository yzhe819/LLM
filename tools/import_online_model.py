#!/usr/bin/env python3
"""Download and import an online pretrained GPT-2 model (HuggingFace or direct .bin URL)."""

from __future__ import annotations

import argparse
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional

from bpe_tokenizer import export_tokenizer_if_present
from constants import (
    ALLOWED_URL_SCHEMES,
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
from llmc_format import parse_hf_gpt2_config, read_llmc_model_header, write_llmc_model
from safetensors_reader import SafetensorsReader, resolve_safetensors_shards

_SAFE_HF_PART_RE = re.compile(r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)?$")


def _validate_http_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ALLOWED_URL_SCHEMES or not parsed.netloc:
        raise ValueError(f"Unsupported or unsafe URL (only http/https allowed): '{url}'")


def _validate_hf_id(value: str, label: str) -> None:
    if not _SAFE_HF_PART_RE.match(value) or ".." in value.split("/"):
        raise ValueError(f"Invalid HuggingFace {label}: '{value}'")


def _parse_content_length(headers) -> int:
    raw = headers.get("Content-Length")
    if raw and raw.isdigit():
        return int(raw)
    return 0


def download_file(
    url: str,
    dest_path: str,
    token: Optional[str] = None,
    optional: bool = False,
) -> bool:
    """Download an http(s) URL atomically to dest_path, reusing any non-empty cached copy."""
    _validate_http_url(url)
    if os.path.isfile(dest_path) and os.path.getsize(dest_path) > 0:
        print(f"[CACHE] Using existing {dest_path}")
        return True

    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    headers = {"User-Agent": HTTP_USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    request = urllib.request.Request(url, headers=headers)
    tmp_path = dest_path + ".part"
    try:
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_SEC) as resp:
            if hasattr(resp, "geturl"):
                _validate_http_url(resp.geturl())

            total_bytes = _parse_content_length(resp.headers)
            downloaded = 0
            print(f"[DOWN]  {url}")

            with open(tmp_path, "wb") as out:
                while True:
                    chunk = resp.read(DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total_bytes > 0:
                        done_mb = downloaded / BYTES_PER_MB
                        total_mb = total_bytes / BYTES_PER_MB
                        pct = 100.0 * downloaded / total_bytes
                        sys.stdout.write(
                            f"\r        {done_mb:7.2f} / {total_mb:7.2f} MB ({pct:5.1f}%)"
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
    """Download GPT-2 safetensors & tokenizer from HuggingFace and convert to llm.c .bin."""
    resolved_repo = HF_ALIASES.get(repo_id.lower(), repo_id)
    _validate_hf_id(resolved_repo, "repo_id")
    _validate_hf_id(revision, "revision")

    base_url = HF_BASE_URL_TEMPLATE.format(repo=resolved_repo, revision=revision)
    raw_dir = os.path.join(out_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    config_path = os.path.join(raw_dir, "config.json")
    download_file(f"{base_url}/config.json", config_path, token=token)
    config = parse_hf_gpt2_config(config_path, vocab_align=vocab_align)
    print(f"[CONF]  {config.summary()}")

    vocab_ok = download_file(
        f"{base_url}/vocab.json",
        os.path.join(raw_dir, "vocab.json"),
        token=token,
        optional=True,
    )
    merges_ok = download_file(
        f"{base_url}/merges.txt",
        os.path.join(raw_dir, "merges.txt"),
        token=token,
        optional=True,
    )
    if not (vocab_ok and merges_ok):
        download_file(
            f"{base_url}/tokenizer.json",
            os.path.join(raw_dir, "tokenizer.json"),
            token=token,
            optional=True,
        )

    single_st = os.path.join(raw_dir, SAFETENSORS_SINGLE_FILE)
    single_url = f"{base_url}/{SAFETENSORS_SINGLE_FILE}"
    if download_file(single_url, single_st, token=token, optional=True):
        reader_path = single_st
    else:
        index_path = os.path.join(raw_dir, SAFETENSORS_INDEX_FILE)
        index_url = f"{base_url}/{SAFETENSORS_INDEX_FILE}"
        if not download_file(index_url, index_path, token=token, optional=True):
            raise RuntimeError(
                f"Repository '{resolved_repo}' does not publish safetensors weights."
            )
        for shard_rel, dest_abs in resolve_safetensors_shards(index_path):
            shard_url = f"{base_url}/{urllib.parse.quote(shard_rel, safe='/')}"
            download_file(shard_url, dest_abs, token=token)
        reader_path = index_path

    model_bin = os.path.join(out_dir, "model.bin")
    tok_bin = os.path.join(out_dir, "tokenizer.bin")
    with SafetensorsReader.from_path(reader_path) as reader:
        write_llmc_model(model_bin, config, reader.get_gpt2_f32)

    size_mb = os.path.getsize(model_bin) / BYTES_PER_MB
    print(f"[OK]    Wrote {model_bin} ({size_mb:.2f} MB)")
    export_tokenizer_if_present(raw_dir, tok_bin)


def import_from_direct_url(url: str, out_dir: str) -> None:
    """Download a pre-converted llm.c .bin model directly and verify its header."""
    os.makedirs(out_dir, exist_ok=True)
    model_bin = os.path.join(out_dir, "model.bin")
    download_file(url, model_bin)
    cfg = read_llmc_model_header(model_bin)
    print(f"[OK]    Verified llm.c model: {cfg.summary()}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download & import an online GPT-2 model into llm.c format."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--hf-model", help="HuggingFace repo or alias (gpt2, gpt2-medium, distilgpt2, user/repo)"
    )
    source.add_argument("--url", help="Direct http(s) URL to a karpathy/llm.c .bin model file")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--vocab-align", type=int, default=DEFAULT_VOCAB_ALIGN)
    args = parser.parse_args()

    if args.hf_model:
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", args.hf_model).strip(".") or "model"
        out_dir = args.out_dir or os.path.join("models", safe_name)
        import_from_huggingface(
            args.hf_model, out_dir, args.revision, args.token, args.vocab_align
        )
    else:
        out_dir = args.out_dir or os.path.join("models", "downloaded")
        import_from_direct_url(args.url, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
