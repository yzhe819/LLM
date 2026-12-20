#!/usr/bin/env python3
"""
Download and import an online pretrained GPT-2 model into llm.c format.

Supports:
  1. Any GPT-2 architecture model on HuggingFace Hub (zero dependencies!):
       python3 tools/import_online_model.py --hf-model openai-community/gpt2
       python3 tools/import_online_model.py --hf-model gpt2-medium
       python3 tools/import_online_model.py --hf-model distilgpt2
  2. Direct URL download of an already-converted llm.c `.bin` model file:
       python3 tools/import_online_model.py --url https://.../gpt2_124M.bin

Downloads raw files into a cache folder, verifies shapes, converts weights into
karpathy/llm.c v3 `model.bin`, and exports `tokenizer.bin` ready for `./llm`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Dict, List, Optional

from bpe_tokenizer import GPT2BPETokenizer
from llmc_format import GPT2Config, read_llmc_model_header, write_llmc_model
from safetensors_reader import SafetensorsReader

# Friendly aliases for official OpenAI GPT-2 checkpoints on HuggingFace
HF_ALIASES: Dict[str, str] = {
    "gpt2":        "openai-community/gpt2",
    "gpt2-small":  "openai-community/gpt2",
    "gpt2-124m":   "openai-community/gpt2",
    "gpt2-medium": "openai-community/gpt2-medium",
    "gpt2-large":  "openai-community/gpt2-large",
    "gpt2-xl":     "openai-community/gpt2-xl",
    "distilgpt2":  "distilbert/distilgpt2",
}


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
    headers = {"User-Agent": "modular-llm-c/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, headers=headers)
    tmp_path = dest_path + ".part"

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            total = resp.headers.get("Content-Length")
            total_bytes = int(total) if total and total.isdigit() else 0
            downloaded = 0
            chunk_size = 1024 * 256  # 256 KB

            print(f"[DOWN]  {url}")
            with open(tmp_path, "wb") as out:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total_bytes > 0:
                        pct = 100.0 * downloaded / total_bytes
                        mb = downloaded / (1024 * 1024)
                        tot_mb = total_bytes / (1024 * 1024)
                        sys.stdout.write(f"\r        {mb:7.2f} / {tot_mb:7.2f} MB ({pct:5.1f}%)")
                        sys.stdout.flush()
            if total_bytes > 0:
                sys.stdout.write("\n")
            os.replace(tmp_path, dest_path)
            return True
    except urllib.error.HTTPError as err:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        if optional and err.code in (404, 403):
            return False
        raise RuntimeError(f"HTTP {err.code} downloading {url}: {err.reason}") from err
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def parse_hf_gpt2_config(config_path: str, vocab_align: int = 128) -> GPT2Config:
    with open(config_path, "r", encoding="utf-8") as fp:
        cfg = json.load(fp)

    model_type = cfg.get("model_type", "gpt2")
    if model_type != "gpt2":
        print(f"[WARN]  config.json reports model_type='{model_type}' (expected 'gpt2').")

    vocab_size = int(cfg["vocab_size"])
    max_seq_len = int(cfg.get("n_positions") or cfg.get("n_ctx") or 1024)
    num_layers = int(cfg["n_layer"])
    num_heads = int(cfg["n_head"])
    channels = int(cfg["n_embd"])
    padded_vocab = GPT2Config.pad_vocab(vocab_size, vocab_align)

    return GPT2Config(
        max_seq_len=max_seq_len,
        vocab_size=vocab_size,
        num_layers=num_layers,
        num_heads=num_heads,
        channels=channels,
        padded_vocab_size=padded_vocab,
    )


def import_from_huggingface(
    repo_id: str,
    out_dir: str,
    revision: str = "main",
    token: Optional[str] = None,
    vocab_align: int = 128,
) -> None:
    resolved_repo = HF_ALIASES.get(repo_id.lower(), repo_id)
    base_url = f"https://huggingface.co/{resolved_repo}/resolve/{revision}"
    raw_dir = os.path.join(out_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    print(f"=== Importing HuggingFace model: {resolved_repo} ===")

    # 1. Download config.json
    config_path = os.path.join(raw_dir, "config.json")
    download_file(f"{base_url}/config.json", config_path, token=token)
    config = parse_hf_gpt2_config(config_path, vocab_align=vocab_align)
    print(
        f"[CONF]  L={config.num_layers}, NH={config.num_heads}, C={config.channels}, "
        f"V={config.vocab_size} (padded={config.padded_vocab_size}), maxT={config.max_seq_len}"
    )

    # 2. Download tokenizer files (vocab.json + merges.txt, or tokenizer.json)
    vocab_ok = download_file(
        f"{base_url}/vocab.json", os.path.join(raw_dir, "vocab.json"), token=token, optional=True
    )
    merges_ok = download_file(
        f"{base_url}/merges.txt", os.path.join(raw_dir, "merges.txt"), token=token, optional=True
    )
    if not (vocab_ok and merges_ok):
        download_file(
            f"{base_url}/tokenizer.json",
            os.path.join(raw_dir, "tokenizer.json"),
            token=token,
            optional=True,
        )

    # 3. Download safetensors weights (supports both single-file and sharded repos)
    single_st = os.path.join(raw_dir, "model.safetensors")
    has_single = download_file(
        f"{base_url}/model.safetensors", single_st, token=token, optional=True
    )
    if has_single:
        reader = SafetensorsReader.from_path(single_st)
    else:
        index_path = os.path.join(raw_dir, "model.safetensors.index.json")
        has_index = download_file(
            f"{base_url}/model.safetensors.index.json", index_path, token=token, optional=True
        )
        if not has_index:
            raise RuntimeError(
                f"Repository '{resolved_repo}' does not publish model.safetensors. "
                "If it only has pytorch_model.bin, download it locally and use tools/import_local_model.py."
            )
        with open(index_path, "r", encoding="utf-8") as fp:
            index_data = json.load(fp)
        shard_names: List[str] = sorted(set(index_data["weight_map"].values()))
        for shard in shard_names:
            download_file(f"{base_url}/{shard}", os.path.join(raw_dir, shard), token=token)
        reader = SafetensorsReader.from_path(index_path)

    # 4. Convert safetensors -> karpathy/llm.c v3 model.bin
    model_bin_path = os.path.join(out_dir, "model.bin")
    print(f"[CONV]  Converting weights -> {model_bin_path} ...")
    write_llmc_model(model_bin_path, config, reader.get_gpt2_f32)
    size_mb = os.path.getsize(model_bin_path) / (1024 * 1024)
    print(f"[OK]    Wrote {model_bin_path} ({size_mb:.2f} MB, {config.total_parameters():,} params)")

    # 5. Export tokenizer.bin
    tok_bin_path = os.path.join(out_dir, "tokenizer.bin")
    try:
        tok = GPT2BPETokenizer.from_dir(raw_dir)
        tok.export_llmc(tok_bin_path)
        print(f"[OK]    Wrote {tok_bin_path} (vocab={tok.vocab_size}, eot={tok.eot_token})")
    except FileNotFoundError:
        print("[WARN]  No tokenizer files found in repo; skipped tokenizer.bin export.")

    print("\nReady! Try generating text or fine-tuning:")
    print(f'  ./llm generate --model {model_bin_path} --tokenizer {tok_bin_path} --prompt "Hello world"')
    print(f"  ./llm train    --model {model_bin_path} --train-data data/train.bin --steps 50")


def import_from_direct_url(url: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    model_bin_path = os.path.join(out_dir, "model.bin")
    download_file(url, model_bin_path)
    cfg = read_llmc_model_header(model_bin_path)
    print(
        f"[OK]    Verified llm.c model: L={cfg.num_layers}, NH={cfg.num_heads}, "
        f"C={cfg.channels}, V={cfg.vocab_size} (padded={cfg.padded_vocab_size})"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download & import an online GPT-2 model into llm.c format."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--hf-model",
        help="HuggingFace model ID or alias (e.g. gpt2, gpt2-medium, distilgpt2, user/repo)",
    )
    src.add_argument(
        "--url",
        help="Direct URL to a pre-converted karpathy/llm.c .bin model file",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory (default: models/<sanitized-model-name>)",
    )
    parser.add_argument("--revision", default="main", help="HuggingFace git revision/branch")
    parser.add_argument(
        "--token",
        default=os.environ.get("HF_TOKEN"),
        help="Optional HuggingFace access token (or set HF_TOKEN env var)",
    )
    parser.add_argument(
        "--vocab-align",
        type=int,
        default=128,
        help="Pad vocab_size to a multiple of this alignment (default: 128, matching llm.c)",
    )

    args = parser.parse_args()

    if args.hf_model:
        safe_name = args.hf_model.replace("/", "_")
        out_dir = args.out_dir or os.path.join("models", safe_name)
        import_from_huggingface(
            args.hf_model,
            out_dir,
            revision=args.revision,
            token=args.token,
            vocab_align=args.vocab_align,
        )
    else:
        out_dir = args.out_dir or os.path.join("models", "downloaded")
        import_from_direct_url(args.url, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
