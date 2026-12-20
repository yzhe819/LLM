"""
Pure-Python GPT-2 Byte-Level BPE Tokenizer + Simple Byte Tokenizer.

Responsibilities:
  1. Load GPT-2 vocabulary from HuggingFace `vocab.json` + `merges.txt`
     (or `tokenizer.json`) with ZERO external packages.
  2. Encode raw text into GPT-2 token IDs and decode token IDs back to bytes.
  3. Export `tokenizer.bin` in exact karpathy/llm.c v2 format.
  4. Provide a 256-token ByteTokenizer for instant offline scratch training.
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Tuple

from constants import (
    BYTE_EOT_TOKEN,
    BYTE_VOCAB_SIZE,
    GPT2_DEFAULT_EOT_ID,
    GPT2_EOT_TOKEN_STR,
)
from llmc_format import write_llmc_tokenizer


def _bytes_to_unicode() -> Dict[int, str]:
    """
    Exact OpenAI GPT-2 byte-to-printable-unicode reversible mapping.
    Maps every byte value 0..255 to a unique printable Unicode character so BPE
    merges operate cleanly on arbitrary UTF-8 byte sequences without whitespace bugs.
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(BYTE_VOCAB_SIZE):
        if b not in bs:
            bs.append(b)
            cs.append(BYTE_VOCAB_SIZE + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


# Standard GPT-2 regex pre-tokenizer (ASCII-compatible pure Python stdlib version)
_GPT2_SPLIT_RE = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


class ByteTokenizer:
    """
    Minimal 256-token raw byte-level tokenizer (token ID == UTF-8 byte value).
    Ideal for training a small GPT-2 model from scratch offline in seconds.
    """

    def __init__(self) -> None:
        self.vocab_size = BYTE_VOCAB_SIZE
        self.eot_token = BYTE_EOT_TOKEN

    def encode(self, text: str) -> List[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: List[int]) -> str:
        return bytes(i for i in ids if 0 <= i < BYTE_VOCAB_SIZE).decode("utf-8", errors="replace")

    def export_llmc(self, output_path: str) -> None:
        token_bytes = [bytes([i]) for i in range(BYTE_VOCAB_SIZE)]
        write_llmc_tokenizer(output_path, token_bytes, self.eot_token)


class GPT2BPETokenizer:
    """Pure-Python GPT-2 Byte-Level BPE tokenizer compatible with HuggingFace repos."""

    def __init__(
        self,
        encoder: Dict[str, int],
        bpe_merges: List[Tuple[str, str]],
        eot_token: int = GPT2_DEFAULT_EOT_ID,
    ) -> None:
        self.encoder = encoder
        self.decoder = {v: k for k, v in encoder.items()}
        self.vocab_size = len(encoder)
        self.eot_token = eot_token

        self.byte_encoder = _bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.bpe_ranks = {pair: rank for rank, pair in enumerate(bpe_merges)}
        self._cache: Dict[str, Tuple[str, ...]] = {}

    @classmethod
    def from_dir(cls, directory: str) -> "GPT2BPETokenizer":
        """Load from a directory containing vocab.json + merges.txt, or tokenizer.json."""
        vocab_path = os.path.join(directory, "vocab.json")
        merges_path = os.path.join(directory, "merges.txt")
        tok_json_path = os.path.join(directory, "tokenizer.json")

        if os.path.isfile(vocab_path) and os.path.isfile(merges_path):
            return cls.from_vocab_merges(vocab_path, merges_path)
        if os.path.isfile(tok_json_path):
            return cls.from_tokenizer_json(tok_json_path)
        raise FileNotFoundError(
            f"No GPT-2 tokenizer files (vocab.json + merges.txt or tokenizer.json) in '{directory}'"
        )

    @classmethod
    def from_vocab_merges(cls, vocab_path: str, merges_path: str) -> "GPT2BPETokenizer":
        with open(vocab_path, "r", encoding="utf-8") as fp:
            encoder: Dict[str, int] = json.load(fp)
        merges: List[Tuple[str, str]] = []
        with open(merges_path, "r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) == 2:
                    merges.append((parts[0], parts[1]))
        eot = encoder.get(GPT2_EOT_TOKEN_STR, len(encoder) - 1)
        return cls(encoder, merges, eot_token=eot)

    @classmethod
    def from_tokenizer_json(cls, tok_json_path: str) -> "GPT2BPETokenizer":
        with open(tok_json_path, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        model = data["model"]
        encoder: Dict[str, int] = dict(model["vocab"])
        for added in data.get("added_tokens", []):
            encoder[added["content"]] = int(added["id"])
        merges: List[Tuple[str, str]] = []
        for entry in model.get("merges", []):
            if isinstance(entry, str):
                parts = entry.split()
                if len(parts) == 2:
                    merges.append((parts[0], parts[1]))
            elif isinstance(entry, list) and len(entry) == 2:
                merges.append((entry[0], entry[1]))
        eot = encoder.get(GPT2_EOT_TOKEN_STR, len(encoder) - 1)
        return cls(encoder, merges, eot_token=eot)

    def _bpe(self, token: str) -> Tuple[str, ...]:
        cached = self._cache.get(token)
        if cached is not None:
            return cached

        word = tuple(token)
        if len(word) <= 1:
            self._cache[token] = word
            return word

        while True:
            best_pair: Optional[Tuple[str, str]] = None
            best_rank = float("inf")
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                rank = self.bpe_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair

            if best_pair is None:
                break

            first, second = best_pair
            new_word: List[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break

        self._cache[token] = word
        return word

    def encode(self, text: str) -> List[int]:
        """Encode UTF-8 text to GPT-2 BPE token IDs using pure Python stdlib."""
        tokens: List[int] = []
        for match in _GPT2_SPLIT_RE.findall(text):
            encoded_word = "".join(self.byte_encoder[b] for b in match.encode("utf-8"))
            for bpe_tok in self._bpe(encoded_word):
                tid = self.encoder.get(bpe_tok)
                if tid is not None:
                    tokens.append(tid)
        return tokens

    def token_id_to_bytes(self, token_id: int) -> bytes:
        piece = self.decoder.get(token_id, "")
        if piece == GPT2_EOT_TOKEN_STR:
            return GPT2_EOT_TOKEN_STR.encode("utf-8")
        # Standard BPE tokens map every unicode char back to its original byte
        if all(ch in self.byte_decoder for ch in piece):
            return bytes(self.byte_decoder[ch] for ch in piece)
        return piece.encode("utf-8")

    def decode(self, ids: List[int]) -> str:
        raw = b"".join(self.token_id_to_bytes(i) for i in ids)
        return raw.decode("utf-8", errors="replace")

    def export_llmc(self, output_path: str) -> None:
        if not self.decoder:
            raise ValueError("Cannot export empty tokenizer vocabulary.")
        max_id = max(self.decoder.keys())
        token_bytes = [self.token_id_to_bytes(i) for i in range(max_id + 1)]
        write_llmc_tokenizer(output_path, token_bytes, self.eot_token)


def export_tokenizer_if_present(source_dir: str, out_path: str) -> bool:
    """Export HuggingFace GPT-2 tokenizer files from `source_dir` to `out_path` if available."""
    try:
        tok = GPT2BPETokenizer.from_dir(source_dir)
    except FileNotFoundError:
        print("[INFO]  No HuggingFace tokenizer files found; skipped tokenizer.bin.")
        return False
    tok.export_llmc(out_path)
    print(f"[OK]    Wrote {out_path} (vocab={tok.vocab_size}, eot={tok.eot_token})")
    return True
