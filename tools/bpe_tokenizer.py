"""Zero-dependency pure-Python GPT-2 Byte-Level BPE and Byte tokenizers."""

from __future__ import annotations

import json
import os
import re

from constants import (
    BYTE_EOT_TOKEN,
    BYTE_VOCAB_SIZE,
    GPT2_DEFAULT_EOT_ID,
    GPT2_EOT_TOKEN_STR,
)
from llmc_format import write_llmc_tokenizer

# Standard GPT-2 pre-tokenization pattern (matches OpenAI / HuggingFace GPT-2).
_GPT2_SPLIT_RE = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


def _bytes_to_unicode() -> dict[int, str]:
    """Build OpenAI's reversible 256-byte -> printable Unicode codepoint table."""
    byte_ids = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    codepoints = list(byte_ids)
    next_extra = BYTE_VOCAB_SIZE
    for b in range(BYTE_VOCAB_SIZE):
        if b not in byte_ids:
            byte_ids.append(b)
            codepoints.append(next_extra)
            next_extra += 1
    return {b: chr(cp) for b, cp in zip(byte_ids, codepoints)}


class ByteTokenizer:
    """256-token UTF-8 byte tokenizer for instant offline scratch training."""

    def __init__(self) -> None:
        self.vocab_size = BYTE_VOCAB_SIZE
        self.eot_token = BYTE_EOT_TOKEN

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        valid = bytes(i for i in ids if 0 <= i < BYTE_VOCAB_SIZE)
        return valid.decode("utf-8", errors="replace")

    def export_llmc(self, output_path: str) -> None:
        token_table = [bytes([i]) for i in range(BYTE_VOCAB_SIZE)]
        write_llmc_tokenizer(output_path, token_table, self.eot_token)


class GPT2BPETokenizer:
    """Pure-Python GPT-2 Byte-Level BPE tokenizer compatible with HuggingFace repos."""

    def __init__(
        self,
        encoder: dict[str, int],
        bpe_merges: list[tuple[str, str]],
        eot_token: int = GPT2_DEFAULT_EOT_ID,
    ) -> None:
        self.encoder = encoder
        self.decoder = {token_id: text for text, token_id in encoder.items()}
        self.vocab_size = len(encoder)
        self.eot_token = eot_token
        self.byte_encoder = _bytes_to_unicode()
        self.byte_decoder = {ch: byte_val for byte_val, ch in self.byte_encoder.items()}
        self.bpe_ranks = {pair: rank for rank, pair in enumerate(bpe_merges)}
        self._cache: dict[str, tuple[str, ...]] = {}

    @classmethod
    def from_dir(cls, directory: str) -> GPT2BPETokenizer:
        vocab_path = os.path.join(directory, "vocab.json")
        merges_path = os.path.join(directory, "merges.txt")
        tok_json_path = os.path.join(directory, "tokenizer.json")
        if os.path.isfile(vocab_path) and os.path.isfile(merges_path):
            return cls.from_vocab_merges(vocab_path, merges_path)
        if os.path.isfile(tok_json_path):
            return cls.from_tokenizer_json(tok_json_path)
        raise FileNotFoundError(f"No GPT-2 tokenizer files found in '{directory}'")

    @classmethod
    def from_vocab_merges(cls, vocab_path: str, merges_path: str) -> GPT2BPETokenizer:
        with open(vocab_path, "r", encoding="utf-8") as fp:
            encoder = json.load(fp)

        merges: list[tuple[str, str]] = []
        with open(merges_path, "r", encoding="utf-8") as fp:
            for line in fp:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                parts = stripped.split()
                if len(parts) == 2:
                    merges.append((parts[0], parts[1]))

        eot_token = encoder.get(GPT2_EOT_TOKEN_STR, len(encoder) - 1)
        return cls(encoder, merges, eot_token=eot_token)

    @classmethod
    def from_tokenizer_json(cls, tok_json_path: str) -> GPT2BPETokenizer:
        with open(tok_json_path, "r", encoding="utf-8") as fp:
            data = json.load(fp)

        model = data["model"]
        encoder = dict(model["vocab"])
        for added in data.get("added_tokens", []):
            encoder[added["content"]] = int(added["id"])

        merges: list[tuple[str, str]] = []
        for entry in model.get("merges", []):
            parts = entry.split() if isinstance(entry, str) else entry
            if isinstance(parts, list) and len(parts) == 2:
                merges.append((parts[0], parts[1]))

        eot_token = encoder.get(GPT2_EOT_TOKEN_STR, len(encoder) - 1)
        return cls(encoder, merges, eot_token=eot_token)

    def _find_best_pair(self, word: tuple[str, ...]) -> tuple[str, str] | None:
        best_rank: int | None = None
        best_pair: tuple[str, str] | None = None
        for i in range(len(word) - 1):
            pair = (word[i], word[i + 1])
            rank = self.bpe_ranks.get(pair)
            if rank is not None and (best_rank is None or rank < best_rank):
                best_rank = rank
                best_pair = pair
        return best_pair

    def _bpe(self, token: str) -> tuple[str, ...]:
        if token in self._cache:
            return self._cache[token]

        word = tuple(token)
        while len(word) > 1:
            best_pair = self._find_best_pair(word)
            if best_pair is None:
                break

            first, second = best_pair
            merged: list[str] = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and word[i] == first and word[i + 1] == second:
                    merged.append(first + second)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = tuple(merged)

        self._cache[token] = word
        return word

    def encode(self, text: str) -> list[int]:
        tokens: list[int] = []
        for chunk in _GPT2_SPLIT_RE.findall(text):
            unicode_chunk = "".join(self.byte_encoder[b] for b in chunk.encode("utf-8"))
            for piece in self._bpe(unicode_chunk):
                token_id = self.encoder.get(piece)
                if token_id is not None:
                    tokens.append(token_id)
        return tokens

    def token_id_to_bytes(self, token_id: int) -> bytes:
        piece = self.decoder.get(token_id, "")
        if piece != GPT2_EOT_TOKEN_STR and all(ch in self.byte_decoder for ch in piece):
            return bytes(self.byte_decoder[ch] for ch in piece)
        return piece.encode("utf-8")

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.token_id_to_bytes(i) for i in ids)
        return raw.decode("utf-8", errors="replace")

    def export_llmc(self, output_path: str) -> None:
        if not self.decoder:
            raise ValueError("Cannot export empty tokenizer vocabulary.")
        max_id = max(self.decoder)
        token_table = [self.token_id_to_bytes(i) for i in range(max_id + 1)]
        write_llmc_tokenizer(output_path, token_table, self.eot_token)


def export_tokenizer_if_present(source_dir: str, out_path: str) -> bool:
    """Export HuggingFace tokenizer files in source_dir to llm.c tokenizer.bin if found."""
    try:
        tok = GPT2BPETokenizer.from_dir(source_dir)
    except FileNotFoundError:
        print("[INFO]  No HuggingFace tokenizer files found; skipped tokenizer.bin.")
        return False

    tok.export_llmc(out_path)
    print(f"[OK]    Wrote {out_path} (vocab={tok.vocab_size}, eot={tok.eot_token})")
    return True
