"""Zero-dependency pure-Python GPT-2 Byte-Level BPE and Byte tokenizers."""

from __future__ import annotations

import json
import os
import re
from typing import Optional, Sequence

from constants import (
    BPE_MERGE_PAIR_LEN,
    BYTE_EOT_TOKEN,
    BYTE_VOCAB_SIZE,
    GPT2_DEFAULT_EOT_ID,
    GPT2_EOT_TOKEN_STR,
    MERGES_TXT_FILENAME,
    PRINTABLE_ASCII_END,
    PRINTABLE_ASCII_START,
    PRINTABLE_LATIN1_BLOCK1_END,
    PRINTABLE_LATIN1_BLOCK1_START,
    PRINTABLE_LATIN1_BLOCK2_END,
    PRINTABLE_LATIN1_BLOCK2_START,
    TOKENIZER_JSON_FILENAME,
    VOCAB_JSON_FILENAME,
)
from llmc_format import write_llmc_tokenizer

# Standard GPT-2 pre-tokenization pattern (matches OpenAI / HuggingFace GPT-2).
_GPT2_SPLIT_RE = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


def bytes_to_unicode() -> dict[int, str]:
    """Build OpenAI's reversible 256-byte -> printable Unicode codepoint table."""
    byte_values = (
        list(range(PRINTABLE_ASCII_START, PRINTABLE_ASCII_END + 1))
        + list(range(PRINTABLE_LATIN1_BLOCK1_START, PRINTABLE_LATIN1_BLOCK1_END + 1))
        + list(range(PRINTABLE_LATIN1_BLOCK2_START, PRINTABLE_LATIN1_BLOCK2_END + 1))
    )
    codepoints = list(byte_values)
    next_extra_codepoint = BYTE_VOCAB_SIZE
    for byte_val in range(BYTE_VOCAB_SIZE):
        if byte_val not in byte_values:
            byte_values.append(byte_val)
            codepoints.append(next_extra_codepoint)
            next_extra_codepoint += 1
    return {byte_val: chr(codepoint) for byte_val, codepoint in zip(byte_values, codepoints)}


def _parse_merge_pair(entry: str | Sequence[str]) -> Optional[tuple[str, str]]:
    """Parse a 2-symbol BPE merge rule from either a whitespace string or a 2-element sequence."""
    parts = entry.split() if isinstance(entry, str) else list(entry)
    if len(parts) == BPE_MERGE_PAIR_LEN:
        return (parts[0], parts[1])
    return None


def _resolve_eot_token_id(encoder: dict[str, int]) -> int:
    if not encoder:
        return GPT2_DEFAULT_EOT_ID
    return encoder.get(GPT2_EOT_TOKEN_STR, len(encoder) - 1)


def _merge_symbol_pair(word: tuple[str, ...], pair: tuple[str, str]) -> tuple[str, ...]:
    """Merge every non-overlapping adjacent occurrence of (first, second) in word."""
    first, second = pair
    merged_symbols: list[str] = []
    index = 0
    while index < len(word):
        if index + 1 < len(word) and word[index] == first and word[index + 1] == second:
            merged_symbols.append(first + second)
            index += BPE_MERGE_PAIR_LEN
        else:
            merged_symbols.append(word[index])
            index += 1
    return tuple(merged_symbols)


class ByteTokenizer:
    """256-token UTF-8 byte tokenizer for instant offline scratch training."""

    def __init__(self) -> None:
        self.vocab_size = BYTE_VOCAB_SIZE
        self.eot_token = BYTE_EOT_TOKEN

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids: Sequence[int]) -> str:
        valid_bytes = bytes(
            token_id for token_id in token_ids if 0 <= token_id < BYTE_VOCAB_SIZE
        )
        return valid_bytes.decode("utf-8", errors="replace")

    def export_llmc(self, output_path: str) -> None:
        token_table = [bytes([byte_val]) for byte_val in range(BYTE_VOCAB_SIZE)]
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
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {
            unicode_char: byte_val for byte_val, unicode_char in self.byte_encoder.items()
        }
        self.bpe_ranks = {pair: rank for rank, pair in enumerate(bpe_merges)}
        self._cache: dict[str, tuple[str, ...]] = {}

    @classmethod
    def from_dir(cls, directory: str) -> GPT2BPETokenizer:
        vocab_path = os.path.join(directory, VOCAB_JSON_FILENAME)
        merges_path = os.path.join(directory, MERGES_TXT_FILENAME)
        tokenizer_json_path = os.path.join(directory, TOKENIZER_JSON_FILENAME)
        if os.path.isfile(vocab_path) and os.path.isfile(merges_path):
            return cls.from_vocab_merges(vocab_path, merges_path)
        if os.path.isfile(tokenizer_json_path):
            return cls.from_tokenizer_json(tokenizer_json_path)
        raise FileNotFoundError(f"No GPT-2 tokenizer files found in '{directory}'")

    @classmethod
    def from_vocab_merges(cls, vocab_path: str, merges_path: str) -> GPT2BPETokenizer:
        with open(vocab_path, "r", encoding="utf-8") as file_handle:
            encoder = json.load(file_handle)

        merges: list[tuple[str, str]] = []
        with open(merges_path, "r", encoding="utf-8") as file_handle:
            for line in file_handle:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                pair = _parse_merge_pair(stripped)
                if pair is not None:
                    merges.append(pair)

        return cls(encoder, merges, eot_token=_resolve_eot_token_id(encoder))

    @classmethod
    def from_tokenizer_json(cls, tokenizer_json_path: str) -> GPT2BPETokenizer:
        with open(tokenizer_json_path, "r", encoding="utf-8") as file_handle:
            raw_tokenizer = json.load(file_handle)

        model_section = raw_tokenizer["model"]
        encoder = dict(model_section["vocab"])
        for added_token in raw_tokenizer.get("added_tokens", []):
            encoder[added_token["content"]] = int(added_token["id"])

        merges: list[tuple[str, str]] = []
        for entry in model_section.get("merges", []):
            if isinstance(entry, (str, list, tuple)):
                pair = _parse_merge_pair(entry)
                if pair is not None:
                    merges.append(pair)

        return cls(encoder, merges, eot_token=_resolve_eot_token_id(encoder))

    def _find_best_pair(self, word: tuple[str, ...]) -> Optional[tuple[str, str]]:
        best_rank: Optional[int] = None
        best_pair: Optional[tuple[str, str]] = None
        for index in range(len(word) - 1):
            pair = (word[index], word[index + 1])
            rank = self.bpe_ranks.get(pair)
            if rank is not None and (best_rank is None or rank < best_rank):
                best_rank = rank
                best_pair = pair
        return best_pair

    def _apply_bpe_merges(self, token: str) -> tuple[str, ...]:
        if token in self._cache:
            return self._cache[token]

        word = tuple(token)
        while len(word) > 1:
            best_pair = self._find_best_pair(word)
            if best_pair is None:
                break
            word = _merge_symbol_pair(word, best_pair)

        self._cache[token] = word
        return word

    def encode(self, text: str) -> list[int]:
        token_ids: list[int] = []
        for chunk in _GPT2_SPLIT_RE.findall(text):
            unicode_chunk = "".join(
                self.byte_encoder[byte_val] for byte_val in chunk.encode("utf-8")
            )
            for piece in self._apply_bpe_merges(unicode_chunk):
                token_id = self.encoder.get(piece)
                if token_id is not None:
                    token_ids.append(token_id)
        return token_ids

    def token_id_to_bytes(self, token_id: int) -> bytes:
        piece = self.decoder.get(token_id, "")
        is_byte_encoded = piece != GPT2_EOT_TOKEN_STR and all(
            unicode_char in self.byte_decoder for unicode_char in piece
        )
        if is_byte_encoded:
            return bytes(self.byte_decoder[unicode_char] for unicode_char in piece)
        return piece.encode("utf-8")

    def decode(self, token_ids: Sequence[int]) -> str:
        raw_bytes = b"".join(self.token_id_to_bytes(token_id) for token_id in token_ids)
        return raw_bytes.decode("utf-8", errors="replace")

    def export_llmc(self, output_path: str) -> None:
        if not self.decoder:
            raise ValueError("Cannot export empty tokenizer vocabulary.")
        max_token_id = max(self.decoder)
        token_table = [
            self.token_id_to_bytes(token_id) for token_id in range(max_token_id + 1)
        ]
        write_llmc_tokenizer(output_path, token_table, self.eot_token)


def export_tokenizer_if_present(source_dir: str, output_path: str) -> bool:
    """Export HuggingFace tokenizer files in source_dir to llm.c tokenizer.bin if found."""
    try:
        tokenizer = GPT2BPETokenizer.from_dir(source_dir)
    except FileNotFoundError:
        print("[INFO]  No HuggingFace tokenizer files found; skipped tokenizer.bin.")
        return False

    tokenizer.export_llmc(output_path)
    print(
        f"[OK]    Wrote {output_path} "
        f"(vocab={tokenizer.vocab_size}, eot={tokenizer.eot_token})"
    )
    return True
