"""Zero-dependency pure-Python GPT-2 Byte-Level BPE and Byte tokenizers."""

from __future__ import annotations

import json
import os
import re

from constants import BYTE_EOT_TOKEN, BYTE_VOCAB_SIZE, GPT2_DEFAULT_EOT_ID, GPT2_EOT_TOKEN_STR
from llmc_format import write_llmc_tokenizer

_GPT2_SPLIT_RE = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


def _bytes_to_unicode() -> dict[int, str]:
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    extra = [b for b in range(BYTE_VOCAB_SIZE) if b not in bs]
    bs.extend(extra)
    cs.extend(BYTE_VOCAB_SIZE + i for i in range(len(extra)))
    return dict(zip(bs, (chr(c) for c in cs)))


class ByteTokenizer:
    """256-token UTF-8 byte tokenizer for instant offline scratch training."""

    def __init__(self) -> None:
        self.vocab_size = BYTE_VOCAB_SIZE
        self.eot_token = BYTE_EOT_TOKEN

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(i for i in ids if 0 <= i < BYTE_VOCAB_SIZE).decode("utf-8", errors="replace")

    def export_llmc(self, output_path: str) -> None:
        write_llmc_tokenizer(output_path, [bytes([i]) for i in range(BYTE_VOCAB_SIZE)], self.eot_token)


class GPT2BPETokenizer:
    """Pure-Python GPT-2 Byte-Level BPE tokenizer compatible with HuggingFace repos."""

    def __init__(
        self,
        encoder: dict[str, int],
        bpe_merges: list[tuple[str, str]],
        eot_token: int = GPT2_DEFAULT_EOT_ID,
    ) -> None:
        self.encoder = encoder
        self.decoder = {v: k for k, v in encoder.items()}
        self.vocab_size = len(encoder)
        self.eot_token = eot_token
        self.byte_encoder = _bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.bpe_ranks = {pair: rank for rank, pair in enumerate(bpe_merges)}
        self._cache: dict[str, tuple[str, ...]] = {}

    @classmethod
    def from_dir(cls, directory: str) -> GPT2BPETokenizer:
        vp, mp = os.path.join(directory, "vocab.json"), os.path.join(directory, "merges.txt")
        tj = os.path.join(directory, "tokenizer.json")
        if os.path.isfile(vp) and os.path.isfile(mp):
            return cls.from_vocab_merges(vp, mp)
        if os.path.isfile(tj):
            return cls.from_tokenizer_json(tj)
        raise FileNotFoundError(f"No GPT-2 tokenizer files found in '{directory}'")

    @classmethod
    def from_vocab_merges(cls, vocab_path: str, merges_path: str) -> GPT2BPETokenizer:
        with open(vocab_path, "r", encoding="utf-8") as fp:
            encoder = json.load(fp)
        with open(merges_path, "r", encoding="utf-8") as fp:
            merges = [
                (parts[0], parts[1])
                for line in fp if line.strip() and not line.startswith("#")
                if len(parts := line.split()) == 2
            ]
        return cls(encoder, merges, eot_token=encoder.get(GPT2_EOT_TOKEN_STR, len(encoder) - 1))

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
        return cls(encoder, merges, eot_token=encoder.get(GPT2_EOT_TOKEN_STR, len(encoder) - 1))

    def _bpe(self, token: str) -> tuple[str, ...]:
        if token in self._cache:
            return self._cache[token]
        word = tuple(token)
        while len(word) > 1:
            pairs = ((self.bpe_ranks.get((word[i], word[i + 1])), (word[i], word[i + 1]))
                     for i in range(len(word) - 1))
            ranked = [(r, p) for r, p in pairs if r is not None]
            if not ranked:
                break
            first, second = min(ranked, key=lambda x: x[0])[1]
            new_word: list[str] = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
        self._cache[token] = word
        return word

    def encode(self, text: str) -> list[int]:
        tokens: list[int] = []
        for match in _GPT2_SPLIT_RE.findall(text):
            encoded = "".join(self.byte_encoder[b] for b in match.encode("utf-8"))
            for piece in self._bpe(encoded):
                if (tid := self.encoder.get(piece)) is not None:
                    tokens.append(tid)
        return tokens

    def token_id_to_bytes(self, token_id: int) -> bytes:
        piece = self.decoder.get(token_id, "")
        if piece != GPT2_EOT_TOKEN_STR and all(ch in self.byte_decoder for ch in piece):
            return bytes(self.byte_decoder[ch] for ch in piece)
        return piece.encode("utf-8")

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.token_id_to_bytes(i) for i in ids).decode("utf-8", errors="replace")

    def export_llmc(self, output_path: str) -> None:
        if not self.decoder:
            raise ValueError("Cannot export empty tokenizer vocabulary.")
        max_id = max(self.decoder)
        write_llmc_tokenizer(output_path, [self.token_id_to_bytes(i) for i in range(max_id + 1)], self.eot_token)


def export_tokenizer_if_present(source_dir: str, out_path: str) -> bool:
    try:
        tok = GPT2BPETokenizer.from_dir(source_dir)
    except FileNotFoundError:
        print("[INFO]  No HuggingFace tokenizer files found; skipped tokenizer.bin.")
        return False
    tok.export_llmc(out_path)
    print(f"[OK]    Wrote {out_path} (vocab={tok.vocab_size}, eot={tok.eot_token})")
    return True
