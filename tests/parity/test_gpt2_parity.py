#!/usr/bin/env python3
"""Independent FP64 OpenAI/HF GPT-2 numerical parity check (full forward, KV cache, pure-C BPE)."""

from __future__ import annotations

import array
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOLS_DIR = os.path.join(ROOT_DIR, "tools")
PARITY_BIN = os.path.join(ROOT_DIR, "build", "tests", "gpt2_parity_runner")
sys.path.insert(0, TOOLS_DIR)

from bpe_tokenizer import GPT2BPETokenizer, _bytes_to_unicode
from import_local_model import import_local_model
from llmc_format import f32_array_to_le_bytes


def _f32_bytes(values) -> bytes:
    return f32_array_to_le_bytes(array.array("f", values))


def _write_safetensors(path: str, tensors: dict) -> None:
    header = {}
    body = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(body)
        body.extend(raw)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [start, len(body)],
        }
    header_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as fp:
        fp.write(struct.pack("<Q", len(header_bytes)))
        fp.write(header_bytes)
        fp.write(body)


def _layernorm(vec: list[float], weight: list[float], bias: list[float], eps: float = 1e-5) -> list[float]:
    mean = sum(vec) / len(vec)
    var = sum((x - mean) ** 2 for x in vec) / len(vec)
    inv_std = 1.0 / math.sqrt(var + eps)
    return [((x - mean) * inv_std) * w + b for x, w, b in zip(vec, weight, bias)]


def _conv1d(vec: list[float], w_io: list[float], bias: list[float], in_dim: int, out_dim: int) -> list[float]:
    return [
        bias[j] + sum(vec[i] * w_io[i * out_dim + j] for i in range(in_dim))
        for j in range(out_dim)
    ]


def _gelu(x: float) -> float:
    cubic = x + 0.044715 * (x ** 3)
    return 0.5 * x * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * cubic))


def _ref_gpt2_forward(
    tokens: list[int],
    targets: list[int],
    params: dict[str, list[float]],
    vocab_size: int,
    num_layers: int,
    num_heads: int,
    channels: int,
) -> tuple[list[list[float]], float]:
    seq_len = len(tokens)
    head_dim = channels // num_heads
    scale = 1.0 / math.sqrt(head_dim)

    hidden = [
        [params["wte"][tokens[t] * channels + c] + params["wpe"][t * channels + c] for c in range(channels)]
        for t in range(seq_len)
    ]

    for layer in range(num_layers):
        qkv = [
            _conv1d(
                _layernorm(hidden[t], params[f"h.{layer}.ln1w"], params[f"h.{layer}.ln1b"]),
                params[f"h.{layer}.qkvw"],
                params[f"h.{layer}.qkvb"],
                channels,
                3 * channels,
            )
            for t in range(seq_len)
        ]

        att_out = [[0.0] * channels for _ in range(seq_len)]
        for t in range(seq_len):
            for h in range(num_heads):
                h_start = h * head_dim
                h_end = h_start + head_dim
                query = qkv[t][h_start:h_end]

                scores = [
                    sum(q * k for q, k in zip(query, qkv[t2][channels + h_start : channels + h_end])) * scale
                    for t2 in range(t + 1)
                ]
                max_score = max(scores)
                weights = [math.exp(s - max_score) for s in scores]
                weight_sum = sum(weights)

                for i in range(head_dim):
                    att_out[t][h_start + i] = sum(
                        (weights[t2] / weight_sum) * qkv[t2][2 * channels + h_start + i]
                        for t2 in range(t + 1)
                    )

        for t in range(seq_len):
            proj = _conv1d(
                att_out[t], params[f"h.{layer}.attprojw"], params[f"h.{layer}.attprojb"], channels, channels
            )
            hidden[t] = [hidden[t][c] + proj[c] for c in range(channels)]

            ln2 = _layernorm(hidden[t], params[f"h.{layer}.ln2w"], params[f"h.{layer}.ln2b"])
            fc_hidden = _conv1d(ln2, params[f"h.{layer}.fcw"], params[f"h.{layer}.fcb"], channels, 4 * channels)
            fc_gelu = [_gelu(v) for v in fc_hidden]
            fc_proj = _conv1d(
                fc_gelu, params[f"h.{layer}.fcprojw"], params[f"h.{layer}.fcprojb"], 4 * channels, channels
            )
            hidden[t] = [hidden[t][c] + fc_proj[c] for c in range(channels)]

    logits: list[list[float]] = []
    losses: list[float] = []
    for t in range(seq_len):
        lnf = _layernorm(hidden[t], params["lnfw"], params["lnfb"])
        row = [
            sum(lnf[c] * params["wte"][v * channels + c] for c in range(channels))
            for v in range(vocab_size)
        ]
        logits.append(row)

        max_logit = max(row)
        exps = [math.exp(v - max_logit) for v in row]
        losses.append(-math.log(exps[targets[t]] / sum(exps)))

    return logits, sum(losses) / seq_len


def main() -> int:
    print("=== test_gpt2_parity: Independent FP64 OpenAI/HF GPT-2 Cross-Check ===")
    rng = random.Random(2026)

    def rand_vec(count: int, std: float = 0.1) -> list[float]:
        return [rng.gauss(0.0, std) for _ in range(count)]

    vocab_size = 261
    num_layers = 2
    num_heads = 2
    channels = 16
    max_seq_len = 16

    params = {
        "wte": rand_vec(vocab_size * channels, 0.15),
        "wpe": rand_vec(max_seq_len * channels, 0.08),
        "lnfw": [1.0 + rng.gauss(0.0, 0.05) for _ in range(channels)],
        "lnfb": rand_vec(channels, 0.05),
    }
    st_tensors = {
        "transformer.wte.weight": ("F32", (vocab_size, channels), _f32_bytes(params["wte"])),
        "transformer.wpe.weight": ("F32", (max_seq_len, channels), _f32_bytes(params["wpe"])),
        "transformer.ln_f.weight": ("F32", (channels,), _f32_bytes(params["lnfw"])),
        "transformer.ln_f.bias": ("F32", (channels,), _f32_bytes(params["lnfb"])),
    }

    layer_specs = (
        ("ln1w", "ln_1.weight", (channels,), True),
        ("ln1b", "ln_1.bias", (channels,), False),
        ("qkvw", "attn.c_attn.weight", (channels, 3 * channels), False),
        ("qkvb", "attn.c_attn.bias", (3 * channels,), False),
        ("attprojw", "attn.c_proj.weight", (channels, channels), False),
        ("attprojb", "attn.c_proj.bias", (channels,), False),
        ("ln2w", "ln_2.weight", (channels,), True),
        ("ln2b", "ln_2.bias", (channels,), False),
        ("fcw", "mlp.c_fc.weight", (channels, 4 * channels), False),
        ("fcb", "mlp.c_fc.bias", (4 * channels,), False),
        ("fcprojw", "mlp.c_proj.weight", (4 * channels, channels), False),
        ("fcprojb", "mlp.c_proj.bias", (channels,), False),
    )
    for layer in range(num_layers):
        for short_name, hf_name, shape, is_ln_weight in layer_specs:
            count = math.prod(shape)
            if is_ln_weight:
                values = [1.0 + rng.gauss(0.0, 0.05) for _ in range(count)]
            else:
                std = 0.1 if len(shape) == 2 else 0.05
                values = rand_vec(count, std)
            params[f"h.{layer}.{short_name}"] = values
            st_tensors[f"transformer.h.{layer}.{hf_name}"] = ("F32", shape, _f32_bytes(values))

    seq = [10, 258, 111, 259, 33, 65, 72]
    ref_logits, ref_loss = _ref_gpt2_forward(
        seq[:-1], seq[1:], params, vocab_size, num_layers, num_heads, channels
    )

    with tempfile.TemporaryDirectory() as tmp:
        hf_dir = os.path.join(tmp, "hf")
        out_dir = os.path.join(tmp, "llmc")
        os.makedirs(hf_dir)

        cfg_json = {
            "model_type": "gpt2",
            "vocab_size": vocab_size,
            "n_positions": max_seq_len,
            "n_layer": num_layers,
            "n_head": num_heads,
            "n_embd": channels,
        }
        with open(os.path.join(hf_dir, "config.json"), "w", encoding="utf-8") as fp:
            json.dump(cfg_json, fp)

        b2u = _bytes_to_unicode()
        sp = b2u[ord(" ")]
        vocab = {b2u[b]: b for b in range(256)}
        vocab.update(
            {
                "he": 256,
                "ll": 257,
                "hell": 258,
                f"{sp}world": 259,
                "<|endoftext|>": 260,
            }
        )
        with open(os.path.join(hf_dir, "vocab.json"), "w", encoding="utf-8") as fp:
            json.dump(vocab, fp)

        merges_path = os.path.join(hf_dir, "merges.txt")
        with open(merges_path, "w", encoding="utf-8") as fp:
            fp.write(
                f"#version: 0.2\n"
                f"h e\nl l\nhe ll\n"
                f"{sp} w\n{sp}w o\n{sp}wo r\n{sp}wor l\n{sp}worl d\n"
            )

        _write_safetensors(os.path.join(hf_dir, "model.safetensors"), st_tensors)
        import_local_model(hf_dir, out_dir)

        prompt = "hello world! it's 42"
        py_ids = GPT2BPETokenizer.from_dir(hf_dir).encode(prompt)

        logits_bin = os.path.join(tmp, "c_logits.bin")
        cmd = [
            PARITY_BIN,
            os.path.join(out_dir, "model.bin"),
            os.path.join(out_dir, "tokenizer.bin"),
            merges_path,
            prompt,
            logits_bin,
        ] + [str(t) for t in seq]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)

        c_ids = None
        c_loss = None
        for line in res.stdout.splitlines():
            if line.startswith("BPE_TOKENS"):
                c_ids = [int(x) for x in line.split()[1:]]
            elif line.startswith("LOSS"):
                c_loss = float(line.split()[1])

        assert c_ids == py_ids, f"BPE mismatch: C={c_ids} vs Py={py_ids}"
        assert c_loss is not None and abs(c_loss - ref_loss) < 1e-5

        floats = array.array("f")
        with open(logits_bin, "rb") as fp:
            floats.frombytes(fp.read())
        if sys.byteorder != "little":
            floats.byteswap()

        seq_len = len(seq) - 1
        full_c = floats[: seq_len * vocab_size]
        kv_c = floats[seq_len * vocab_size :]

        max_full = max(
            abs(full_c[t * vocab_size + v] - ref_logits[t][v])
            for t in range(seq_len)
            for v in range(vocab_size)
        )
        max_kv = max(
            abs(kv_c[t * vocab_size + v] - ref_logits[t][v])
            for t in range(seq_len)
            for v in range(vocab_size)
        )
        assert max_full < 1e-5 and max_kv < 1e-5, f"Logit parity failed: full={max_full}, kv={max_kv}"

        print(
            f"  [PASS] BPE exact ({len(c_ids)} tok), loss_err={abs(c_loss - ref_loss):.2e}, "
            f"full_err={max_full:.2e}, kv_err={max_kv:.2e}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
