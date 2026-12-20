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


def _f32(vals) -> bytes:
    return f32_array_to_le_bytes(array.array("f", vals))


def _write_st(path: str, tensors: dict) -> None:
    hdr, body = {}, bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(body)
        body.extend(raw)
        hdr[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [start, len(body)]}
    hb = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as fp:
        fp.write(struct.pack("<Q", len(hb)) + hb + body)


def _ln(v, w, b, eps=1e-5):
    m = sum(v) / len(v)
    s = 1.0 / math.sqrt(sum((x - m) ** 2 for x in v) / len(v) + eps)
    return [((x - m) * s) * wi + bi for x, wi, bi in zip(v, w, b)]


def _conv1d(vec, w_io, bias, in_d, out_d):
    return [bias[j] + sum(vec[i] * w_io[i * out_d + j] for i in range(in_d)) for j in range(out_d)]


def _gelu(x):
    return 0.5 * x * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))


def _ref_gpt2_forward(tokens, targets, p, V, L, NH, C):
    T, hs, scale = len(tokens), C // NH, 1.0 / math.sqrt(C // NH)
    x = [[p["wte"][tokens[t] * C + c] + p["wpe"][t * C + c] for c in range(C)] for t in range(T)]
    for l in range(L):
        qkv = [_conv1d(_ln(x[t], p[f"h.{l}.ln1w"], p[f"h.{l}.ln1b"]), p[f"h.{l}.qkvw"], p[f"h.{l}.qkvb"], C, 3 * C)
               for t in range(T)]
        att = [[0.0] * C for _ in range(T)]
        for t in range(T):
            for h in range(NH):
                qh = qkv[t][h * hs : (h + 1) * hs]
                sc = [sum(a * b for a, b in zip(qh, qkv[t2][C + h * hs : C + (h + 1) * hs])) * scale for t2 in range(t + 1)]
                mx = max(sc)
                ex = [math.exp(s - mx) for s in sc]
                sm = sum(ex)
                for i in range(hs):
                    att[t][h * hs + i] = sum((ex[t2] / sm) * qkv[t2][2 * C + h * hs + i] for t2 in range(t + 1))
        for t in range(T):
            proj = _conv1d(att[t], p[f"h.{l}.attprojw"], p[f"h.{l}.attprojb"], C, C)
            x[t] = [x[t][c] + proj[c] for c in range(C)]
            fch = _conv1d(_ln(x[t], p[f"h.{l}.ln2w"], p[f"h.{l}.ln2b"]), p[f"h.{l}.fcw"], p[f"h.{l}.fcb"], C, 4 * C)
            fcp = _conv1d([_gelu(v) for v in fch], p[f"h.{l}.fcprojw"], p[f"h.{l}.fcprojb"], 4 * C, C)
            x[t] = [x[t][c] + fcp[c] for c in range(C)]

    logits, losses = [], []
    for t in range(T):
        lnf = _ln(x[t], p["lnfw"], p["lnfb"])
        row = [sum(lnf[c] * p["wte"][v * C + c] for c in range(C)) for v in range(V)]
        logits.append(row)
        mx = max(row)
        ex = [math.exp(v - mx) for v in row]
        losses.append(-math.log(ex[targets[t]] / sum(ex)))
    return logits, sum(losses) / T


def main() -> int:
    print("=== test_gpt2_parity: Independent FP64 OpenAI/HF GPT-2 Cross-Check ===")
    rng = random.Random(2026)
    rv = lambda n, s=0.1: [rng.gauss(0.0, s) for _ in range(n)]
    V, L, NH, C, maxT = 261, 2, 2, 16, 16

    p = {"wte": rv(V * C, 0.15), "wpe": rv(maxT * C, 0.08),
         "lnfw": [1.0 + rng.gauss(0.0, 0.05) for _ in range(C)], "lnfb": rv(C, 0.05)}
    st = {
        "transformer.wte.weight": ("F32", (V, C), _f32(p["wte"])),
        "transformer.wpe.weight": ("F32", (maxT, C), _f32(p["wpe"])),
        "transformer.ln_f.weight": ("F32", (C,), _f32(p["lnfw"])),
        "transformer.ln_f.bias": ("F32", (C,), _f32(p["lnfb"])),
    }
    specs = (
        ("ln1w", "ln_1.weight", (C,), True), ("ln1b", "ln_1.bias", (C,), False),
        ("qkvw", "attn.c_attn.weight", (C, 3 * C), False), ("qkvb", "attn.c_attn.bias", (3 * C,), False),
        ("attprojw", "attn.c_proj.weight", (C, C), False), ("attprojb", "attn.c_proj.bias", (C,), False),
        ("ln2w", "ln_2.weight", (C,), True), ("ln2b", "ln_2.bias", (C,), False),
        ("fcw", "mlp.c_fc.weight", (C, 4 * C), False), ("fcb", "mlp.c_fc.bias", (4 * C,), False),
        ("fcprojw", "mlp.c_proj.weight", (4 * C, C), False), ("fcprojb", "mlp.c_proj.bias", (C,), False),
    )
    for i in range(L):
        for k, hf_k, sh, is_lnw in specs:
            n = math.prod(sh)
            p[f"h.{i}.{k}"] = [1.0 + rng.gauss(0.0, 0.05) for _ in range(n)] if is_lnw else rv(n, 0.1 if len(sh) == 2 else 0.05)
            st[f"transformer.h.{i}.{hf_k}"] = ("F32", sh, _f32(p[f"h.{i}.{k}"]))

    seq = [10, 258, 111, 259, 33, 65, 72]
    ref_logits, ref_loss = _ref_gpt2_forward(seq[:-1], seq[1:], p, V, L, NH, C)

    with tempfile.TemporaryDirectory() as tmp:
        hf, out = os.path.join(tmp, "hf"), os.path.join(tmp, "llmc")
        os.makedirs(hf)
        with open(os.path.join(hf, "config.json"), "w", encoding="utf-8") as fp:
            json.dump({"model_type": "gpt2", "vocab_size": V, "n_positions": maxT, "n_layer": L, "n_head": NH, "n_embd": C}, fp)
        b2u = _bytes_to_unicode()
        sp = b2u[ord(" ")]
        vocab = {**{b2u[b]: b for b in range(256)}, "he": 256, "ll": 257, "hell": 258, f"{sp}world": 259, "<|endoftext|>": 260}
        with open(os.path.join(hf, "vocab.json"), "w", encoding="utf-8") as fp:
            json.dump(vocab, fp)
        merges_path = os.path.join(hf, "merges.txt")
        with open(merges_path, "w", encoding="utf-8") as fp:
            fp.write(f"#version: 0.2\nh e\nl l\nhe ll\n{sp} w\n{sp}w o\n{sp}wo r\n{sp}wor l\n{sp}worl d\n")
        _write_st(os.path.join(hf, "model.safetensors"), st)
        import_local_model(hf, out)

        prompt = "hello world! it's 42"
        py_ids = GPT2BPETokenizer.from_dir(hf).encode(prompt)
        logits_bin = os.path.join(tmp, "c_logits.bin")
        res = subprocess.run([PARITY_BIN, os.path.join(out, "model.bin"), os.path.join(out, "tokenizer.bin"),
                              merges_path, prompt, logits_bin] + [str(t) for t in seq],
                             capture_output=True, text=True, check=True)
        c_ids = c_loss = None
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
        T = len(seq) - 1
        full_c, kv_c = floats[: T * V], floats[T * V :]
        max_full = max(abs(full_c[t * V + v] - ref_logits[t][v]) for t in range(T) for v in range(V))
        max_kv = max(abs(kv_c[t * V + v] - ref_logits[t][v]) for t in range(T) for v in range(V))
        assert max_full < 1e-5 and max_kv < 1e-5, f"Logit parity failed: full={max_full}, kv={max_kv}"
        print(f"  [PASS] BPE exact ({len(c_ids)} tok), loss_err={abs(c_loss - ref_loss):.2e}, "
              f"full_err={max_full:.2e}, kv_err={max_kv:.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
