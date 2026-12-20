#!/usr/bin/env python3
"""
Independent FP64 OpenAI/HuggingFace GPT-2 Numerical Parity Test.

Implements exact OpenAI/HF GPT-2 math (with Conv1D weight convention) from
scratch in pure Python FP64, exports a real `.safetensors` + `config.json` +
`vocab.json` + `merges.txt`, imports via `tools/import_local_model.py`, runs
the C engine (full forward + KV-cache incremental forward + pure-C BPE), and
verifies exact numerical parity (< 1e-5 logit error & 100% identical BPE tokens).
"""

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


def _f32_bytes(vals) -> bytes:
    a = array.array("f", vals)
    if sys.byteorder != "little":
        a.byteswap()
    return a.tobytes()


def _write_safetensors(path: str, tensors: dict) -> None:
    header = {}
    body = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(body)
        body.extend(raw)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [start, len(body)]}
    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as fp:
        fp.write(struct.pack("<Q", len(hdr_bytes)))
        fp.write(hdr_bytes)
        fp.write(body)


def _layernorm(vec, w, b, eps=1e-5):
    m = sum(vec) / len(vec)
    v = sum((x - m) ** 2 for x in vec) / len(vec)
    s = 1.0 / math.sqrt(v + eps)
    return [((x - m) * s) * wi + bi for x, wi, bi in zip(vec, w, b)]


def _conv1d(vec, weight_io, bias, in_d, out_d):
    """Exact OpenAI/HuggingFace Conv1D: weight shape is (in_d, out_d)."""
    out = list(bias)
    for j in range(out_d):
        acc = out[j]
        for i in range(in_d):
            acc += vec[i] * weight_io[i * out_d + j]
        out[j] = acc
    return out


def _gelu(x):
    return 0.5 * x * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))


def _ref_gpt2_forward(tokens, targets, params, V, L, NH, C):
    """Independent FP64 reference GPT-2 forward matching OpenAI / HuggingFace."""
    T = len(tokens)
    hs = C // NH
    scale = 1.0 / math.sqrt(hs)

    # 1. Embeddings
    x = [
        [params["wte"][tokens[t] * C + c] + params["wpe"][t * C + c] for c in range(C)]
        for t in range(T)
    ]

    # 2. Transformer blocks
    for l in range(L):
        # Pre-attention LN + QKV Conv1D
        qkv = [
            _conv1d(
                _layernorm(x[t], params[f"h.{l}.ln1w"], params[f"h.{l}.ln1b"]),
                params[f"h.{l}.qkvw"], params[f"h.{l}.qkvb"], C, 3 * C,
            )
            for t in range(T)
        ]

        # Multi-head causal attention
        att_out = [[0.0] * C for _ in range(T)]
        for t in range(T):
            for h in range(NH):
                qh = qkv[t][h * hs : (h + 1) * hs]
                scores = []
                for t2 in range(t + 1):
                    kh = qkv[t2][C + h * hs : C + (h + 1) * hs]
                    scores.append(sum(a * b for a, b in zip(qh, kh)) * scale)
                mx = max(scores)
                exps = [math.exp(s - mx) for s in scores]
                sm = sum(exps)
                probs = [e / sm for e in exps]
                for i in range(hs):
                    att_out[t][h * hs + i] = sum(
                        probs[t2] * qkv[t2][2 * C + h * hs + i] for t2 in range(t + 1)
                    )

        # Attention projection + residual
        x = [
            [x[t][c] + proj[c] for c in range(C)]
            for t, proj in enumerate(
                _conv1d(att_out[t], params[f"h.{l}.attprojw"], params[f"h.{l}.attprojb"], C, C)
                for t in range(T)
            )
        ]

        # Pre-MLP LN + FC + GELU + FC proj + residual
        for t in range(T):
            ln2 = _layernorm(x[t], params[f"h.{l}.ln2w"], params[f"h.{l}.ln2b"])
            fch = _conv1d(ln2, params[f"h.{l}.fcw"], params[f"h.{l}.fcb"], C, 4 * C)
            fch_g = [_gelu(v) for v in fch]
            fcproj = _conv1d(fch_g, params[f"h.{l}.fcprojw"], params[f"h.{l}.fcprojb"], 4 * C, C)
            x[t] = [x[t][c] + fcproj[c] for c in range(C)]

    # 3. Final LN + tied LM head (ln_f @ wte^T)
    logits = []
    losses = []
    for t in range(T):
        lnf = _layernorm(x[t], params["lnfw"], params["lnfb"])
        row = [
            sum(lnf[c] * params["wte"][v * C + c] for c in range(C))
            for v in range(V)
        ]
        logits.append(row)
        mx = max(row)
        exps = [math.exp(val - mx) for val in row]
        sm = sum(exps)
        losses.append(-math.log(exps[targets[t]] / sm))

    return logits, sum(losses) / T


def main() -> int:
    print("=== test_gpt2_parity: Independent FP64 OpenAI/HF GPT-2 Cross-Check ===")
    rng = random.Random(2026)

    def rvec(n, std=0.1):
        return [rng.gauss(0.0, std) for _ in range(n)]

    V, L, NH, C, maxT = 261, 2, 2, 16, 16
    params = {
        "wte":  rvec(V * C, 0.15),
        "wpe":  rvec(maxT * C, 0.08),
        "lnfw": [1.0 + rng.gauss(0.0, 0.05) for _ in range(C)],
        "lnfb": rvec(C, 0.05),
    }
    st_tensors = {
        "transformer.wte.weight":  ("F32", (V, C), _f32_bytes(params["wte"])),
        "transformer.wpe.weight":  ("F32", (maxT, C), _f32_bytes(params["wpe"])),
        "transformer.ln_f.weight": ("F32", (C,), _f32_bytes(params["lnfw"])),
        "transformer.ln_f.bias":   ("F32", (C,), _f32_bytes(params["lnfb"])),
    }
    for i in range(L):
        params[f"h.{i}.ln1w"]     = [1.0 + rng.gauss(0.0, 0.05) for _ in range(C)]
        params[f"h.{i}.ln1b"]     = rvec(C, 0.05)
        params[f"h.{i}.qkvw"]     = rvec(C * 3 * C, 0.1)   # Conv1D (C, 3*C)
        params[f"h.{i}.qkvb"]     = rvec(3 * C, 0.05)
        params[f"h.{i}.attprojw"] = rvec(C * C, 0.1)       # Conv1D (C, C)
        params[f"h.{i}.attprojb"] = rvec(C, 0.05)
        params[f"h.{i}.ln2w"]     = [1.0 + rng.gauss(0.0, 0.05) for _ in range(C)]
        params[f"h.{i}.ln2b"]     = rvec(C, 0.05)
        params[f"h.{i}.fcw"]      = rvec(C * 4 * C, 0.1)   # Conv1D (C, 4*C)
        params[f"h.{i}.fcb"]      = rvec(4 * C, 0.05)
        params[f"h.{i}.fcprojw"]  = rvec(4 * C * C, 0.1)   # Conv1D (4*C, C)
        params[f"h.{i}.fcprojb"]  = rvec(C, 0.05)

        st_tensors[f"transformer.h.{i}.ln_1.weight"]        = ("F32", (C,), _f32_bytes(params[f"h.{i}.ln1w"]))
        st_tensors[f"transformer.h.{i}.ln_1.bias"]          = ("F32", (C,), _f32_bytes(params[f"h.{i}.ln1b"]))
        st_tensors[f"transformer.h.{i}.attn.c_attn.weight"] = ("F32", (C, 3 * C), _f32_bytes(params[f"h.{i}.qkvw"]))
        st_tensors[f"transformer.h.{i}.attn.c_attn.bias"]   = ("F32", (3 * C,), _f32_bytes(params[f"h.{i}.qkvb"]))
        st_tensors[f"transformer.h.{i}.attn.c_proj.weight"] = ("F32", (C, C), _f32_bytes(params[f"h.{i}.attprojw"]))
        st_tensors[f"transformer.h.{i}.attn.c_proj.bias"]   = ("F32", (C,), _f32_bytes(params[f"h.{i}.attprojb"]))
        st_tensors[f"transformer.h.{i}.ln_2.weight"]        = ("F32", (C,), _f32_bytes(params[f"h.{i}.ln2w"]))
        st_tensors[f"transformer.h.{i}.ln_2.bias"]          = ("F32", (C,), _f32_bytes(params[f"h.{i}.ln2b"]))
        st_tensors[f"transformer.h.{i}.mlp.c_fc.weight"]    = ("F32", (C, 4 * C), _f32_bytes(params[f"h.{i}.fcw"]))
        st_tensors[f"transformer.h.{i}.mlp.c_fc.bias"]      = ("F32", (4 * C,), _f32_bytes(params[f"h.{i}.fcb"]))
        st_tensors[f"transformer.h.{i}.mlp.c_proj.weight"]  = ("F32", (4 * C, C), _f32_bytes(params[f"h.{i}.fcprojw"]))
        st_tensors[f"transformer.h.{i}.mlp.c_proj.bias"]    = ("F32", (C,), _f32_bytes(params[f"h.{i}.fcprojb"]))

    seq = [10, 258, 111, 259, 33, 65, 72]
    ref_logits, ref_loss = _ref_gpt2_forward(seq[:-1], seq[1:], params, V, L, NH, C)

    with tempfile.TemporaryDirectory() as tmp:
        hf_dir = os.path.join(tmp, "hf")
        out_dir = os.path.join(tmp, "llmc")
        os.makedirs(hf_dir)
        with open(os.path.join(hf_dir, "config.json"), "w", encoding="utf-8") as fp:
            json.dump(
                {"model_type": "gpt2", "vocab_size": V, "n_positions": maxT,
                 "n_layer": L, "n_head": NH, "n_embd": C},
                fp,
            )

        b2u = _bytes_to_unicode()
        sp = b2u[ord(" ")]
        vocab = {b2u[b]: b for b in range(256)}
        vocab[b2u[ord("h")] + b2u[ord("e")]] = 256
        vocab[b2u[ord("l")] + b2u[ord("l")]] = 257
        vocab["hell"] = 258
        vocab[sp + "world"] = 259
        vocab["<|endoftext|>"] = 260
        with open(os.path.join(hf_dir, "vocab.json"), "w", encoding="utf-8") as fp:
            json.dump(vocab, fp)
        merges_path = os.path.join(hf_dir, "merges.txt")
        with open(merges_path, "w", encoding="utf-8") as fp:
            fp.write("#version: 0.2\n")
            fp.write("h e\nl l\nhe ll\n")
            fp.write(f"{sp} w\n{sp}w o\n{sp}wo r\n{sp}wor l\n{sp}worl d\n")

        _write_safetensors(os.path.join(hf_dir, "model.safetensors"), st_tensors)
        import_local_model(hf_dir, out_dir)

        prompt = "hello world! it's 42"
        py_tok = GPT2BPETokenizer.from_dir(hf_dir)
        py_ids = py_tok.encode(prompt)

        logits_bin = os.path.join(tmp, "c_logits.bin")
        res = subprocess.run(
            [PARITY_BIN, os.path.join(out_dir, "model.bin"),
             os.path.join(out_dir, "tokenizer.bin"), merges_path,
             prompt, logits_bin] + [str(t) for t in seq],
            capture_output=True, text=True, check=True,
        )

        c_ids = None
        c_loss = None
        for line in res.stdout.splitlines():
            if line.startswith("BPE_TOKENS"):
                c_ids = [int(x) for x in line.split()[1:]]
            elif line.startswith("LOSS"):
                c_loss = float(line.split()[1])

        assert c_ids == py_ids, f"C BPE vs Python BPE mismatch:\n  C  = {c_ids}\n  Py = {py_ids}"
        print(f"  [PASS] Pure-C BPEEncoder matches Python GPT2BPETokenizer 100% ({len(c_ids)} tokens).")

        assert c_loss is not None
        loss_err = abs(c_loss - ref_loss)
        assert loss_err < 1e-5, f"Loss parity mismatch: C={c_loss} vs Ref={ref_loss} (err={loss_err})"
        print(f"  [PASS] Cross-entropy loss matches FP64 reference (err={loss_err:.2e}).")

        T = len(seq) - 1
        with open(logits_bin, "rb") as fp:
            raw = fp.read()
        floats = array.array("f")
        floats.frombytes(raw)
        if sys.byteorder != "little":
            floats.byteswap()
        assert len(floats) == 2 * T * V

        full_c = floats[: T * V]
        kv_c = floats[T * V :]

        max_full_err = 0.0
        max_kv_err = 0.0
        for t in range(T):
            for v in range(V):
                ref_v = ref_logits[t][v]
                max_full_err = max(max_full_err, abs(full_c[t * V + v] - ref_v))
                max_kv_err = max(max_kv_err, abs(kv_c[t * V + v] - ref_v))

        assert max_full_err < 1e-5, f"Full forward logit parity failed: max_err={max_full_err}"
        assert max_kv_err < 1e-5, f"KV-cache forward logit parity failed: max_err={max_kv_err}"
        print(f"  [PASS] Full forward logits match FP64 OpenAI GPT-2 (max_err={max_full_err:.2e}).")
        print(f"  [PASS] KV-cache step logits match FP64 OpenAI GPT-2 (max_err={max_kv_err:.2e}).")

    print("=== test_gpt2_parity PASSED! ===\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
