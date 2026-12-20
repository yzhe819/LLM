#!/usr/bin/env python3
"""Unit & integration tests covering tools/ modules, security guards, and live CLI stop/resume."""

from __future__ import annotations

import array
import io
import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOLS_DIR = os.path.join(ROOT_DIR, "tools")
LLM_BIN = os.path.join(ROOT_DIR, "llm")
sys.path.insert(0, TOOLS_DIR)

import bpe_tokenizer
import import_local_model
import import_online_model
import llmc_format
import safetensors_reader


def _f32(vals) -> bytes:
    return llmc_format.f32_array_to_le_bytes(array.array("f", vals))


def _bf16(vals) -> bytes:
    f32 = _f32(vals)
    out = bytearray(len(vals) * 2)
    out[0::2], out[1::2] = f32[2::4], f32[3::4]
    return bytes(out)


def _write_st(path: str, tensors: dict) -> None:
    hdr, body = {}, bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(body)
        body.extend(raw)
        hdr[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [start, len(body)]}
    hb = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as fp:
        fp.write(struct.pack("<Q", len(hb)) + hb + body)


def _tiny_hf_tensors(V=260, L=2, C=16, maxT=32, conv1d=True, prefix=""):
    t = {
        f"{prefix}wte.weight": ("F32", (V, C), _f32([0.01] * (V * C))),
        f"{prefix}wpe.weight": ("BF16", (maxT, C), _bf16([0.02] * (maxT * C))),
        f"{prefix}ln_f.weight": ("F32", (C,), _f32([1.0] * C)),
        f"{prefix}ln_f.bias": ("F32", (C,), _f32([0.0] * C)),
    }
    for i in range(L):
        t[f"{prefix}h.{i}.ln_1.weight"] = ("F32", (C,), _f32([1.0] * C))
        t[f"{prefix}h.{i}.ln_1.bias"] = ("F32", (C,), _f32([0.0] * C))
        t[f"{prefix}h.{i}.attn.c_attn.weight"] = ("BF16", (C, 3 * C) if conv1d else (3 * C, C), _bf16([0.01] * (3 * C * C)))
        t[f"{prefix}h.{i}.attn.c_attn.bias"] = ("F32", (3 * C,), _f32([0.0] * (3 * C)))
        t[f"{prefix}h.{i}.attn.c_proj.weight"] = ("F32", (C, C), _f32([0.01] * (C * C)))
        t[f"{prefix}h.{i}.attn.c_proj.bias"] = ("F32", (C,), _f32([0.0] * C))
        t[f"{prefix}h.{i}.ln_2.weight"] = ("F32", (C,), _f32([1.0] * C))
        t[f"{prefix}h.{i}.ln_2.bias"] = ("F32", (C,), _f32([0.0] * C))
        t[f"{prefix}h.{i}.mlp.c_fc.weight"] = ("F32", (C, 4 * C) if conv1d else (4 * C, C), _f32([0.01] * (4 * C * C)))
        t[f"{prefix}h.{i}.mlp.c_fc.bias"] = ("F32", (4 * C,), _f32([0.0] * (4 * C)))
        t[f"{prefix}h.{i}.mlp.c_proj.weight"] = ("BF16", (4 * C, C) if conv1d else (C, 4 * C), _bf16([0.01] * (4 * C * C)))
        t[f"{prefix}h.{i}.mlp.c_proj.bias"] = ("F32", (C,), _f32([0.0] * C))
    return t


def _write_tiny_vocab(directory: str) -> None:
    b2u = bpe_tokenizer._bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    vocab[b2u[ord("h")] + b2u[ord("e")]] = 256
    vocab[b2u[ord("l")] + b2u[ord("l")]] = 257
    vocab["hell"] = 258
    vocab["<|endoftext|>"] = 259
    with open(os.path.join(directory, "vocab.json"), "w", encoding="utf-8") as fp:
        json.dump(vocab, fp)
    with open(os.path.join(directory, "merges.txt"), "w", encoding="utf-8") as fp:
        fp.write("#version: 0.2\nh e\nl l\nhe ll\n")


class TestToolsAndSecurity(unittest.TestCase):
    def test_format_dtypes_transpose_pad_and_writers(self):
        vals = [0.0, 1.0, -2.5, 3.25]
        for dtype, raw, places in (
            ("F32", _f32(vals), 5), ("BF16", _bf16(vals), 2),
            ("F16", struct.pack(f"<{len(vals)}e", *vals), 3),
        ):
            for a, b in zip(vals, llmc_format.bytes_to_f32_array(raw, dtype)):
                self.assertAlmostEqual(a, b, places=places)
        with self.assertRaises(ValueError):
            llmc_format.bytes_to_f32_array(b"\x00\x00", "INT8")

        mat = array.array("f", [1, 2, 3, 4, 5, 6])
        self.assertEqual(list(llmc_format.transpose_2d_f32(mat, 2, 3)), [1.0, 4.0, 2.0, 5.0, 3.0, 6.0])
        self.assertEqual(list(llmc_format.pad_2d_rows_f32(mat, 2, 4, 3)[6:]), [0.0] * 6)

        with tempfile.TemporaryDirectory() as tmp:
            ds = os.path.join(tmp, "ds.bin")
            self.assertEqual(llmc_format.write_llmc_dataset(ds, [1, 2, 3, 4]), 4)
            with self.assertRaises(ValueError):
                llmc_format.write_llmc_dataset(ds, [70000])
            llmc_format.write_llmc_tokenizer(os.path.join(tmp, "tok.bin"), [b"a", b"bc"], eot_token=1)

    def test_safetensors_sharded_and_security_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            tensors = _tiny_hf_tensors(prefix="transformer.")
            keys = list(tensors)
            s1, s2 = {k: tensors[k] for k in keys[:len(keys)//2]}, {k: tensors[k] for k in keys[len(keys)//2:]}
            _write_st(os.path.join(tmp, "m1.safetensors"), s1)
            _write_st(os.path.join(tmp, "m2.safetensors"), s2)
            wmap = {**{k: "m1.safetensors" for k in s1}, **{k: "m2.safetensors" for k in s2}}
            with open(os.path.join(tmp, "model.safetensors.index.json"), "w", encoding="utf-8") as fp:
                json.dump({"weight_map": wmap}, fp)
            with safetensors_reader.SafetensorsReader.from_path(tmp) as r:
                self.assertTrue(r.has_key("transformer.wte.weight"))
                arr, shape = r.get_gpt2_f32("wte.weight")
                self.assertEqual((shape, len(arr)), ((260, 16), 260 * 16))
                with self.assertRaises(KeyError):
                    r.resolve_gpt2_key("missing.weight")

            # Reject path traversal and negative shapes
            bad_idx = os.path.join(tmp, "bad.index.json")
            with open(bad_idx, "w", encoding="utf-8") as fp:
                json.dump({"weight_map": {"wte.weight": "../../etc/passwd"}}, fp)
            with self.assertRaises(ValueError):
                safetensors_reader.SafetensorsReader.from_path(bad_idx)

            neg_st = os.path.join(tmp, "neg.safetensors")
            _write_st(neg_st, {"bad": ("F32", (-2, -3), _f32([0.0] * 6))})
            with self.assertRaises(ValueError):
                safetensors_reader.SafetensorsReader.from_path(neg_st)

    def test_tokenizers_byte_vocab_and_tokenizer_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            bt = bpe_tokenizer.ByteTokenizer()
            self.assertEqual(bt.decode(bt.encode("Hello GPT-2!")), "Hello GPT-2!")
            bt.export_llmc(os.path.join(tmp, "byte.bin"))
            _write_tiny_vocab(tmp)
            gt = bpe_tokenizer.GPT2BPETokenizer.from_dir(tmp)
            ids = gt.encode("hello world!")
            self.assertIn(258, ids)
            self.assertEqual(gt.decode(ids), "hello world!")
            gt.export_llmc(os.path.join(tmp, "gpt2.bin"))

            tj_dir = os.path.join(tmp, "tj")
            os.makedirs(tj_dir)
            with open(os.path.join(tmp, "vocab.json"), "r", encoding="utf-8") as fp:
                vocab = json.load(fp)
            with open(os.path.join(tj_dir, "tokenizer.json"), "w", encoding="utf-8") as fp:
                json.dump({"model": {"vocab": vocab, "merges": ["h e"]},
                           "added_tokens": [{"id": 259, "content": "<|endoftext|>"}]}, fp)
            self.assertIn(256, bpe_tokenizer.GPT2BPETokenizer.from_dir(tj_dir).encode("he"))

    def test_importers_and_url_security_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            hf = os.path.join(tmp, "hf")
            os.makedirs(hf)
            cfg_json = {"model_type": "gpt2", "vocab_size": 260, "n_positions": 32, "n_layer": 2, "n_head": 2, "n_embd": 16}
            with open(os.path.join(hf, "config.json"), "w", encoding="utf-8") as fp:
                json.dump(cfg_json, fp)
            _write_tiny_vocab(hf)
            _write_st(os.path.join(hf, "model.safetensors"), _tiny_hf_tensors(conv1d=True))

            out1, out2, out3 = os.path.join(tmp, "o1"), os.path.join(tmp, "o2"), os.path.join(tmp, "o3")
            import_local_model.import_local_model(hf, out1)
            mbin, tbin = os.path.join(out1, "model.bin"), os.path.join(out1, "tokenizer.bin")
            cfg = llmc_format.read_llmc_model_header(mbin)
            self.assertEqual((cfg.vocab_size, cfg.padded_vocab_size, cfg.num_layers), (260, 384, 2))
            import_local_model.import_local_model(mbin, out2)
            lin_st = os.path.join(tmp, "lin.safetensors")
            _write_st(lin_st, _tiny_hf_tensors(conv1d=False))
            import_local_model.import_local_model(lin_st, out3, config_path=os.path.join(hf, "config.json"))

            self.assertIn("llm.c Weights (.bin)", subprocess.run([LLM_BIN, "inspect", mbin], capture_output=True, text=True, check=True).stdout)
            self.assertIn("hello", subprocess.run([LLM_BIN, "generate", "--model", mbin, "--tokenizer", tbin,
                                                   "--prompt", "hello", "--max-tokens", "6", "--temperature", "0.0"],
                                                  capture_output=True, text=True, check=True).stdout)

            # Security guards: block file:// URL scheme & HF repo injection
            with self.assertRaises(ValueError):
                import_online_model.download_file("file:///etc/passwd", os.path.join(tmp, "x"))
            with self.assertRaises(ValueError):
                import_online_model.import_from_huggingface("../evil", os.path.join(tmp, "y"))

            # Mocked HuggingFace + direct URL download & cache reuse
            fmap = {}
            for n in ("config.json", "vocab.json", "merges.txt", "model.safetensors"):
                with open(os.path.join(hf, n), "rb") as fp:
                    fmap[n] = fp.read()
            with open(mbin, "rb") as fp:
                fmap["direct.bin"] = fp.read()

            class FakeResp(io.BytesIO):
                def __init__(self, data: bytes, final_url: str = "https://example.test/ok"):
                    super().__init__(data)
                    self.headers = {"Content-Length": str(len(data))}
                    self._url = final_url
                def geturl(self): return self._url
                def __enter__(self): return self
                def __exit__(self, *a): self.close()

            with mock.patch.object(import_online_model.urllib.request, "urlopen",
                                   return_value=FakeResp(b"x", "ftp://evil.test/x")):
                with self.assertRaises(ValueError):
                    import_online_model.download_file("https://example.test/r", os.path.join(tmp, "r"))

            def fake_open(req, timeout=60):
                url = req.full_url if hasattr(req, "full_url") else str(req)
                name = url.rsplit("/", 1)[-1]
                if name not in fmap:
                    raise import_online_model.urllib.error.HTTPError(url, 404, "Not Found", {}, None)
                return FakeResp(fmap[name])

            online_out, direct_out = os.path.join(tmp, "online"), os.path.join(tmp, "direct")
            with mock.patch.object(import_online_model.urllib.request, "urlopen", side_effect=fake_open):
                import_online_model.import_from_huggingface("gpt2", online_out)
                import_online_model.import_from_huggingface("gpt2", online_out)  # cache hit
                import_online_model.import_from_direct_url("https://example.test/direct.bin", direct_out)
            self.assertTrue(os.path.isfile(os.path.join(online_out, "model.bin")))
            self.assertTrue(os.path.isfile(os.path.join(direct_out, "model.bin")))

    def test_prepare_dataset_and_live_sigint_stop_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir, ckpt, exp = os.path.join(tmp, "byte"), os.path.join(tmp, "r.ckpt"), os.path.join(tmp, "e.bin")
            sample_txt = os.path.join(ROOT_DIR, "data", "sample.txt")
            subprocess.run([sys.executable, os.path.join(TOOLS_DIR, "prepare_dataset.py"),
                            "--input", sample_txt, "--out-dir", data_dir], capture_output=True, check=True)
            vdir, gdir = os.path.join(tmp, "v"), os.path.join(tmp, "g")
            os.makedirs(vdir)
            _write_tiny_vocab(vdir)
            subprocess.run([sys.executable, os.path.join(TOOLS_DIR, "prepare_dataset.py"),
                            "--input", sample_txt, "--tokenizer", "gpt2", "--vocab-dir", vdir, "--out-dir", gdir],
                           capture_output=True, check=True)
            bad = subprocess.run([sys.executable, os.path.join(TOOLS_DIR, "prepare_dataset.py"),
                                  "--input", sample_txt, "--out-dir", data_dir, "--val-ratio", "1.5"],
                                 capture_output=True)
            self.assertNotEqual(bad.returncode, 0)

            proc = subprocess.Popen(
                [LLM_BIN, "train", "--init-scratch", "--layers", "2", "--heads", "2", "--channels", "32",
                 "--vocab-size", "256", "--max-seq-len", "64",
                 "--train-data", os.path.join(data_dir, "train.bin"), "--val-data", os.path.join(data_dir, "val.bin"),
                 "--tokenizer", os.path.join(data_dir, "tokenizer.bin"), "-B", "2", "-T", "32",
                 "--steps", "0", "--save-every", "1000", "--checkpoint", ckpt, "--export", exp],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            seen = []
            assert proc.stdout is not None
            for line in proc.stdout:
                seen.append(line)
                if "step     3" in line:
                    proc.send_signal(signal.SIGINT)
                    break
            rest, err = proc.communicate(timeout=15)
            self.assertEqual(proc.returncode, 0, msg=err)
            self.assertIn("Gracefully stopped", "".join(seen) + rest)
            self.assertTrue(os.path.isfile(ckpt) and os.path.isfile(exp))

            res = subprocess.run(
                [LLM_BIN, "train", "--resume", ckpt, "--train-data", os.path.join(data_dir, "train.bin"),
                 "-B", "2", "-T", "32", "--steps", "10", "--checkpoint", ckpt],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("Restored step=", res.stdout)
            self.assertIn("Completed training at step 10", res.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
