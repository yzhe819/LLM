#!/usr/bin/env python3
"""
Comprehensive Python unittest suite covering every file & function in tools/:
  - tools/llmc_format.py
  - tools/safetensors_reader.py (single file, sharded index.json, directory)
  - tools/bpe_tokenizer.py (ByteTokenizer, vocab+merges, tokenizer.json)
  - tools/import_local_model.py (HF dir, standalone safetensors, llm.c .bin)
  - tools/import_online_model.py (config parse, download, HF & direct URL import)
  - tools/prepare_dataset.py (byte & gpt2 BPE modes)
  - Live CLI integration (./llm inspect, generate, train + SIGINT stop + resume)
"""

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
import prepare_dataset
import safetensors_reader


def _f32_bytes(vals) -> bytes:
    a = array.array("f", vals)
    if sys.byteorder != "little":
        a.byteswap()
    return a.tobytes()


def _bf16_bytes(vals) -> bytes:
    f32 = _f32_bytes(vals)
    out = bytearray(len(vals) * 2)
    out[0::2] = f32[2::4]
    out[1::2] = f32[3::4]
    return bytes(out)


def _write_safetensors(path: str, tensors: dict) -> None:
    header = {}
    body = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(body)
        body.extend(raw)
        end = len(body)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [start, end]}
    header_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as fp:
        fp.write(struct.pack("<Q", len(header_bytes)))
        fp.write(header_bytes)
        fp.write(body)


def _make_tiny_hf_tensors(V=260, L=2, C=16, maxT=32, conv1d=True, prefix=""):
    tensors = {
        f"{prefix}wte.weight": ("F32", (V, C), _f32_bytes([0.01] * (V * C))),
        f"{prefix}wpe.weight": ("BF16", (maxT, C), _bf16_bytes([0.02] * (maxT * C))),
        f"{prefix}ln_f.weight": ("F32", (C,), _f32_bytes([1.0] * C)),
        f"{prefix}ln_f.bias": ("F32", (C,), _f32_bytes([0.0] * C)),
    }
    for i in range(L):
        tensors[f"{prefix}h.{i}.ln_1.weight"] = ("F32", (C,), _f32_bytes([1.0] * C))
        tensors[f"{prefix}h.{i}.ln_1.bias"] = ("F32", (C,), _f32_bytes([0.0] * C))
        qkv_shape = (C, 3 * C) if conv1d else (3 * C, C)
        fc_shape = (C, 4 * C) if conv1d else (4 * C, C)
        fcp_shape = (4 * C, C) if conv1d else (C, 4 * C)
        tensors[f"{prefix}h.{i}.attn.c_attn.weight"] = ("BF16", qkv_shape, _bf16_bytes([0.01] * (C * 3 * C)))
        tensors[f"{prefix}h.{i}.attn.c_attn.bias"] = ("F32", (3 * C,), _f32_bytes([0.0] * (3 * C)))
        tensors[f"{prefix}h.{i}.attn.c_proj.weight"] = ("F32", (C, C), _f32_bytes([0.01] * (C * C)))
        tensors[f"{prefix}h.{i}.attn.c_proj.bias"] = ("F32", (C,), _f32_bytes([0.0] * C))
        tensors[f"{prefix}h.{i}.ln_2.weight"] = ("F32", (C,), _f32_bytes([1.0] * C))
        tensors[f"{prefix}h.{i}.ln_2.bias"] = ("F32", (C,), _f32_bytes([0.0] * C))
        tensors[f"{prefix}h.{i}.mlp.c_fc.weight"] = ("F32", fc_shape, _f32_bytes([0.01] * (C * 4 * C)))
        tensors[f"{prefix}h.{i}.mlp.c_fc.bias"] = ("F32", (4 * C,), _f32_bytes([0.0] * (4 * C)))
        tensors[f"{prefix}h.{i}.mlp.c_proj.weight"] = ("BF16", fcp_shape, _bf16_bytes([0.01] * (4 * C * C)))
        tensors[f"{prefix}h.{i}.mlp.c_proj.bias"] = ("F32", (C,), _f32_bytes([0.0] * C))
    return tensors


def _write_tiny_vocab(directory: str) -> None:
    b2u = bpe_tokenizer._bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    vocab[b2u[ord("h")] + b2u[ord("e")]] = 256
    vocab[b2u[ord("l")] + b2u[ord("l")]] = 257
    vocab[b2u[ord("h")] + b2u[ord("e")] + b2u[ord("l")] + b2u[ord("l")]] = 258
    vocab["<|endoftext|>"] = 259
    with open(os.path.join(directory, "vocab.json"), "w", encoding="utf-8") as fp:
        json.dump(vocab, fp)
    with open(os.path.join(directory, "merges.txt"), "w", encoding="utf-8") as fp:
        fp.write("#version: 0.2\n")
        fp.write(f"{b2u[ord('h')]} {b2u[ord('e')]}\n")
        fp.write(f"{b2u[ord('l')]} {b2u[ord('l')]}\n")
        fp.write(f"{b2u[ord('h')] + b2u[ord('e')]} {b2u[ord('l')] + b2u[ord('l')]}\n")


class TestLLMCFormat(unittest.TestCase):
    def test_dtypes_transpose_and_pad(self):
        vals = [0.0, 1.0, -2.5, 3.25]
        f32 = list(llmc_format.bytes_to_f32_array(_f32_bytes(vals), "F32"))
        bf16 = list(llmc_format.bytes_to_f32_array(_bf16_bytes(vals), "BF16"))
        f16 = list(llmc_format.bytes_to_f32_array(struct.pack(f"<{len(vals)}e", *vals), "F16"))
        for a, b, c, d in zip(vals, f32, bf16, f16):
            self.assertAlmostEqual(a, b, places=5)
            self.assertAlmostEqual(a, c, places=2)
            self.assertAlmostEqual(a, d, places=3)

        with self.assertRaises(ValueError):
            llmc_format.bytes_to_f32_array(b"\x00\x00", "INT8")

        mat = array.array("f", [1, 2, 3, 4, 5, 6])
        self.assertEqual(list(llmc_format.transpose_2d_f32(mat, 2, 3)), [1.0, 4.0, 2.0, 5.0, 3.0, 6.0])

        padded = llmc_format.pad_2d_rows_f32(mat, 2, 4, 3)
        self.assertEqual(len(padded), 12)
        self.assertEqual(list(padded[6:]), [0.0] * 6)

    def test_dataset_and_tokenizer_writers(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_path = os.path.join(tmp, "ds.bin")
            count = llmc_format.write_llmc_dataset(ds_path, [1, 2, 3, 4])
            self.assertEqual(count, 4)
            with self.assertRaises(ValueError):
                llmc_format.write_llmc_dataset(ds_path, [70000])

            tok_path = os.path.join(tmp, "tok.bin")
            llmc_format.write_llmc_tokenizer(tok_path, [b"a", b"bc"], eot_token=1)
            self.assertTrue(os.path.isfile(tok_path))


class TestSafetensorsReader(unittest.TestCase):
    def test_single_sharded_and_prefix_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Sharded safetensors with transformer. prefix
            tensors = _make_tiny_hf_tensors(prefix="transformer.")
            keys = list(tensors.keys())
            half = len(keys) // 2
            shard1 = {k: tensors[k] for k in keys[:half]}
            shard2 = {k: tensors[k] for k in keys[half:]}
            _write_safetensors(os.path.join(tmp, "model-00001.safetensors"), shard1)
            _write_safetensors(os.path.join(tmp, "model-00002.safetensors"), shard2)
            weight_map = {k: "model-00001.safetensors" for k in shard1}
            weight_map.update({k: "model-00002.safetensors" for k in shard2})
            with open(os.path.join(tmp, "model.safetensors.index.json"), "w", encoding="utf-8") as fp:
                json.dump({"weight_map": weight_map}, fp)

            reader = safetensors_reader.SafetensorsReader.from_path(tmp)
            self.assertTrue(reader.has_key("transformer.wte.weight"))
            arr, shape = reader.get_gpt2_f32("wte.weight")
            self.assertEqual(shape, (260, 16))
            self.assertEqual(len(arr), 260 * 16)
            with self.assertRaises(KeyError):
                reader.resolve_gpt2_key("nonexistent.weight")
            reader.close()

            # Reject path traversal in model.safetensors.index.json
            bad_idx = os.path.join(tmp, "bad.index.json")
            with open(bad_idx, "w", encoding="utf-8") as fp:
                json.dump({"weight_map": {"wte.weight": "../../etc/passwd"}}, fp)
            with self.assertRaises(ValueError):
                safetensors_reader.SafetensorsReader.from_path(bad_idx)


class TestTokenizers(unittest.TestCase):
    def test_byte_and_gpt2_bpe_vocab_and_tokenizer_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            bt = bpe_tokenizer.ByteTokenizer()
            self.assertEqual(bt.decode(bt.encode("Hello GPT-2!")), "Hello GPT-2!")
            bt.export_llmc(os.path.join(tmp, "byte_tok.bin"))

            _write_tiny_vocab(tmp)
            gt = bpe_tokenizer.GPT2BPETokenizer.from_dir(tmp)
            ids = gt.encode("hello world!")
            self.assertIn(258, ids)
            self.assertEqual(gt.decode(ids), "hello world!")
            gt.export_llmc(os.path.join(tmp, "gpt2_tok.bin"))

            # Also verify loading from tokenizer.json format
            tok_json_dir = os.path.join(tmp, "tj")
            os.makedirs(tok_json_dir)
            with open(os.path.join(tmp, "vocab.json"), "r", encoding="utf-8") as fp:
                vocab = json.load(fp)
            b2u = bpe_tokenizer._bytes_to_unicode()
            tok_json = {
                "model": {
                    "vocab": vocab,
                    "merges": [f"{b2u[ord('h')]} {b2u[ord('e')]}"],
                },
                "added_tokens": [{"id": 259, "content": "<|endoftext|>"}],
            }
            with open(os.path.join(tok_json_dir, "tokenizer.json"), "w", encoding="utf-8") as fp:
                json.dump(tok_json, fp)
            gt2 = bpe_tokenizer.GPT2BPETokenizer.from_dir(tok_json_dir)
            self.assertIn(256, gt2.encode("he"))


class TestModelImportersAndCLI(unittest.TestCase):
    def test_import_local_hf_linear_and_existing_llmc_bin(self):
        with tempfile.TemporaryDirectory() as tmp:
            hf_dir = os.path.join(tmp, "hf")
            os.makedirs(hf_dir)
            with open(os.path.join(hf_dir, "config.json"), "w", encoding="utf-8") as fp:
                json.dump(
                    {"model_type": "gpt2", "vocab_size": 260, "n_positions": 32,
                     "n_layer": 2, "n_head": 2, "n_embd": 16},
                    fp,
                )
            _write_tiny_vocab(hf_dir)
            _write_safetensors(os.path.join(hf_dir, "model.safetensors"), _make_tiny_hf_tensors(conv1d=True))

            out1 = os.path.join(tmp, "out1")
            import_local_model.import_local_model(hf_dir, out1)
            model_bin = os.path.join(out1, "model.bin")
            tok_bin = os.path.join(out1, "tokenizer.bin")
            cfg = llmc_format.read_llmc_model_header(model_bin)
            self.assertEqual((cfg.vocab_size, cfg.padded_vocab_size, cfg.num_layers), (260, 384, 2))

            # Re-importing an existing llm.c .bin file validates and copies cleanly
            out2 = os.path.join(tmp, "out2")
            import_local_model.import_local_model(model_bin, out2)
            self.assertTrue(os.path.isfile(os.path.join(out2, "model.bin")))

            # Verify nn.Linear (non-Conv1D) orientation auto-detection too
            lin_st = os.path.join(tmp, "linear.safetensors")
            _write_safetensors(lin_st, _make_tiny_hf_tensors(conv1d=False))
            out3 = os.path.join(tmp, "out3")
            import_local_model.import_local_model(
                lin_st, out3, config_path=os.path.join(hf_dir, "config.json")
            )
            self.assertTrue(os.path.isfile(os.path.join(out3, "model.bin")))

            # Verify C binary inspects and generates from imported model
            res_ins = subprocess.run([LLM_BIN, "inspect", model_bin], capture_output=True, text=True, check=True)
            self.assertIn("llm.c Weights (.bin)", res_ins.stdout)
            res_gen = subprocess.run(
                [LLM_BIN, "generate", "--model", model_bin, "--tokenizer", tok_bin,
                 "--prompt", "hello", "--max-tokens", "6", "--temperature", "0.0"],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("hello", res_gen.stdout)

    def test_import_online_model_with_mocked_http(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Build in-memory HuggingFace files served via mocked urlopen
            src_dir = os.path.join(tmp, "remote")
            os.makedirs(src_dir)
            with open(os.path.join(src_dir, "config.json"), "w", encoding="utf-8") as fp:
                json.dump(
                    {"model_type": "gpt2", "vocab_size": 260, "n_positions": 32,
                     "n_layer": 2, "n_head": 2, "n_embd": 16},
                    fp,
                )
            _write_tiny_vocab(src_dir)
            _write_safetensors(os.path.join(src_dir, "model.safetensors"), _make_tiny_hf_tensors())

            file_map = {}
            for name in ("config.json", "vocab.json", "merges.txt", "model.safetensors"):
                with open(os.path.join(src_dir, name), "rb") as fp:
                    file_map[name] = fp.read()

            class FakeResp(io.BytesIO):
                def __init__(self, data: bytes):
                    super().__init__(data)
                    self.headers = {"Content-Length": str(len(data))}

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    self.close()

            def fake_urlopen(req, timeout=60):
                url = req.full_url if hasattr(req, "full_url") else str(req)
                fname = url.rsplit("/", 1)[-1]
                if fname not in file_map:
                    raise import_online_model.urllib.error.HTTPError(url, 404, "Not Found", {}, None)
                return FakeResp(file_map[fname])

            out_dir = os.path.join(tmp, "online_out")
            with mock.patch.object(import_online_model.urllib.request, "urlopen", side_effect=fake_urlopen):
                import_online_model.import_from_huggingface("gpt2", out_dir)
                # Second call exercises cache hit path
                import_online_model.import_from_huggingface("gpt2", out_dir)

            self.assertTrue(os.path.isfile(os.path.join(out_dir, "model.bin")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "tokenizer.bin")))

            # Also test import_from_direct_url with mocked model.bin
            with open(os.path.join(out_dir, "model.bin"), "rb") as fp:
                file_map["direct_gpt2.bin"] = fp.read()
            direct_dir = os.path.join(tmp, "direct_out")
            with mock.patch.object(import_online_model.urllib.request, "urlopen", side_effect=fake_urlopen):
                import_online_model.import_from_direct_url("https://example.test/direct_gpt2.bin", direct_dir)
            self.assertTrue(os.path.isfile(os.path.join(direct_dir, "model.bin")))

    def test_prepare_dataset_and_live_sigint_stop_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = os.path.join(tmp, "data_byte")
            ckpt_path = os.path.join(tmp, "run.ckpt")
            export_path = os.path.join(tmp, "exported.bin")
            sample_txt = os.path.join(ROOT_DIR, "data", "sample.txt")

            # 1. Byte mode prepare_dataset
            subprocess.run(
                [sys.executable, os.path.join(TOOLS_DIR, "prepare_dataset.py"),
                 "--input", sample_txt, "--out-dir", data_dir],
                capture_output=True, text=True, check=True,
            )

            # 2. GPT-2 BPE mode prepare_dataset
            vocab_dir = os.path.join(tmp, "vocab")
            os.makedirs(vocab_dir)
            _write_tiny_vocab(vocab_dir)
            gpt2_data_dir = os.path.join(tmp, "data_gpt2")
            subprocess.run(
                [sys.executable, os.path.join(TOOLS_DIR, "prepare_dataset.py"),
                 "--input", sample_txt, "--tokenizer", "gpt2",
                 "--vocab-dir", vocab_dir, "--out-dir", gpt2_data_dir],
                capture_output=True, text=True, check=True,
            )
            self.assertTrue(os.path.isfile(os.path.join(gpt2_data_dir, "train.bin")))

            # 3. Live indefinite training + real SIGINT (Ctrl+C) + --resume
            proc = subprocess.Popen(
                [
                    LLM_BIN, "train", "--init-scratch",
                    "--layers", "2", "--heads", "2", "--channels", "32",
                    "--vocab-size", "256", "--max-seq-len", "64",
                    "--train-data", os.path.join(data_dir, "train.bin"),
                    "--val-data", os.path.join(data_dir, "val.bin"),
                    "--tokenizer", os.path.join(data_dir, "tokenizer.bin"),
                    "-B", "2", "-T", "32", "--steps", "0", "--save-every", "1000",
                    "--checkpoint", ckpt_path, "--export", export_path,
                ],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )

            seen = []
            assert proc.stdout is not None
            for line in proc.stdout:
                seen.append(line)
                if "step     3" in line:
                    proc.send_signal(signal.SIGINT)
                    break

            rest_out, err_out = proc.communicate(timeout=15)
            full_out = "".join(seen) + rest_out

            self.assertEqual(proc.returncode, 0, msg=err_out)
            self.assertIn("Gracefully stopped", full_out)
            self.assertTrue(os.path.isfile(ckpt_path))
            self.assertTrue(os.path.isfile(export_path))

            res_resume = subprocess.run(
                [
                    LLM_BIN, "train", "--resume", ckpt_path,
                    "--train-data", os.path.join(data_dir, "train.bin"),
                    "-B", "2", "-T", "32", "--steps", "10", "--checkpoint", ckpt_path,
                ],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("Restored step=", res_resume.stdout)
            self.assertIn("Completed training at step 10", res_resume.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
