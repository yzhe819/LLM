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


def _f32_bytes(values) -> bytes:
    return llmc_format.f32_array_to_le_bytes(array.array("f", values))


def _bf16_bytes(values) -> bytes:
    f32 = _f32_bytes(values)
    out = bytearray(len(values) * 2)
    out[0::2] = f32[2::4]
    out[1::2] = f32[3::4]
    return bytes(out)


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


def _tiny_hf_tensors(
    vocab_size: int = 260,
    num_layers: int = 2,
    channels: int = 16,
    max_seq_len: int = 32,
    conv1d: bool = True,
    prefix: str = "",
) -> dict:
    qkv_shape = (channels, 3 * channels) if conv1d else (3 * channels, channels)
    fc_shape = (channels, 4 * channels) if conv1d else (4 * channels, channels)
    fcproj_shape = (4 * channels, channels) if conv1d else (channels, 4 * channels)

    tensors = {
        f"{prefix}wte.weight": ("F32", (vocab_size, channels), _f32_bytes([0.01] * (vocab_size * channels))),
        f"{prefix}wpe.weight": ("BF16", (max_seq_len, channels), _bf16_bytes([0.02] * (max_seq_len * channels))),
        f"{prefix}ln_f.weight": ("F32", (channels,), _f32_bytes([1.0] * channels)),
        f"{prefix}ln_f.bias": ("F32", (channels,), _f32_bytes([0.0] * channels)),
    }
    for i in range(num_layers):
        tensors[f"{prefix}h.{i}.ln_1.weight"] = ("F32", (channels,), _f32_bytes([1.0] * channels))
        tensors[f"{prefix}h.{i}.ln_1.bias"] = ("F32", (channels,), _f32_bytes([0.0] * channels))
        tensors[f"{prefix}h.{i}.attn.c_attn.weight"] = ("BF16", qkv_shape, _bf16_bytes([0.01] * (3 * channels * channels)))
        tensors[f"{prefix}h.{i}.attn.c_attn.bias"] = ("F32", (3 * channels,), _f32_bytes([0.0] * (3 * channels)))
        tensors[f"{prefix}h.{i}.attn.c_proj.weight"] = ("F32", (channels, channels), _f32_bytes([0.01] * (channels * channels)))
        tensors[f"{prefix}h.{i}.attn.c_proj.bias"] = ("F32", (channels,), _f32_bytes([0.0] * channels))
        tensors[f"{prefix}h.{i}.ln_2.weight"] = ("F32", (channels,), _f32_bytes([1.0] * channels))
        tensors[f"{prefix}h.{i}.ln_2.bias"] = ("F32", (channels,), _f32_bytes([0.0] * channels))
        tensors[f"{prefix}h.{i}.mlp.c_fc.weight"] = ("F32", fc_shape, _f32_bytes([0.01] * (4 * channels * channels)))
        tensors[f"{prefix}h.{i}.mlp.c_fc.bias"] = ("F32", (4 * channels,), _f32_bytes([0.0] * (4 * channels)))
        tensors[f"{prefix}h.{i}.mlp.c_proj.weight"] = ("BF16", fcproj_shape, _bf16_bytes([0.01] * (4 * channels * channels)))
        tensors[f"{prefix}h.{i}.mlp.c_proj.bias"] = ("F32", (channels,), _f32_bytes([0.0] * channels))
    return tensors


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


class _FakeHTTPResponse(io.BytesIO):
    def __init__(self, data: bytes, final_url: str = "https://example.test/ok") -> None:
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data))}
        self._final_url = final_url

    def geturl(self) -> str:
        return self._final_url

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args) -> None:
        self.close()


class TestToolsAndSecurity(unittest.TestCase):
    def test_format_dtypes_transpose_pad_and_writers(self) -> None:
        vals = [0.0, 1.0, -2.5, 3.25]
        cases = (
            ("F32", _f32_bytes(vals), 5),
            ("BF16", _bf16_bytes(vals), 2),
            ("F16", struct.pack(f"<{len(vals)}e", *vals), 3),
        )
        for dtype, raw, places in cases:
            decoded = llmc_format.bytes_to_f32_array(raw, dtype)
            for expected, actual in zip(vals, decoded):
                self.assertAlmostEqual(expected, actual, places=places)

        with self.assertRaises(ValueError):
            llmc_format.bytes_to_f32_array(b"\x00\x00", "INT8")

        mat = array.array("f", [1, 2, 3, 4, 5, 6])
        self.assertEqual(
            list(llmc_format.transpose_2d_f32(mat, 2, 3)),
            [1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
        )
        self.assertEqual(list(llmc_format.pad_2d_rows_f32(mat, 2, 4, 3)[6:]), [0.0] * 6)

        with tempfile.TemporaryDirectory() as tmp:
            ds_path = os.path.join(tmp, "ds.bin")
            self.assertEqual(llmc_format.write_llmc_dataset(ds_path, [1, 2, 3, 4]), 4)
            with self.assertRaises(ValueError):
                llmc_format.write_llmc_dataset(ds_path, [70000])
            llmc_format.write_llmc_tokenizer(
                os.path.join(tmp, "tok.bin"), [b"a", b"bc"], eot_token=1
            )

    def test_safetensors_sharded_and_security_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tensors = _tiny_hf_tensors(prefix="transformer.")
            keys = list(tensors)
            mid = len(keys) // 2
            shard1 = {k: tensors[k] for k in keys[:mid]}
            shard2 = {k: tensors[k] for k in keys[mid:]}

            _write_safetensors(os.path.join(tmp, "m1.safetensors"), shard1)
            _write_safetensors(os.path.join(tmp, "m2.safetensors"), shard2)
            weight_map = {}
            for k in shard1:
                weight_map[k] = "m1.safetensors"
            for k in shard2:
                weight_map[k] = "m2.safetensors"

            index_path = os.path.join(tmp, "model.safetensors.index.json")
            with open(index_path, "w", encoding="utf-8") as fp:
                json.dump({"weight_map": weight_map}, fp)

            with safetensors_reader.SafetensorsReader.from_path(tmp) as reader:
                self.assertTrue(reader.has_key("transformer.wte.weight"))
                arr, shape = reader.get_gpt2_f32("wte.weight")
                self.assertEqual(shape, (260, 16))
                self.assertEqual(len(arr), 260 * 16)
                with self.assertRaises(KeyError):
                    reader.resolve_gpt2_key("missing.weight")

            # Reject shard path traversal and negative tensor shapes.
            bad_index = os.path.join(tmp, "bad.index.json")
            with open(bad_index, "w", encoding="utf-8") as fp:
                json.dump({"weight_map": {"wte.weight": "../../etc/passwd"}}, fp)
            with self.assertRaises(ValueError):
                safetensors_reader.SafetensorsReader.from_path(bad_index)

            neg_st = os.path.join(tmp, "neg.safetensors")
            _write_safetensors(neg_st, {"bad": ("F32", (-2, -3), _f32_bytes([0.0] * 6))})
            with self.assertRaises(ValueError):
                safetensors_reader.SafetensorsReader.from_path(neg_st)

    def test_tokenizers_byte_vocab_and_tokenizer_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            byte_tok = bpe_tokenizer.ByteTokenizer()
            self.assertEqual(byte_tok.decode(byte_tok.encode("Hello GPT-2!")), "Hello GPT-2!")
            byte_tok.export_llmc(os.path.join(tmp, "byte.bin"))

            _write_tiny_vocab(tmp)
            gpt2_tok = bpe_tokenizer.GPT2BPETokenizer.from_dir(tmp)
            ids = gpt2_tok.encode("hello world!")
            self.assertIn(258, ids)
            self.assertEqual(gpt2_tok.decode(ids), "hello world!")
            gpt2_tok.export_llmc(os.path.join(tmp, "gpt2.bin"))

            tj_dir = os.path.join(tmp, "tj")
            os.makedirs(tj_dir)
            with open(os.path.join(tmp, "vocab.json"), "r", encoding="utf-8") as fp:
                vocab = json.load(fp)
            tok_json = {
                "model": {"vocab": vocab, "merges": ["h e"]},
                "added_tokens": [{"id": 259, "content": "<|endoftext|>"}],
            }
            with open(os.path.join(tj_dir, "tokenizer.json"), "w", encoding="utf-8") as fp:
                json.dump(tok_json, fp)

            tj_tok = bpe_tokenizer.GPT2BPETokenizer.from_dir(tj_dir)
            self.assertIn(256, tj_tok.encode("he"))

    def test_importers_and_url_security_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hf_dir = os.path.join(tmp, "hf")
            os.makedirs(hf_dir)
            cfg_json = {
                "model_type": "gpt2",
                "vocab_size": 260,
                "n_positions": 32,
                "n_layer": 2,
                "n_head": 2,
                "n_embd": 16,
            }
            with open(os.path.join(hf_dir, "config.json"), "w", encoding="utf-8") as fp:
                json.dump(cfg_json, fp)
            _write_tiny_vocab(hf_dir)
            _write_safetensors(
                os.path.join(hf_dir, "model.safetensors"), _tiny_hf_tensors(conv1d=True)
            )

            out1 = os.path.join(tmp, "o1")
            out2 = os.path.join(tmp, "o2")
            out3 = os.path.join(tmp, "o3")
            import_local_model.import_local_model(hf_dir, out1)

            model_bin = os.path.join(out1, "model.bin")
            tok_bin = os.path.join(out1, "tokenizer.bin")
            cfg = llmc_format.read_llmc_model_header(model_bin)
            self.assertEqual((cfg.vocab_size, cfg.padded_vocab_size, cfg.num_layers), (260, 384, 2))

            import_local_model.import_local_model(model_bin, out2)
            lin_st = os.path.join(tmp, "lin.safetensors")
            _write_safetensors(lin_st, _tiny_hf_tensors(conv1d=False))
            import_local_model.import_local_model(
                lin_st, out3, config_path=os.path.join(hf_dir, "config.json")
            )

            inspect_res = subprocess.run(
                [LLM_BIN, "inspect", model_bin], capture_output=True, text=True, check=True
            )
            self.assertIn("llm.c Weights (.bin)", inspect_res.stdout)

            gen_res = subprocess.run(
                [
                    LLM_BIN, "generate",
                    "--model", model_bin,
                    "--tokenizer", tok_bin,
                    "--prompt", "hello",
                    "--max-tokens", "6",
                    "--temperature", "0.0",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("hello", gen_res.stdout)

            # Security guards: block non-HTTP schemes, HF repo traversal, and unsafe redirects.
            with self.assertRaises(ValueError):
                import_online_model.download_file("file:///etc/passwd", os.path.join(tmp, "x"))
            with self.assertRaises(ValueError):
                import_online_model.import_from_huggingface("../evil", os.path.join(tmp, "y"))
            with mock.patch.object(
                import_online_model.urllib.request,
                "urlopen",
                return_value=_FakeHTTPResponse(b"x", final_url="ftp://evil.test/x"),
            ):
                with self.assertRaises(ValueError):
                    import_online_model.download_file(
                        "https://example.test/r", os.path.join(tmp, "r")
                    )

            # Mocked HuggingFace + direct URL download and cache reuse.
            file_map = {}
            for name in ("config.json", "vocab.json", "merges.txt", "model.safetensors"):
                with open(os.path.join(hf_dir, name), "rb") as fp:
                    file_map[name] = fp.read()
            with open(model_bin, "rb") as fp:
                file_map["direct.bin"] = fp.read()

            def fake_urlopen(req, timeout=60):
                url = req.full_url if hasattr(req, "full_url") else str(req)
                filename = url.rsplit("/", 1)[-1]
                if filename not in file_map:
                    raise import_online_model.urllib.error.HTTPError(
                        url, 404, "Not Found", {}, None
                    )
                return _FakeHTTPResponse(file_map[filename])

            online_out = os.path.join(tmp, "online")
            direct_out = os.path.join(tmp, "direct")
            with mock.patch.object(
                import_online_model.urllib.request, "urlopen", side_effect=fake_urlopen
            ):
                import_online_model.import_from_huggingface("gpt2", online_out)
                import_online_model.import_from_huggingface("gpt2", online_out)  # cache hit
                import_online_model.import_from_direct_url(
                    "https://example.test/direct.bin", direct_out
                )
            self.assertTrue(os.path.isfile(os.path.join(online_out, "model.bin")))
            self.assertTrue(os.path.isfile(os.path.join(direct_out, "model.bin")))

    def test_prepare_dataset_and_live_sigint_stop_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = os.path.join(tmp, "byte")
            ckpt_path = os.path.join(tmp, "resume.ckpt")
            export_path = os.path.join(tmp, "export.bin")
            sample_txt = os.path.join(ROOT_DIR, "data", "sample.txt")
            prep_script = os.path.join(TOOLS_DIR, "prepare_dataset.py")

            subprocess.run(
                [sys.executable, prep_script, "--input", sample_txt, "--out-dir", data_dir],
                capture_output=True,
                check=True,
            )

            vocab_dir = os.path.join(tmp, "vocab")
            gpt2_data_dir = os.path.join(tmp, "gpt2_data")
            os.makedirs(vocab_dir)
            _write_tiny_vocab(vocab_dir)
            subprocess.run(
                [
                    sys.executable, prep_script,
                    "--input", sample_txt,
                    "--tokenizer", "gpt2",
                    "--vocab-dir", vocab_dir,
                    "--out-dir", gpt2_data_dir,
                ],
                capture_output=True,
                check=True,
            )

            bad = subprocess.run(
                [
                    sys.executable, prep_script,
                    "--input", sample_txt,
                    "--out-dir", data_dir,
                    "--val-ratio", "1.5",
                ],
                capture_output=True,
            )
            self.assertNotEqual(bad.returncode, 0)

            proc = subprocess.Popen(
                [
                    LLM_BIN, "train",
                    "--init-scratch",
                    "--layers", "2",
                    "--heads", "2",
                    "--channels", "32",
                    "--vocab-size", "256",
                    "--max-seq-len", "64",
                    "--train-data", os.path.join(data_dir, "train.bin"),
                    "--val-data", os.path.join(data_dir, "val.bin"),
                    "--tokenizer", os.path.join(data_dir, "tokenizer.bin"),
                    "-B", "2",
                    "-T", "32",
                    "--steps", "0",
                    "--save-every", "1000",
                    "--checkpoint", ckpt_path,
                    "--export", export_path,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            seen_lines: list[str] = []
            assert proc.stdout is not None
            for line in proc.stdout:
                seen_lines.append(line)
                if "step     3" in line:
                    proc.send_signal(signal.SIGINT)
                    break

            rest, err = proc.communicate(timeout=15)
            self.assertEqual(proc.returncode, 0, msg=err)
            self.assertIn("Gracefully stopped", "".join(seen_lines) + rest)
            self.assertTrue(os.path.isfile(ckpt_path))
            self.assertTrue(os.path.isfile(export_path))

            resumed = subprocess.run(
                [
                    LLM_BIN, "train",
                    "--resume", ckpt_path,
                    "--train-data", os.path.join(data_dir, "train.bin"),
                    "-B", "2",
                    "-T", "32",
                    "--steps", "10",
                    "--checkpoint", ckpt_path,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Restored step=", resumed.stdout)
            self.assertIn("Completed training at step 10", resumed.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
