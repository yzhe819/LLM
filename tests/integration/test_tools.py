#!/usr/bin/env python3
"""Unit & integration tests covering tools/ modules, security guards, and live CLI stop/resume."""

from __future__ import annotations

import array
import gc
import io
import json
import os
import re
import signal
import ssl
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from typing import Any
from unittest import mock

TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from py_test_helpers import (
    LLM_BIN_PATH,
    SAMPLE_TEXT_PATH,
    TOOLS_DIR,
    build_tiny_hf_tensors,
    floats_to_bf16_bytes,
    floats_to_le_bytes,
    write_safetensors_fixture,
    write_tiny_gpt2_vocab,
)

import bpe_tokenizer
import constants
import http_utils
import import_local_model
import import_online_model
import llmc_format
import prepare_dataset
import safetensors_reader

OUT_OF_RANGE_TOKEN_ID = 70000
MOCK_HTTP_TIMEOUT_SEC = 60
SUBPROCESS_TIMEOUT_SEC = 15
TINY_VOCAB_SIZE = 260
TINY_PADDED_VOCAB = 384
TINY_NUM_LAYERS = 2
TINY_NUM_HEADS = 2
TINY_CHANNELS = 16
TINY_MAX_SEQ_LEN = 32


class _FakeHTTPResponse(io.BytesIO):
    def __init__(self, payload: bytes, final_url: str = "https://example.test/ok") -> None:
        super().__init__(payload)
        self.headers = {"Content-Length": str(len(payload))}
        self._final_url = final_url

    def geturl(self) -> str:
        return self._final_url

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class _FakeNonTTYStream(io.StringIO):
    def isatty(self) -> bool:
        return False


class _SharedStorageTensorView:
    """Mock PyTorch tensor slice sharing a larger backing buffer."""

    def __init__(
        self,
        backing_values: list[float],
        offset: int,
        shape: tuple[int, ...],
    ) -> None:
        self._backing = backing_values
        self._offset = offset
        self.shape = shape

    def detach(self) -> _SharedStorageTensorView:
        return self

    def to(self, _dtype: object) -> _SharedStorageTensorView:
        return self

    def contiguous(self) -> _SharedStorageTensorView:
        return self

    def cpu(self) -> _SharedStorageTensorView:
        return self

    def untyped_storage(self) -> bytes:
        return floats_to_le_bytes(self._backing)

    def reshape(self, _dim: int) -> _SharedStorageTensorView:
        return self

    def tolist(self) -> list[float]:
        count = 1
        for dim in self.shape:
            count *= dim
        return list(self._backing[self._offset : self._offset + count])


class _BrokenNumpyTensorView(_SharedStorageTensorView):
    """Mock PyTorch tensor view whose .numpy() raises RuntimeError when numpy is absent."""

    def numpy(self) -> Any:
        raise RuntimeError("Numpy is not available")


def _write_tiny_hf_bundle(directory: str) -> str:
    os.makedirs(directory, exist_ok=True)
    config_payload = {
        "model_type": "gpt2",
        "vocab_size": TINY_VOCAB_SIZE,
        "n_positions": TINY_MAX_SEQ_LEN,
        "n_layer": TINY_NUM_LAYERS,
        "n_head": TINY_NUM_HEADS,
        "n_embd": TINY_CHANNELS,
    }
    config_path = os.path.join(directory, constants.CONFIG_JSON_FILENAME)
    with open(config_path, "w", encoding="utf-8") as file_handle:
        json.dump(config_payload, file_handle)
    write_tiny_gpt2_vocab(directory)
    safetensors_path = os.path.join(directory, constants.SAFETENSORS_SINGLE_FILE)
    write_safetensors_fixture(safetensors_path, build_tiny_hf_tensors(conv1d=True))
    return config_path


class TestBinaryFormatAndDtypes(unittest.TestCase):
    def test_float_dtype_decoding_and_bf16_roundtrip(self) -> None:
        sample_values = [0.0, 1.0, -2.5, 3.25]
        dtype_cases = (
            ("F32", floats_to_le_bytes(sample_values), 5),
            ("BF16", floats_to_bf16_bytes(sample_values), 2),
            ("F16", struct.pack(f"<{len(sample_values)}e", *sample_values), 3),
        )
        for dtype, raw_bytes, decimal_places in dtype_cases:
            decoded = llmc_format.decode_tensor_to_float32_array(raw_bytes, dtype)
            for expected, actual in zip(sample_values, decoded):
                self.assertAlmostEqual(expected, actual, places=decimal_places)

        with self.assertRaises(ValueError):
            llmc_format.decode_tensor_to_float32_array(b"\x00\x00", "INT8")
        with self.assertRaises(ValueError):
            llmc_format.decode_tensor_to_float32_array(b"\x00\x00\x00", "F32")

    def test_matrix_transpose_and_row_padding(self) -> None:
        matrix = array.array("f", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        self.assertEqual(
            list(llmc_format.transpose_2d_f32(matrix, 2, 3)),
            [1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
        )
        padded_matrix = llmc_format.pad_2d_rows_f32(matrix, 2, 4, 3)
        self.assertEqual(list(padded_matrix[6:]), [0.0] * 6)
        with self.assertRaises(ValueError):
            llmc_format.pad_2d_rows_f32(matrix, 3, 2, 2)

    def test_dataset_and_tokenizer_binary_writers(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, constants.TRAIN_BIN_FILENAME)
            written_count = llmc_format.write_llmc_dataset(dataset_path, [1, 2, 3, 4])
            self.assertEqual(written_count, 4)

            with self.assertRaises(ValueError):
                llmc_format.write_llmc_dataset(dataset_path, [OUT_OF_RANGE_TOKEN_ID])

            tokenizer_path = os.path.join(temp_dir, constants.TOKENIZER_BIN_FILENAME)
            llmc_format.write_llmc_tokenizer(tokenizer_path, [b"a", b"bc"], eot_token=1)
            self.assertTrue(os.path.isfile(tokenizer_path))


class TestSafetensorsReaderAndGuards(unittest.TestCase):
    def test_safetensors_empty_paths_destructor_safety(self) -> None:
        unraisable_errors: list[object] = []
        original_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: unraisable_errors.append(args.exc_value)
        try:
            with self.assertRaises(ValueError):
                safetensors_reader.SafetensorsReader([])
            gc.collect()
        finally:
            sys.unraisablehook = original_hook
        self.assertEqual(unraisable_errors, [])

    def test_safetensors_sharded_index_lookup(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            tensors = build_tiny_hf_tensors(prefix="transformer.")
            tensor_keys = list(tensors)
            midpoint = len(tensor_keys) // 2
            shard_one = {key: tensors[key] for key in tensor_keys[:midpoint]}
            shard_two = {key: tensors[key] for key in tensor_keys[midpoint:]}

            write_safetensors_fixture(os.path.join(temp_dir, "shard_01.safetensors"), shard_one)
            write_safetensors_fixture(os.path.join(temp_dir, "shard_02.safetensors"), shard_two)

            weight_map = {key: "shard_01.safetensors" for key in shard_one}
            weight_map.update({key: "shard_02.safetensors" for key in shard_two})
            index_path = os.path.join(temp_dir, constants.SAFETENSORS_INDEX_FILE)
            with open(index_path, "w", encoding="utf-8") as file_handle:
                json.dump({"weight_map": weight_map}, file_handle)

            with safetensors_reader.SafetensorsReader.from_path(temp_dir) as reader:
                self.assertTrue(reader.has_key("transformer.wte.weight"))
                values, shape = reader.read_gpt2_tensor_f32("wte.weight")
                self.assertEqual(shape, (TINY_VOCAB_SIZE, TINY_CHANNELS))
                self.assertEqual(len(values), TINY_VOCAB_SIZE * TINY_CHANNELS)
                with self.assertRaises(KeyError):
                    reader.resolve_gpt2_key("missing.weight")

    def test_safetensors_rejects_shard_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            traversal_index_path = os.path.join(temp_dir, "traversal.index.json")
            with open(traversal_index_path, "w", encoding="utf-8") as file_handle:
                json.dump({"weight_map": {"wte.weight": "../../etc/passwd"}}, file_handle)
            with self.assertRaises(ValueError):
                safetensors_reader.SafetensorsReader.from_path(traversal_index_path)

    def test_safetensors_rejects_negative_shapes_and_truncated_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            negative_shape_path = os.path.join(temp_dir, "negative_shape.safetensors")
            bad_tensors = {"bad": ("F32", (-2, -3), floats_to_le_bytes([0.0] * 6))}
            write_safetensors_fixture(negative_shape_path, bad_tensors)
            with self.assertRaises(ValueError):
                safetensors_reader.SafetensorsReader.from_path(negative_shape_path)


class TestTokenizers(unittest.TestCase):
    def test_byte_tokenizer_roundtrip_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            byte_tokenizer = bpe_tokenizer.ByteTokenizer()
            encoded_ids = byte_tokenizer.encode("Hello GPT-2!")
            self.assertEqual(byte_tokenizer.decode(encoded_ids), "Hello GPT-2!")
            output_path = os.path.join(temp_dir, "byte_tokenizer.bin")
            byte_tokenizer.export_llmc(output_path)
            self.assertTrue(os.path.isfile(output_path))

    def test_gpt2_bpe_vocab_merges_roundtrip_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            write_tiny_gpt2_vocab(temp_dir)
            gpt2_tokenizer = bpe_tokenizer.GPT2BPETokenizer.from_dir(temp_dir)
            token_ids = gpt2_tokenizer.encode("hello world!")
            self.assertIn(258, token_ids)
            self.assertEqual(gpt2_tokenizer.decode(token_ids), "hello world!")
            output_path = os.path.join(temp_dir, "gpt2_tokenizer.bin")
            gpt2_tokenizer.export_llmc(output_path)
            self.assertTrue(os.path.isfile(output_path))

    def test_gpt2_bpe_tokenizer_json_loading(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            vocab_path, _ = write_tiny_gpt2_vocab(temp_dir)
            with open(vocab_path, "r", encoding="utf-8") as file_handle:
                vocab = json.load(file_handle)

            tok_json_dir = os.path.join(temp_dir, "tokenizer_json_bundle")
            os.makedirs(tok_json_dir)
            tokenizer_json_payload = {
                "model": {"vocab": vocab, "merges": ["h e"]},
                "added_tokens": [{"id": 259, "content": constants.GPT2_EOT_TOKEN_STR}],
            }
            tokenizer_json_path = os.path.join(tok_json_dir, constants.TOKENIZER_JSON_FILENAME)
            with open(tokenizer_json_path, "w", encoding="utf-8") as file_handle:
                json.dump(tokenizer_json_payload, file_handle)

            tok_json_tokenizer = bpe_tokenizer.GPT2BPETokenizer.from_dir(tok_json_dir)
            self.assertIn(256, tok_json_tokenizer.encode("he"))


class TestModelImportersAndHttpUtils(unittest.TestCase):
    def test_local_importer_safetensors_conv1d_bin_copy_and_linear(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            hf_source_dir = os.path.join(temp_dir, "hf_source")
            config_path = _write_tiny_hf_bundle(hf_source_dir)

            hf_import_dir = os.path.join(temp_dir, "hf_imported")
            bin_copy_dir = os.path.join(temp_dir, "bin_copied")
            linear_import_dir = os.path.join(temp_dir, "linear_imported")

            import_local_model.import_local_model(hf_source_dir, hf_import_dir)
            model_bin_path = os.path.join(hf_import_dir, constants.MODEL_BIN_FILENAME)
            model_config = llmc_format.read_llmc_model_header(model_bin_path)
            self.assertEqual(
                (
                    model_config.vocab_size,
                    model_config.padded_vocab_size,
                    model_config.num_layers,
                ),
                (TINY_VOCAB_SIZE, TINY_PADDED_VOCAB, TINY_NUM_LAYERS),
            )

            import_local_model.import_local_model(model_bin_path, bin_copy_dir)
            self.assertTrue(
                os.path.isfile(os.path.join(bin_copy_dir, constants.MODEL_BIN_FILENAME))
            )
            self.assertTrue(
                os.path.isfile(os.path.join(bin_copy_dir, constants.TOKENIZER_BIN_FILENAME))
            )

            linear_safetensors_path = os.path.join(temp_dir, "linear_weights.safetensors")
            write_safetensors_fixture(
                linear_safetensors_path, build_tiny_hf_tensors(conv1d=False)
            )
            import_local_model.import_local_model(
                linear_safetensors_path, linear_import_dir, config_path=config_path
            )
            self.assertTrue(
                os.path.isfile(os.path.join(linear_import_dir, constants.MODEL_BIN_FILENAME))
            )

    def test_pytorch_tensor_fallback_slices_shared_storage_views(self) -> None:
        shared_backing = [999.0, 1.5, -2.0, 3.25, 4.5, 888.0, 777.0]
        view_with_broken_numpy = _BrokenNumpyTensorView(
            shared_backing, offset=1, shape=(2, 2)
        )
        extracted_one = import_local_model._pytorch_tensor_to_float32_array(
            view_with_broken_numpy
        )
        self.assertEqual(list(extracted_one), [1.5, -2.0, 3.25, 4.5])

        view_without_numpy = _SharedStorageTensorView(
            shared_backing, offset=2, shape=(3,)
        )
        self.assertFalse(hasattr(view_without_numpy, "numpy"))
        extracted_two = import_local_model._pytorch_tensor_to_float32_array(view_without_numpy)
        self.assertEqual(list(extracted_two), [-2.0, 3.25, 4.5])

        with tempfile.TemporaryDirectory() as temp_dir:
            raw_tensors = build_tiny_hf_tensors(conv1d=True)
            state_dict: dict[str, _BrokenNumpyTensorView] = {}
            for name, (dtype, shape, raw_bytes) in raw_tensors.items():
                values = list(llmc_format.decode_tensor_to_float32_array(raw_bytes, dtype))
                padded_storage = [-999.0, -888.0] + values + [777.0, 666.0]
                state_dict[name] = _BrokenNumpyTensorView(padded_storage, offset=2, shape=shape)

            fake_torch = types.SimpleNamespace(
                float32="float32",
                load=lambda *_args, **_kwargs: {"state_dict": state_dict},
            )
            model_config = llmc_format.GPT2Config(
                max_seq_len=TINY_MAX_SEQ_LEN,
                vocab_size=TINY_VOCAB_SIZE,
                num_layers=TINY_NUM_LAYERS,
                num_heads=TINY_NUM_HEADS,
                channels=TINY_CHANNELS,
                padded_vocab_size=TINY_PADDED_VOCAB,
            )
            output_bin_path = os.path.join(temp_dir, constants.MODEL_BIN_FILENAME)
            with mock.patch.dict(sys.modules, {"torch": fake_torch}):
                import_local_model._import_pytorch_checkpoint(
                    "dummy.pt", model_config, output_bin_path, transpose_conv1d=None
                )
            parsed_header = llmc_format.read_llmc_model_header(output_bin_path)
            self.assertEqual(parsed_header, model_config)

    def test_imported_model_cli_inspect_and_generate(self) -> None:
        if not os.path.isfile(LLM_BIN_PATH):
            self.skipTest(f"Compiled C binary not present at '{LLM_BIN_PATH}'")

        with tempfile.TemporaryDirectory() as temp_dir:
            hf_source_dir = os.path.join(temp_dir, "hf_source")
            hf_import_dir = os.path.join(temp_dir, "hf_imported")
            _write_tiny_hf_bundle(hf_source_dir)
            import_local_model.import_local_model(hf_source_dir, hf_import_dir)

            model_bin_path = os.path.join(hf_import_dir, constants.MODEL_BIN_FILENAME)
            tokenizer_bin_path = os.path.join(hf_import_dir, constants.TOKENIZER_BIN_FILENAME)

            inspect_result = subprocess.run(
                [LLM_BIN_PATH, "inspect", model_bin_path],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("llm.c Weights (.bin)", inspect_result.stdout)

            generate_result = subprocess.run(
                [
                    LLM_BIN_PATH,
                    "generate",
                    "--model",
                    model_bin_path,
                    "--tokenizer",
                    tokenizer_bin_path,
                    "--prompt",
                    "hello",
                    "--max-tokens",
                    "6",
                    "--temperature",
                    "0.0",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("hello", generate_result.stdout)

    def test_http_download_url_and_redirect_security_guards(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(ValueError):
                http_utils.download_file("file:///etc/passwd", os.path.join(temp_dir, "local"))
            with self.assertRaises(ValueError):
                import_online_model.import_from_huggingface(
                    "../evil", os.path.join(temp_dir, "bad_repo")
                )
            unsafe_redirect = _FakeHTTPResponse(b"payload", final_url="ftp://evil.test/payload")
            with mock.patch.object(
                http_utils.urllib.request, "urlopen", return_value=unsafe_redirect
            ):
                with self.assertRaises(ValueError):
                    import_online_model.download_file(
                        "https://example.test/redirect", os.path.join(temp_dir, "redirected")
                    )

    def test_http_download_darwin_ssl_fallback_and_non_tty_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            dest_path = os.path.join(temp_dir, "downloaded.bin")
            fake_ca_bundle = os.path.join(temp_dir, "cert.pem")
            with open(fake_ca_bundle, "w", encoding="utf-8") as file_handle:
                file_handle.write("placeholder")

            empty_verify_paths = ssl.DefaultVerifyPaths(None, None, None, None, None, None)
            sentinel_context = mock.MagicMock(spec=ssl.SSLContext)
            captured_contexts: list[object] = []

            def fake_urlopen(
                _req: object,
                timeout: int = MOCK_HTTP_TIMEOUT_SEC,
                context: object = None,
            ) -> _FakeHTTPResponse:
                self.assertEqual(timeout, constants.HTTP_TIMEOUT_SEC)
                captured_contexts.append(context)
                return _FakeHTTPResponse(b"hello world" * 32)

            fake_stdout = _FakeNonTTYStream()
            with (
                mock.patch.object(http_utils.sys, "platform", "darwin"),
                mock.patch.object(http_utils, "DARWIN_SYSTEM_CA_BUNDLE", fake_ca_bundle),
                mock.patch.object(
                    http_utils.ssl, "get_default_verify_paths", return_value=empty_verify_paths
                ),
                mock.patch.object(
                    http_utils.ssl, "create_default_context", return_value=sentinel_context
                ) as create_ctx_mock,
                mock.patch.object(http_utils.urllib.request, "urlopen", side_effect=fake_urlopen),
                mock.patch.object(http_utils.sys, "stdout", fake_stdout),
            ):
                ok = http_utils.download_file("https://example.test/weights.bin", dest_path)

            self.assertTrue(ok)
            create_ctx_mock.assert_called_once_with(cafile=fake_ca_bundle)
            self.assertEqual(captured_contexts, [sentinel_context])
            stdout_log = fake_stdout.getvalue()
            self.assertNotIn("\r", stdout_log)
            self.assertIn("[DONE]", stdout_log)

    def test_http_download_darwin_retries_with_system_ca_on_ssl_verify_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            dest_path = os.path.join(temp_dir, "retried.bin")
            fake_ca_bundle = os.path.join(temp_dir, "cert.pem")
            with open(fake_ca_bundle, "w", encoding="utf-8") as file_handle:
                file_handle.write("placeholder")

            existing_verify_paths = ssl.DefaultVerifyPaths(
                fake_ca_bundle, None, None, None, None, None
            )
            sentinel_context = mock.MagicMock(spec=ssl.SSLContext)
            call_contexts: list[object] = []

            def flaky_ssl_urlopen(
                _req: object,
                timeout: int = MOCK_HTTP_TIMEOUT_SEC,
                context: object = None,
            ) -> _FakeHTTPResponse:
                _ = timeout
                call_contexts.append(context)
                if context is None:
                    cert_err = ssl.SSLCertVerificationError("unable to get local issuer cert")
                    raise http_utils.urllib.error.URLError(cert_err)
                return _FakeHTTPResponse(b"verified-payload")

            with (
                mock.patch.object(http_utils.sys, "platform", "darwin"),
                mock.patch.object(http_utils, "DARWIN_SYSTEM_CA_BUNDLE", fake_ca_bundle),
                mock.patch.object(
                    http_utils.ssl, "get_default_verify_paths", return_value=existing_verify_paths
                ),
                mock.patch.object(
                    http_utils.ssl, "create_default_context", return_value=sentinel_context
                ),
                mock.patch.object(
                    http_utils.urllib.request, "urlopen", side_effect=flaky_ssl_urlopen
                ),
            ):
                ok = http_utils.download_file("https://example.test/retry.bin", dest_path)

            self.assertTrue(ok)
            self.assertEqual(call_contexts, [None, sentinel_context])

    def test_online_importer_huggingface_cache_and_direct_url(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            hf_source_dir = os.path.join(temp_dir, "hf_source")
            hf_import_dir = os.path.join(temp_dir, "hf_imported")
            _write_tiny_hf_bundle(hf_source_dir)
            import_local_model.import_local_model(hf_source_dir, hf_import_dir)

            artifact_names = (
                constants.CONFIG_JSON_FILENAME,
                constants.VOCAB_JSON_FILENAME,
                constants.MERGES_TXT_FILENAME,
                constants.SAFETENSORS_SINGLE_FILE,
            )
            served_files: dict[str, bytes] = {}
            for filename in artifact_names:
                with open(os.path.join(hf_source_dir, filename), "rb") as file_handle:
                    served_files[filename] = file_handle.read()
            model_bin_path = os.path.join(hf_import_dir, constants.MODEL_BIN_FILENAME)
            with open(model_bin_path, "rb") as file_handle:
                served_files["direct.bin"] = file_handle.read()

            def fake_urlopen(
                request: Any,
                timeout: int = MOCK_HTTP_TIMEOUT_SEC,
                context: object = None,
            ) -> _FakeHTTPResponse:
                _ = (timeout, context)
                url = request.full_url if hasattr(request, "full_url") else str(request)
                requested_name = url.rsplit("/", 1)[-1]
                if requested_name not in served_files:
                    raise http_utils.urllib.error.HTTPError(
                        url, 404, "Not Found", {}, None  # type: ignore[arg-type]
                    )
                return _FakeHTTPResponse(served_files[requested_name])

            online_out_dir = os.path.join(temp_dir, "online_imported")
            direct_out_dir = os.path.join(temp_dir, "direct_imported")
            with mock.patch.object(
                http_utils.urllib.request, "urlopen", side_effect=fake_urlopen
            ):
                import_online_model.import_from_huggingface("gpt2", online_out_dir)
                import_online_model.import_from_huggingface("gpt2", online_out_dir)
                import_online_model.import_from_direct_url(
                    "https://example.test/direct.bin", direct_out_dir
                )

            self.assertTrue(
                os.path.isfile(os.path.join(online_out_dir, constants.MODEL_BIN_FILENAME))
            )
            self.assertTrue(
                os.path.isfile(os.path.join(direct_out_dir, constants.MODEL_BIN_FILENAME))
            )


class TestDatasetPreparationAndLiveStopResume(unittest.TestCase):
    def test_prepare_dataset_programmatic_and_cli_validation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            byte_data_dir = os.path.join(temp_dir, "byte_shards")
            num_train, num_val = prepare_dataset.prepare_dataset(
                input_path=SAMPLE_TEXT_PATH,
                out_dir=byte_data_dir,
                tokenizer_kind="byte",
            )
            self.assertGreater(num_train, 0)
            self.assertGreater(num_val, 0)

            vocab_dir = os.path.join(temp_dir, "bpe_vocab")
            gpt2_data_dir = os.path.join(temp_dir, "gpt2_shards")
            write_tiny_gpt2_vocab(vocab_dir)
            bpe_train, bpe_val = prepare_dataset.prepare_dataset(
                input_path=SAMPLE_TEXT_PATH,
                out_dir=gpt2_data_dir,
                tokenizer_kind="gpt2",
                vocab_dir=vocab_dir,
            )
            self.assertGreater(bpe_train, 0)
            self.assertGreater(bpe_val, 0)

            with self.assertRaises(ValueError):
                prepare_dataset.prepare_dataset(
                    input_path=SAMPLE_TEXT_PATH,
                    out_dir=byte_data_dir,
                    val_ratio=1.5,
                )

            prep_script = os.path.join(TOOLS_DIR, "prepare_dataset.py")
            invalid_ratio_result = subprocess.run(
                [
                    sys.executable,
                    prep_script,
                    "--input",
                    SAMPLE_TEXT_PATH,
                    "--out-dir",
                    byte_data_dir,
                    "--val-ratio",
                    "1.5",
                ],
                capture_output=True,
            )
            self.assertNotEqual(invalid_ratio_result.returncode, 0)

    def test_live_cli_sigint_graceful_stop_and_resume(self) -> None:
        if not os.path.isfile(LLM_BIN_PATH):
            self.skipTest(f"Compiled C binary not present at '{LLM_BIN_PATH}'")

        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = os.path.join(temp_dir, "byte_data")
            checkpoint_path = os.path.join(temp_dir, "resume.ckpt")
            export_path = os.path.join(temp_dir, "export.bin")
            prepare_dataset.prepare_dataset(SAMPLE_TEXT_PATH, data_dir, tokenizer_kind="byte")

            train_data_path = os.path.join(data_dir, constants.TRAIN_BIN_FILENAME)
            val_data_path = os.path.join(data_dir, constants.VAL_BIN_FILENAME)
            tokenizer_path = os.path.join(data_dir, constants.TOKENIZER_BIN_FILENAME)

            train_process = subprocess.Popen(
                [
                    LLM_BIN_PATH,
                    "train",
                    "--init-scratch",
                    "--layers",
                    "2",
                    "--heads",
                    "2",
                    "--channels",
                    "32",
                    "--vocab-size",
                    "256",
                    "--max-seq-len",
                    "64",
                    "--train-data",
                    train_data_path,
                    "--val-data",
                    val_data_path,
                    "--tokenizer",
                    tokenizer_path,
                    "-B",
                    "2",
                    "-T",
                    "32",
                    "--steps",
                    "0",
                    "--save-every",
                    "1000",
                    "--checkpoint",
                    checkpoint_path,
                    "--export",
                    export_path,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            seen_lines: list[str] = []
            if train_process.stdout is None:
                self.fail("Expected stdout pipe on training subprocess")
            for line in train_process.stdout:
                seen_lines.append(line)
                if re.search(r"\bstep\s+3\b", line):
                    train_process.send_signal(signal.SIGINT)
                    break

            remaining_stdout, stderr_output = train_process.communicate(
                timeout=SUBPROCESS_TIMEOUT_SEC
            )
            self.assertEqual(train_process.returncode, 0, msg=stderr_output)
            self.assertIn("Gracefully stopped", "".join(seen_lines) + remaining_stdout)
            self.assertTrue(os.path.isfile(checkpoint_path))
            self.assertTrue(os.path.isfile(export_path))

            resumed_result = subprocess.run(
                [
                    LLM_BIN_PATH,
                    "train",
                    "--resume",
                    checkpoint_path,
                    "--train-data",
                    train_data_path,
                    "-B",
                    "2",
                    "-T",
                    "32",
                    "--steps",
                    "10",
                    "--checkpoint",
                    checkpoint_path,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Restored step=", resumed_result.stdout)
            self.assertIn("Completed training at step 10", resumed_result.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
