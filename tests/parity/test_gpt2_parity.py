#!/usr/bin/env python3
"""Independent FP64 OpenAI/HF GPT-2 numerical parity check (full forward, KV cache, pure-C BPE)."""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import tempfile
import unittest
from typing import Sequence

TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from py_test_helpers import (
    PARITY_BIN_PATH,
    floats_to_le_bytes,
    write_safetensors_fixture,
    write_tiny_gpt2_vocab,
)

from bpe_tokenizer import GPT2BPETokenizer
from constants import (
    CONFIG_JSON_FILENAME,
    GPT2_BLOCK_TENSOR_SPECS,
    MLP_EXPANSION,
    MODEL_BIN_FILENAME,
    QKV_FACTOR,
    SAFETENSORS_SINGLE_FILE,
    TOKENIZER_BIN_FILENAME,
)
from import_local_model import import_local_model
from llmc_format import decode_tensor_to_float32_array

LAYERNORM_EPS = 1e-5
GELU_CUBIC_COEFF = 0.044715
GELU_HALF_SCALE = 0.5
PARITY_SEED = 2026
PARITY_ATOL = 1e-5

PARITY_VOCAB_SIZE = 261
PARITY_NUM_LAYERS = 2
PARITY_NUM_HEADS = 2
PARITY_CHANNELS = 16
PARITY_MAX_SEQ_LEN = 16

WTE_INIT_STD = 0.15
WPE_INIT_STD = 0.08
MATRIX_INIT_STD = 0.10
VECTOR_INIT_STD = 0.05
PARITY_PROMPT = "hello world! it's 42"
PARITY_TOKEN_SEQUENCE = (10, 258, 111, 259, 33, 65, 72)


def reference_layernorm(
    inputs: Sequence[float],
    weight: Sequence[float],
    bias: Sequence[float],
    eps: float = LAYERNORM_EPS,
) -> list[float]:
    mean = sum(inputs) / len(inputs)
    variance = sum((val - mean) ** 2 for val in inputs) / len(inputs)
    inv_std = 1.0 / math.sqrt(variance + eps)
    return [
        ((val - mean) * inv_std) * gamma + beta
        for val, gamma, beta in zip(inputs, weight, bias)
    ]


def reference_conv1d(
    inputs: Sequence[float],
    weights_in_out: Sequence[float],
    bias: Sequence[float],
    in_dim: int,
    out_dim: int,
) -> list[float]:
    outputs: list[float] = []
    for out_idx in range(out_dim):
        dot = sum(
            inputs[in_idx] * weights_in_out[in_idx * out_dim + out_idx]
            for in_idx in range(in_dim)
        )
        outputs.append(bias[out_idx] + dot)
    return outputs


def reference_gelu(value: float) -> float:
    cubic = value + GELU_CUBIC_COEFF * (value**3)
    return GELU_HALF_SCALE * value * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * cubic))


def reference_causal_attention(
    qkv_sequence: Sequence[Sequence[float]],
    num_heads: int,
    channels: int,
) -> list[list[float]]:
    seq_len = len(qkv_sequence)
    head_dim = channels // num_heads
    scale = 1.0 / math.sqrt(head_dim)
    key_base = channels
    val_base = 2 * channels

    attn_output = [[0.0] * channels for _ in range(seq_len)]
    for query_pos in range(seq_len):
        for head_idx in range(num_heads):
            head_start = head_idx * head_dim
            head_end = head_start + head_dim
            query_vec = qkv_sequence[query_pos][head_start:head_end]

            scores = [
                sum(
                    q_val * k_val
                    for q_val, k_val in zip(
                        query_vec,
                        qkv_sequence[key_pos][key_base + head_start : key_base + head_end],
                    )
                )
                * scale
                for key_pos in range(query_pos + 1)
            ]
            max_score = max(scores)
            unnorm_weights = [math.exp(score - max_score) for score in scores]
            weight_sum = sum(unnorm_weights)

            for dim_idx in range(head_dim):
                attn_output[query_pos][head_start + dim_idx] = sum(
                    (unnorm_weights[key_pos] / weight_sum)
                    * qkv_sequence[key_pos][val_base + head_start + dim_idx]
                    for key_pos in range(query_pos + 1)
                )
    return attn_output


def reference_mlp_block(
    normed_inputs: Sequence[float],
    params: dict[str, list[float]],
    layer_idx: int,
    channels: int,
) -> list[float]:
    mlp_width = MLP_EXPANSION * channels
    fc_hidden = reference_conv1d(
        normed_inputs,
        params[f"h.{layer_idx}.mlp.c_fc.weight"],
        params[f"h.{layer_idx}.mlp.c_fc.bias"],
        channels,
        mlp_width,
    )
    activated = [reference_gelu(val) for val in fc_hidden]
    return reference_conv1d(
        activated,
        params[f"h.{layer_idx}.mlp.c_proj.weight"],
        params[f"h.{layer_idx}.mlp.c_proj.bias"],
        mlp_width,
        channels,
    )


def reference_final_logits_and_loss(
    hidden_sequence: Sequence[Sequence[float]],
    targets: Sequence[int],
    params: dict[str, list[float]],
    vocab_size: int,
    channels: int,
) -> tuple[list[list[float]], float]:
    logits: list[list[float]] = []
    step_losses: list[float] = []
    token_embeddings = params["wte.weight"]

    for step_idx, hidden_vec in enumerate(hidden_sequence):
        normed = reference_layernorm(hidden_vec, params["ln_f.weight"], params["ln_f.bias"])
        logit_row = [
            sum(
                normed[chan_idx] * token_embeddings[vocab_idx * channels + chan_idx]
                for chan_idx in range(channels)
            )
            for vocab_idx in range(vocab_size)
        ]
        logits.append(logit_row)

        max_logit = max(logit_row)
        exp_logits = [math.exp(val - max_logit) for val in logit_row]
        target_id = targets[step_idx]
        step_losses.append(-math.log(exp_logits[target_id] / sum(exp_logits)))

    return logits, sum(step_losses) / len(hidden_sequence)


def reference_gpt2_forward_fp64(
    input_tokens: Sequence[int],
    target_tokens: Sequence[int],
    params: dict[str, list[float]],
    vocab_size: int,
    num_layers: int,
    num_heads: int,
    channels: int,
) -> tuple[list[list[float]], float]:
    seq_len = len(input_tokens)
    qkv_width = QKV_FACTOR * channels
    wte = params["wte.weight"]
    wpe = params["wpe.weight"]

    hidden = [
        [
            wte[input_tokens[pos] * channels + chan_idx] + wpe[pos * channels + chan_idx]
            for chan_idx in range(channels)
        ]
        for pos in range(seq_len)
    ]

    for layer_idx in range(num_layers):
        qkv_sequence = [
            reference_conv1d(
                reference_layernorm(
                    hidden[pos],
                    params[f"h.{layer_idx}.ln_1.weight"],
                    params[f"h.{layer_idx}.ln_1.bias"],
                ),
                params[f"h.{layer_idx}.attn.c_attn.weight"],
                params[f"h.{layer_idx}.attn.c_attn.bias"],
                channels,
                qkv_width,
            )
            for pos in range(seq_len)
        ]
        attn_output = reference_causal_attention(qkv_sequence, num_heads, channels)

        for pos in range(seq_len):
            attn_proj = reference_conv1d(
                attn_output[pos],
                params[f"h.{layer_idx}.attn.c_proj.weight"],
                params[f"h.{layer_idx}.attn.c_proj.bias"],
                channels,
                channels,
            )
            hidden[pos] = [
                hidden[pos][chan_idx] + attn_proj[chan_idx] for chan_idx in range(channels)
            ]

            mlp_norm = reference_layernorm(
                hidden[pos],
                params[f"h.{layer_idx}.ln_2.weight"],
                params[f"h.{layer_idx}.ln_2.bias"],
            )
            mlp_proj = reference_mlp_block(mlp_norm, params, layer_idx, channels)
            hidden[pos] = [
                hidden[pos][chan_idx] + mlp_proj[chan_idx] for chan_idx in range(channels)
            ]

    return reference_final_logits_and_loss(hidden, target_tokens, params, vocab_size, channels)


def _build_synthetic_parity_weights() -> tuple[
    dict[str, list[float]],
    dict[str, tuple[str, tuple[int, ...], bytes]],
]:
    rng = random.Random(PARITY_SEED)

    def random_gaussian_vec(count: int, std: float) -> list[float]:
        return [rng.gauss(0.0, std) for _ in range(count)]

    params: dict[str, list[float]] = {
        "wte.weight": random_gaussian_vec(PARITY_VOCAB_SIZE * PARITY_CHANNELS, WTE_INIT_STD),
        "wpe.weight": random_gaussian_vec(PARITY_MAX_SEQ_LEN * PARITY_CHANNELS, WPE_INIT_STD),
        "ln_f.weight": [1.0 + rng.gauss(0.0, VECTOR_INIT_STD) for _ in range(PARITY_CHANNELS)],
        "ln_f.bias": random_gaussian_vec(PARITY_CHANNELS, VECTOR_INIT_STD),
    }
    safetensors_dict: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        "transformer.wte.weight": (
            "F32",
            (PARITY_VOCAB_SIZE, PARITY_CHANNELS),
            floats_to_le_bytes(params["wte.weight"]),
        ),
        "transformer.wpe.weight": (
            "F32",
            (PARITY_MAX_SEQ_LEN, PARITY_CHANNELS),
            floats_to_le_bytes(params["wpe.weight"]),
        ),
        "transformer.ln_f.weight": (
            "F32",
            (PARITY_CHANNELS,),
            floats_to_le_bytes(params["ln_f.weight"]),
        ),
        "transformer.ln_f.bias": (
            "F32",
            (PARITY_CHANNELS,),
            floats_to_le_bytes(params["ln_f.bias"]),
        ),
    }

    for layer_idx in range(PARITY_NUM_LAYERS):
        for spec in GPT2_BLOCK_TENSOR_SPECS:
            shape = spec.conv1d_shape(PARITY_CHANNELS)
            element_count = math.prod(shape)
            if spec.is_norm_weight:
                values = [1.0 + rng.gauss(0.0, VECTOR_INIT_STD) for _ in range(element_count)]
            else:
                std = MATRIX_INIT_STD if spec.is_linear else VECTOR_INIT_STD
                values = random_gaussian_vec(element_count, std)

            param_key = f"h.{layer_idx}.{spec.suffix}"
            params[param_key] = values
            safetensors_dict[f"transformer.{param_key}"] = (
                "F32",
                shape,
                floats_to_le_bytes(values),
            )

    return params, safetensors_dict


class TestGPT2NumericalParity(unittest.TestCase):
    python_bpe_ids: list[int]
    c_bpe_ids: list[int] | None
    ref_loss: float
    c_loss: float | None
    ref_logits: list[list[float]]
    c_full_logits: list[float]
    c_kv_logits: list[float]

    @classmethod
    def setUpClass(cls) -> None:
        if not os.path.isfile(PARITY_BIN_PATH):
            raise unittest.SkipTest(f"Compiled parity runner not found at '{PARITY_BIN_PATH}'")

        print("=== test_gpt2_parity: Independent FP64 OpenAI/HF GPT-2 Cross-Check ===")
        params, safetensors_dict = _build_synthetic_parity_weights()
        input_tokens = list(PARITY_TOKEN_SEQUENCE[:-1])
        target_tokens = list(PARITY_TOKEN_SEQUENCE[1:])
        cls.ref_logits, cls.ref_loss = reference_gpt2_forward_fp64(
            input_tokens,
            target_tokens,
            params,
            PARITY_VOCAB_SIZE,
            PARITY_NUM_LAYERS,
            PARITY_NUM_HEADS,
            PARITY_CHANNELS,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            hf_dir = os.path.join(temp_dir, "hf_fixture")
            llmc_dir = os.path.join(temp_dir, "llmc_imported")
            os.makedirs(hf_dir)

            config_payload = {
                "model_type": "gpt2",
                "vocab_size": PARITY_VOCAB_SIZE,
                "n_positions": PARITY_MAX_SEQ_LEN,
                "n_layer": PARITY_NUM_LAYERS,
                "n_head": PARITY_NUM_HEADS,
                "n_embd": PARITY_CHANNELS,
            }
            config_path = os.path.join(hf_dir, CONFIG_JSON_FILENAME)
            with open(config_path, "w", encoding="utf-8") as file_handle:
                json.dump(config_payload, file_handle)

            _, merges_path = write_tiny_gpt2_vocab(hf_dir, include_world_merges=True)
            safetensors_path = os.path.join(hf_dir, SAFETENSORS_SINGLE_FILE)
            write_safetensors_fixture(safetensors_path, safetensors_dict)
            import_local_model(hf_dir, llmc_dir)

            cls.python_bpe_ids = GPT2BPETokenizer.from_dir(hf_dir).encode(PARITY_PROMPT)
            logits_bin_path = os.path.join(temp_dir, "c_logits.bin")
            command = [
                PARITY_BIN_PATH,
                os.path.join(llmc_dir, MODEL_BIN_FILENAME),
                os.path.join(llmc_dir, TOKENIZER_BIN_FILENAME),
                merges_path,
                PARITY_PROMPT,
                logits_bin_path,
            ] + [str(token_id) for token_id in PARITY_TOKEN_SEQUENCE]
            runner_result = subprocess.run(command, capture_output=True, text=True, check=True)

            cls.c_bpe_ids = None
            cls.c_loss = None
            for line in runner_result.stdout.splitlines():
                if line.startswith("BPE_TOKENS"):
                    cls.c_bpe_ids = [int(piece) for piece in line.split()[1:]]
                elif line.startswith("LOSS"):
                    cls.c_loss = float(line.split()[1])

            with open(logits_bin_path, "rb") as file_handle:
                raw_logits = file_handle.read()
            decoded_logits = list(decode_tensor_to_float32_array(raw_logits, "F32"))

            logit_slice_len = len(input_tokens) * PARITY_VOCAB_SIZE
            cls.c_full_logits = decoded_logits[:logit_slice_len]
            cls.c_kv_logits = decoded_logits[logit_slice_len:]

    def test_pure_c_bpe_matches_python_bpe_exact(self) -> None:
        self.assertIsNotNone(self.c_bpe_ids)
        self.assertEqual(self.c_bpe_ids, self.python_bpe_ids)

    def test_c_forward_cross_entropy_loss_matches_fp64_reference(self) -> None:
        if self.c_loss is None:
            self.fail("Expected LOSS line in gpt2_parity_runner output")
        loss_error = abs(self.c_loss - self.ref_loss)
        self.assertLess(loss_error, PARITY_ATOL)

    def test_c_full_forward_logits_match_fp64_reference(self) -> None:
        seq_len = len(self.ref_logits)
        max_full_error = max(
            abs(
                self.c_full_logits[pos * PARITY_VOCAB_SIZE + vocab_idx]
                - self.ref_logits[pos][vocab_idx]
            )
            for pos in range(seq_len)
            for vocab_idx in range(PARITY_VOCAB_SIZE)
        )
        self.assertLess(max_full_error, PARITY_ATOL)

    def test_c_kv_cached_decode_logits_match_fp64_reference(self) -> None:
        seq_len = len(self.ref_logits)
        max_kv_error = max(
            abs(
                self.c_kv_logits[pos * PARITY_VOCAB_SIZE + vocab_idx]
                - self.ref_logits[pos][vocab_idx]
            )
            for pos in range(seq_len)
            for vocab_idx in range(PARITY_VOCAB_SIZE)
        )
        self.assertLess(max_kv_error, PARITY_ATOL)


if __name__ == "__main__":
    unittest.main(verbosity=2)
