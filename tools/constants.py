"""
Central Constants for Python Model Import & Dataset Preparation Tools.

Mirrors include/constants.h so binary magic numbers, versions, alignments,
network settings, and defaults are never hardcoded across scripts.
"""

from __future__ import annotations

from typing import Dict, Tuple

# Binary protocol signatures (matching include/constants.h)
HEADER_INTS = 256
INT32_BYTES = 4
UINT16_MAX = 65535
MAX_TOKEN_BYTES = 255
QKV_FACTOR = 3
MLP_EXPANSION = 4

# Model header field indices (matching include/constants.h)
HDR_MAGIC = 0
HDR_VERSION = 1
HDR_MAX_SEQ_LEN = 2
HDR_VOCAB_SIZE = 3
HDR_NUM_LAYERS = 4
HDR_NUM_HEADS = 5
HDR_CHANNELS = 6
HDR_PADDED_VOCAB = 7

# Supported tensor element sizes in bytes
DTYPE_ITEMSIZE = {"F32": 4, "F16": 2, "BF16": 2}
HTTP_OPTIONAL_MISSING_CODES = (404, 403)
SAFETENSORS_HEADER_LEN_BYTES = 8

LLMC_MODEL_MAGIC = 20240326
LLMC_MODEL_VERSION_V1 = 1
LLMC_MODEL_VERSION = 3

LLMC_TOKENIZER_MAGIC = 20240328
LLMC_TOKENIZER_VERSION = 2

LLMC_DATA_MAGIC = 20240520
LLMC_DATA_VERSION = 1

# GPT-2 defaults & alignments
DEFAULT_VOCAB_ALIGN = 128
DEFAULT_MAX_SEQ_LEN = 1024
GPT2_EOT_TOKEN_STR = "<|endoftext|>"
GPT2_DEFAULT_EOT_ID = 50256
BYTE_VOCAB_SIZE = 256
BYTE_EOT_TOKEN = 0

# Units & HTTP settings
BYTES_PER_MB = 1024 * 1024
DOWNLOAD_CHUNK_BYTES = 256 * 1024
HTTP_TIMEOUT_SEC = 60
HTTP_USER_AGENT = "modular-llm-c/1.0"
HF_BASE_URL_TEMPLATE = "https://huggingface.co/{repo}/resolve/{revision}"

# Dataset preparation defaults
DEFAULT_VAL_RATIO = 0.1
MIN_DATASET_CHARS = 64
MIN_DATASET_TOKENS = 32
MIN_SPLIT_TOKENS = 16
TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)

# HuggingFace model aliases & tensor key prefix conventions
HF_ALIASES: Dict[str, str] = {
    "gpt2":        "openai-community/gpt2",
    "gpt2-small":  "openai-community/gpt2",
    "gpt2-124m":   "openai-community/gpt2",
    "gpt2-medium": "openai-community/gpt2-medium",
    "gpt2-large":  "openai-community/gpt2-large",
    "gpt2-xl":     "openai-community/gpt2-xl",
    "distilgpt2":  "distilbert/distilgpt2",
}

GPT2_KEY_PREFIXES: Tuple[str, ...] = ("", "transformer.", "model.", "_orig_mod.transformer.")
PYTORCH_CHECKPOINT_NAMES: Tuple[str, ...] = (
    "pytorch_model.bin", "model.pt", "model.pth", "checkpoint.pt"
)
SAFETENSORS_SINGLE_FILE = "model.safetensors"
SAFETENSORS_INDEX_FILE = "model.safetensors.index.json"
