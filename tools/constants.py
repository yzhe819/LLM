"""Central constants for GPT-2 model import and dataset preparation (mirrors constants.h)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

# Binary format layout and IEEE-754 float32 / BF16 byte lanes
HEADER_INTS = 256
INT32_BYTES = 4
FLOAT32_BYTES = 4
BF16_BYTES = 2
BF16_RAW_LOW_BYTE = 0
BF16_RAW_HIGH_BYTE = 1
BF16_F32_LOW_BYTE = 2
BF16_F32_HIGH_BYTE = 3
UINT16_MAX = 65535
MAX_TOKEN_BYTES = 255

# Binary struct format specifiers and atomic temporary file suffixes
STRUCT_FMT_INT32 = "i"
STRUCT_FMT_UINT32 = "I"
STRUCT_LE_UINT8 = "<B"
STRUCT_LE_UINT64 = "<Q"
TEMP_FILE_SUFFIX = ".tmp"
TEMP_DOWNLOAD_SUFFIX = ".part"

# Transformer architectural multipliers
QKV_FACTOR = 3
MLP_EXPANSION = 4
FINAL_LAYERNORM_PARAM_GROUPS = 2


@dataclass(frozen=True)
class BlockTensorSpec:
    """Metadata for one per-layer GPT-2 parameter tensor in llm.c v3 layout order."""

    suffix: str
    out_multiplier: int
    in_multiplier: Optional[int] = None

    @property
    def is_linear(self) -> bool:
        return self.in_multiplier is not None

    @property
    def is_norm_weight(self) -> bool:
        return self.suffix.endswith(".weight") and not self.is_linear

    def linear_shape(self, channels: int) -> tuple[int, ...]:
        """Return PyTorch Linear / llm.c shape: (out_dim, in_dim) or (dim,)."""
        out_dim = self.out_multiplier * channels
        if self.in_multiplier is None:
            return (out_dim,)
        return (out_dim, self.in_multiplier * channels)

    def conv1d_shape(self, channels: int) -> tuple[int, ...]:
        """Return HuggingFace Conv1D shape: (in_dim, out_dim) or (dim,)."""
        out_dim = self.out_multiplier * channels
        if self.in_multiplier is None:
            return (out_dim,)
        return (self.in_multiplier * channels, out_dim)


# Canonical 12-tensor per-layer order matching ParameterTensors in include/model.h
GPT2_BLOCK_TENSOR_SPECS: tuple[BlockTensorSpec, ...] = (
    BlockTensorSpec("ln_1.weight", out_multiplier=1),
    BlockTensorSpec("ln_1.bias", out_multiplier=1),
    BlockTensorSpec("attn.c_attn.weight", out_multiplier=QKV_FACTOR, in_multiplier=1),
    BlockTensorSpec("attn.c_attn.bias", out_multiplier=QKV_FACTOR),
    BlockTensorSpec("attn.c_proj.weight", out_multiplier=1, in_multiplier=1),
    BlockTensorSpec("attn.c_proj.bias", out_multiplier=1),
    BlockTensorSpec("ln_2.weight", out_multiplier=1),
    BlockTensorSpec("ln_2.bias", out_multiplier=1),
    BlockTensorSpec("mlp.c_fc.weight", out_multiplier=MLP_EXPANSION, in_multiplier=1),
    BlockTensorSpec("mlp.c_fc.bias", out_multiplier=MLP_EXPANSION),
    BlockTensorSpec("mlp.c_proj.weight", out_multiplier=1, in_multiplier=MLP_EXPANSION),
    BlockTensorSpec("mlp.c_proj.bias", out_multiplier=1),
)

# Header integer slot indices (256 x int32, mirroring include/constants.h)
HEADER_SLOT_MAGIC = 0
HEADER_SLOT_VERSION = 1
HEADER_SLOT_MAX_SEQ_LEN = 2
HEADER_SLOT_VOCAB_SIZE = 3
HEADER_SLOT_NUM_LAYERS = 4
HEADER_SLOT_NUM_HEADS = 5
HEADER_SLOT_CHANNELS = 6
HEADER_SLOT_PADDED_VOCAB = 7
HEADER_SLOT_CKPT_STEP = 8
HEADER_SLOT_CKPT_HAS_OPT = 9
HEADER_SLOT_DATA_NUM_TOKENS = 2
HEADER_SLOT_TOK_VOCAB_SIZE = 2
HEADER_SLOT_TOK_EOT_TOKEN = 3

# Safetensors binary layout and safety limits
DTYPE_ITEMSIZE = {
    "F32": FLOAT32_BYTES,
    "F16": 2,
    "BF16": BF16_BYTES,
}
SAFETENSORS_HEADER_LEN_BYTES = 8
BYTES_PER_MB = 1024 * 1024
MAX_SAFETENSORS_HEADER_BYTES = 100 * BYTES_PER_MB
SAFETENSORS_METADATA_KEY = "__metadata__"
MAX_PREVIEW_KEYS = 8

# karpathy/llm.c magic numbers and format versions
LLMC_MODEL_MAGIC = 20240326
LLMC_MODEL_VERSION_V1 = 1
LLMC_MODEL_VERSION = 3

LLMC_TOKENIZER_MAGIC = 20240328
LLMC_TOKENIZER_VERSION = 2

LLMC_DATA_MAGIC = 20240520
LLMC_DATA_VERSION = 1

# GPT-2 and BPE tokenizer defaults
DEFAULT_VOCAB_ALIGN = 128
DEFAULT_MAX_SEQ_LEN = 1024
GPT2_EOT_TOKEN_STR = "<|endoftext|>"
GPT2_DEFAULT_EOT_ID = 50256
BYTE_VOCAB_SIZE = 256
BYTE_EOT_TOKEN = 0
BPE_MERGE_PAIR_LEN = 2

# Printable ASCII and Latin-1 byte ranges for OpenAI's byte-to-unicode table
PRINTABLE_ASCII_START = ord("!")
PRINTABLE_ASCII_END = ord("~")
PRINTABLE_LATIN1_BLOCK1_START = ord("¡")
PRINTABLE_LATIN1_BLOCK1_END = ord("¬")
PRINTABLE_LATIN1_BLOCK2_START = ord("®")
PRINTABLE_LATIN1_BLOCK2_END = ord("ÿ")

# Network download settings
DOWNLOAD_CHUNK_BYTES = 256 * 1024
HTTP_TIMEOUT_SEC = 60
HTTP_USER_AGENT = "modular-llm-c/1.0"
HTTP_OPTIONAL_MISSING_CODES = (404, 403)
ALLOWED_URL_SCHEMES = ("http", "https")
HF_BASE_URL_TEMPLATE = "https://huggingface.co/{repo}/resolve/{revision}"
DEFAULT_HF_REVISION = "main"
DARWIN_SYSTEM_CA_BUNDLE = "/etc/ssl/cert.pem"
PERCENT_SCALE = 100.0

# Dataset preparation settings
DEFAULT_VAL_RATIO = 0.1
MIN_DATASET_CHARS = 64
MIN_DATASET_TOKENS = 32
MIN_SPLIT_TOKENS = 16
TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)

# Standard artifact filenames and directory names
MODEL_BIN_FILENAME = "model.bin"
TOKENIZER_BIN_FILENAME = "tokenizer.bin"
CONFIG_JSON_FILENAME = "config.json"
VOCAB_JSON_FILENAME = "vocab.json"
MERGES_TXT_FILENAME = "merges.txt"
TOKENIZER_JSON_FILENAME = "tokenizer.json"
TRAIN_BIN_FILENAME = "train.bin"
VAL_BIN_FILENAME = "val.bin"
TINY_SHAKESPEARE_FILENAME = "tiny_shakespeare.txt"
LLMC_BIN_EXTENSION = ".bin"
SAFETENSORS_EXTENSION = ".safetensors"
SAFETENSORS_INDEX_SUFFIX = ".index.json"
SAFETENSORS_SINGLE_FILE = "model.safetensors"
SAFETENSORS_INDEX_FILE = "model.safetensors.index.json"

HF_RAW_SUBDIR = "raw"
MODELS_ROOT_DIR = "models"
DEFAULT_LOCAL_IMPORT_SUBDIR = "local_imported"
DEFAULT_DOWNLOADED_SUBDIR = "downloaded"
DEFAULT_PREPARED_DATA_DIR = os.path.join("data", "prepared")

# HuggingFace model aliases and weight-file naming conventions
HF_ALIASES = {
    "gpt2": "openai-community/gpt2",
    "gpt2-small": "openai-community/gpt2",
    "gpt2-124m": "openai-community/gpt2",
    "gpt2-medium": "openai-community/gpt2-medium",
    "gpt2-large": "openai-community/gpt2-large",
    "gpt2-xl": "openai-community/gpt2-xl",
    "distilgpt2": "distilbert/distilgpt2",
}
GPT2_KEY_PREFIXES = (
    "",
    "transformer.",
    "model.",
    "_orig_mod.transformer.",
)
PYTORCH_CHECKPOINT_NAMES = (
    "pytorch_model.bin",
    "model.pt",
    "model.pth",
    "checkpoint.pt",
)
