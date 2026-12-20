"""Central constants for model import and dataset preparation tools (mirrors include/constants.h)."""

from __future__ import annotations

HEADER_INTS = 256
INT32_BYTES = 4
UINT16_MAX = 65535
MAX_TOKEN_BYTES = 255
QKV_FACTOR = 3
MLP_EXPANSION = 4

HDR_MAGIC, HDR_VERSION, HDR_MAX_SEQ_LEN, HDR_VOCAB_SIZE = 0, 1, 2, 3
HDR_NUM_LAYERS, HDR_NUM_HEADS, HDR_CHANNELS, HDR_PADDED_VOCAB = 4, 5, 6, 7

DTYPE_ITEMSIZE = {"F32": 4, "F16": 2, "BF16": 2}
SAFETENSORS_HEADER_LEN_BYTES = 8
BYTES_PER_MB = 1024 * 1024
MAX_SAFETENSORS_HEADER_BYTES = 100 * BYTES_PER_MB

LLMC_MODEL_MAGIC, LLMC_MODEL_VERSION_V1, LLMC_MODEL_VERSION = 20240326, 1, 3
LLMC_TOKENIZER_MAGIC, LLMC_TOKENIZER_VERSION = 20240328, 2
LLMC_DATA_MAGIC, LLMC_DATA_VERSION = 20240520, 1

DEFAULT_VOCAB_ALIGN = 128
DEFAULT_MAX_SEQ_LEN = 1024
GPT2_EOT_TOKEN_STR = "<|endoftext|>"
GPT2_DEFAULT_EOT_ID = 50256
BYTE_VOCAB_SIZE = 256
BYTE_EOT_TOKEN = 0

DOWNLOAD_CHUNK_BYTES = 256 * 1024
HTTP_TIMEOUT_SEC = 60
HTTP_USER_AGENT = "modular-llm-c/1.0"
HTTP_OPTIONAL_MISSING_CODES = (404, 403)
ALLOWED_URL_SCHEMES = ("http", "https")
HF_BASE_URL_TEMPLATE = "https://huggingface.co/{repo}/resolve/{revision}"

DEFAULT_VAL_RATIO = 0.1
MIN_DATASET_CHARS = 64
MIN_DATASET_TOKENS = 32
MIN_SPLIT_TOKENS = 16
TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)

HF_ALIASES = {
    "gpt2": "openai-community/gpt2",
    "gpt2-small": "openai-community/gpt2",
    "gpt2-124m": "openai-community/gpt2",
    "gpt2-medium": "openai-community/gpt2-medium",
    "gpt2-large": "openai-community/gpt2-large",
    "gpt2-xl": "openai-community/gpt2-xl",
    "distilgpt2": "distilbert/distilgpt2",
}
GPT2_KEY_PREFIXES = ("", "transformer.", "model.", "_orig_mod.transformer.")
PYTORCH_CHECKPOINT_NAMES = ("pytorch_model.bin", "model.pt", "model.pth", "checkpoint.pt")
SAFETENSORS_SINGLE_FILE = "model.safetensors"
SAFETENSORS_INDEX_FILE = "model.safetensors.index.json"
