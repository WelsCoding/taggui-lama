"""Helpers to write small GGUF files for the tests."""
from __future__ import annotations

import struct
from pathlib import Path

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

# GGML data types; the tests only need the value to be round-tripped.
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_K = 12


def _write_string(file, value: str):
    encoded = value.encode('utf-8')
    file.write(struct.pack('<Q', len(encoded)))
    file.write(encoded)


def _write_value(file, value):
    if isinstance(value, bool):
        file.write(struct.pack('<I', GGUF_TYPE_BOOL))
        file.write(struct.pack('<B', int(value)))
    elif isinstance(value, str):
        file.write(struct.pack('<I', GGUF_TYPE_STRING))
        _write_string(file, value)
    elif isinstance(value, int):
        file.write(struct.pack('<I', GGUF_TYPE_UINT32))
        file.write(struct.pack('<I', value))
    elif isinstance(value, float):
        file.write(struct.pack('<I', GGUF_TYPE_FLOAT32))
        file.write(struct.pack('<f', value))
    elif isinstance(value, list):
        is_string_array = bool(value) and isinstance(value[0], str)
        element_type = GGUF_TYPE_STRING if is_string_array else GGUF_TYPE_UINT32
        file.write(struct.pack('<I', GGUF_TYPE_ARRAY))
        file.write(struct.pack('<I', element_type))
        file.write(struct.pack('<Q', len(value)))
        for item in value:
            if is_string_array:
                _write_string(file, item)
            else:
                file.write(struct.pack('<I', item))
    else:
        raise TypeError(f'Unsupported metadata value: {value!r}')


def write_gguf(path: Path, metadata: dict, tensors: list[tuple] | None = None,
               version: int = 3) -> Path:
    """
    Write a GGUF file without tensor data.

    `tensors` is a list of `(name, dimensions, ggml_type)` tuples.
    """
    tensors = tensors or []
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as file:
        file.write(b'GGUF')
        file.write(struct.pack('<I', version))
        file.write(struct.pack('<Q', len(tensors)))
        file.write(struct.pack('<Q', len(metadata)))
        for key, value in metadata.items():
            _write_string(file, key)
            _write_value(file, value)
        for name, dimensions, ggml_type in tensors:
            _write_string(file, name)
            file.write(struct.pack('<I', len(dimensions)))
            for dimension in dimensions:
                file.write(struct.pack('<Q', dimension))
            file.write(struct.pack('<I', ggml_type))
            file.write(struct.pack('<Q', 0))
    return path


def get_vision_model_metadata() -> dict:
    """Metadata of a small Qwen3-VL-like vision model."""
    return {
        'general.architecture': 'qwen3vl',
        'general.name': 'Qwen3-VL-8B-Instruct',
        'general.file_type': 15,
        'qwen3vl.block_count': 36,
        'qwen3vl.context_length': 262144,
        'qwen3vl.embedding_length': 4096,
        'qwen3vl.expert_count': 0,
        'tokenizer.chat_template': '{% for message in messages %}{{ message }}'
                                   '{% endfor %}',
        # A large tokenizer array that must be skipped by the reader.
        'tokenizer.ggml.tokens': [f'token{i}' for i in range(64)],
    }


def get_moe_model_metadata() -> dict:
    """Metadata of a large Mixture-of-Experts model."""
    return {
        'general.architecture': 'qwen3moe',
        'general.name': 'Qwen3-MoE-235B',
        'general.file_type': 15,
        'qwen3moe.block_count': 94,
        'qwen3moe.context_length': 262144,
        'qwen3moe.expert_count': 128,
        'qwen3moe.expert_used_count': 8,
        'tokenizer.chat_template': '{{ messages }}',
    }
