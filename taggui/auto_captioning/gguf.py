"""
A minimal, dependency-free reader for the GGUF header.

Only the metadata key/value pairs and the tensor *information* (names,
dimensions, type and offset) are parsed; the tensor data itself is never read.
That keeps the parsing fast (a few milliseconds even for multi-gigabyte model
files), because the large arrays that GGUF files contain (tokenizer
vocabularies, merges, ...) are skipped with `seek()` instead of being loaded.

TagGUI uses this information to pick good `llama-server` settings
automatically, for example:

- the number of experts, to detect Mixture-of-Experts (MoE) models,
- the presence of MTP ("multi token prediction") tensors, which enables
  llama.cpp's self-speculative `draft-mtp` decoding without a second model,
- the number of blocks and the trained context size,
- the vision parameters stored in a multimodal projector (`mmproj`) file.

The GGUF format is documented in
https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

GGUF_MAGIC = b'GGUF'

# GGUF metadata value types.
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

# The scalar types that can be parsed with a single `struct.unpack` call.
_SCALAR_FORMATS = {
    GGUF_TYPE_UINT8: '<B',
    GGUF_TYPE_INT8: '<b',
    GGUF_TYPE_UINT16: '<H',
    GGUF_TYPE_INT16: '<h',
    GGUF_TYPE_UINT32: '<I',
    GGUF_TYPE_INT32: '<i',
    GGUF_TYPE_FLOAT32: '<f',
    GGUF_TYPE_BOOL: '<B',
    GGUF_TYPE_UINT64: '<Q',
    GGUF_TYPE_INT64: '<q',
    GGUF_TYPE_FLOAT64: '<d',
}

# Metadata arrays larger than this are not loaded into memory. This applies to
# the huge tokenizer arrays in a model file; small arrays (for example the
# per-layer feed-forward lengths) are kept.
MAX_ARRAY_ITEMS = 4096
# Upper bound for the tensor information that is kept in memory.
MAX_TENSOR_COUNT = 500_000
# Upper bound for the number of metadata bytes that are read. A normal model
# file needs a few megabytes at most, so this only stops reads of corrupt files
# from taking forever.
MAX_HEADER_BYTES = 128 * 1024 * 1024


class GgufError(Exception):
    """The file is not a readable GGUF file."""


@dataclass(frozen=True)
class GgufArrayInfo:
    """A placeholder for a large array whose contents were not loaded."""
    element_type: int
    element_count: int


@dataclass(frozen=True)
class GgufTensorInfo:
    name: str
    dimensions: tuple[int, ...]
    ggml_type: int
    offset: int


@dataclass
class GgufMetadata:
    path: Path
    version: int
    file_size: int
    metadata: dict[str, object] = field(default_factory=dict)
    tensor_infos: dict[str, GgufTensorInfo] = field(default_factory=dict)
    declared_tensor_count: int = 0
    # Whether parsing stopped at the configured limits instead of at the end.
    is_truncated: bool = False

    @property
    def architecture(self) -> str:
        architecture = self.metadata.get('general.architecture')
        return architecture if isinstance(architecture, str) else ''

    @property
    def name(self) -> str:
        name = self.metadata.get('general.name')
        if isinstance(name, str) and name:
            return name
        return self.path.stem

    def get(self, key: str, default=None):
        return self.metadata.get(key, default)

    def find_suffix(self, suffix: str) -> object | None:
        """
        Get the value of the first key that ends with `suffix`, or `None`.
        GGUF keys are prefixed with the architecture (for example
        `clip.vision.patch_size`), which differs between model families.
        """
        for key, value in self.metadata.items():
            if key.endswith(suffix):
                return value
        return None

    def get_architecture_value(self, name: str, default=None):
        """
        Get `<architecture>.<name>` from the metadata, for example
        `qwen3vl.block_count`. Falls back to a suffix search so that keys of
        architectures with a different prefix are still found.
        """
        architecture = self.architecture
        if architecture:
            key = f'{architecture}.{name}'
            if key in self.metadata:
                return self.metadata[key]
        value = self.find_suffix(f'.{name}')
        return default if value is None else value


class _Reader:
    """A buffered reader for the GGUF header with byte-budget tracking."""

    def __init__(self, file, limit: int):
        self.file = file
        self.limit = limit
        self.bytes_read = 0

    def read(self, byte_count: int) -> bytes:
        if self.bytes_read + byte_count > self.limit:
            raise GgufError('The GGUF metadata is larger than the read limit.')
        data = self.file.read(byte_count)
        if len(data) != byte_count:
            raise GgufError('The GGUF file is truncated.')
        self.bytes_read += byte_count
        return data

    def skip(self, byte_count: int):
        # `seek` keeps large arrays from being read into memory. The bytes are
        # still counted against the budget so that the limit is meaningful.
        self.bytes_read += byte_count
        if self.bytes_read > self.limit:
            raise GgufError('The GGUF metadata is larger than the read limit.')
        self.file.seek(byte_count, 1)

    def unpack(self, fmt: str):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def read_string(self, maximum_length: int = 1 << 24) -> str:
        length = self.unpack('<Q')
        if length > maximum_length:
            raise GgufError('The GGUF metadata contains an invalid string.')
        return self.read(length).decode('utf-8', errors='replace')


def _read_value(reader: _Reader, value_type: int):
    scalar_format = _SCALAR_FORMATS.get(value_type)
    if scalar_format is not None:
        value = reader.unpack(scalar_format)
        if value_type == GGUF_TYPE_BOOL:
            return bool(value)
        return value
    if value_type == GGUF_TYPE_STRING:
        return reader.read_string()
    if value_type == GGUF_TYPE_ARRAY:
        element_type = reader.unpack('<I')
        element_count = reader.unpack('<Q')
        if element_count > MAX_ARRAY_ITEMS:
            _skip_array(reader, element_type, element_count)
            return GgufArrayInfo(element_type, element_count)
        return [_read_value(reader, element_type)
                for _ in range(element_count)]
    raise GgufError(f'Unknown GGUF metadata value type {value_type}.')


def _skip_array(reader: _Reader, element_type: int, element_count: int):
    scalar_format = _SCALAR_FORMATS.get(element_type)
    if scalar_format is not None:
        reader.skip(struct.calcsize(scalar_format) * element_count)
        return
    if element_type == GGUF_TYPE_STRING:
        for _ in range(element_count):
            length = reader.unpack('<Q')
            reader.skip(length)
        return
    raise GgufError('The GGUF metadata contains an invalid array.')


def _read_header(path: Path) -> GgufMetadata:
    with path.open('rb') as file:
        reader = _Reader(file, MAX_HEADER_BYTES)
        magic = reader.read(4)
        if magic != GGUF_MAGIC:
            raise GgufError(f'{path.name} is not a GGUF file.')
        version = reader.unpack('<I')
        if version not in (2, 3):
            raise GgufError(f'Unsupported GGUF version {version} in '
                            f'{path.name}.')
        declared_tensor_count = reader.unpack('<Q')
        metadata_count = reader.unpack('<Q')
        # Guard against corrupt files that declare absurdly many entries.
        if metadata_count > 1_000_000:
            raise GgufError('The GGUF metadata entry count is invalid.')
        metadata: dict[str, object] = {}
        is_truncated = False
        for _ in range(metadata_count):
            key = reader.read_string(maximum_length=1 << 16)
            value_type = reader.unpack('<I')
            metadata[key] = _read_value(reader, value_type)
        tensor_infos: dict[str, GgufTensorInfo] = {}
        tensor_count = min(declared_tensor_count, MAX_TENSOR_COUNT)
        if tensor_count < declared_tensor_count:
            is_truncated = True
        for _ in range(tensor_count):
            name = reader.read_string(maximum_length=1 << 16)
            dimension_count = reader.unpack('<I')
            if dimension_count > 8:
                raise GgufError('The GGUF tensor information is invalid.')
            dimensions = tuple(reader.unpack('<Q')
                               for _ in range(dimension_count))
            ggml_type = reader.unpack('<I')
            offset = reader.unpack('<Q')
            tensor_infos[name] = GgufTensorInfo(name, dimensions, ggml_type,
                                                offset)
    return GgufMetadata(
        path=path,
        version=version,
        file_size=path.stat().st_size,
        metadata=metadata,
        tensor_infos=tensor_infos,
        declared_tensor_count=declared_tensor_count,
        is_truncated=is_truncated,
    )


@lru_cache(maxsize=32)
def _read_header_cached(path: str, modification_time_ns: int,
                        size: int) -> GgufMetadata:
    # The cache key contains the modification time and size so that the cached
    # entry is invalidated when the file is replaced.
    return _read_header(Path(path))


def read_metadata(path: str | Path) -> GgufMetadata:
    """
    Read the GGUF header of `path`. Raises `GgufError` if the file is not a
    readable GGUF file, and `OSError` if it cannot be opened.
    """
    path = Path(path)
    file_stat = path.stat()
    return _read_header_cached(str(path), file_stat.st_mtime_ns,
                               file_stat.st_size)
