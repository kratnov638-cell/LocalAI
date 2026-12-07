"""Metadata-only GGUF v2/v3 reader used by the GUI and image-model discovery.

Text inference and tensor math are owned by the Go engine. This module only
reads GGUF metadata and tensor descriptors so the UI can format prompts and
identify diffusion checkpoints without loading model weights into Python.
"""
from __future__ import annotations

import mmap
import math
import struct
from dataclasses import dataclass
from pathlib import Path


MAGIC = b"GGUF"

# GGML type ID -> (values per block, encoded bytes per block). Only the layout
# is needed here to validate tensor ranges; Python never dequantizes the data.
_BLOCK_LAYOUT = {
    0: (1, 4),
    1: (1, 2),
    2: (32, 18),
    3: (32, 20),
    6: (32, 22),
    7: (32, 24),
    8: (32, 34),
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
}

# GGUF metadata value types.
UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY, UINT64, INT64, FLOAT64 = range(13)
_STRUCT = {
    UINT8: "B",
    INT8: "b",
    UINT16: "H",
    INT16: "h",
    UINT32: "I",
    INT32: "i",
    FLOAT32: "f",
    BOOL: "?",
    UINT64: "Q",
    INT64: "q",
    FLOAT64: "d",
}


@dataclass
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    ggml_type: int
    offset: int
    nbytes: int = 0


class GGUFFile:
    """Read GGUF metadata and tensor descriptors without decoding weights."""

    def __init__(self, path):
        self.path = Path(path)
        self._file = self.path.open("rb")
        self._map = None
        try:
            self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            self.metadata = {}
            self.tensors = {}
            self.version = 0
            self.alignment = 32
            self._parse()
        except Exception:
            if self._map is not None:
                self._map.close()
            self._file.close()
            raise

    def close(self):
        if self._map is not None:
            self._map.close()
            self._map = None
        if not self._file.closed:
            self._file.close()

    def _read(self, fmt):
        size = struct.calcsize("<" + fmt)
        position = self._map.tell()
        raw = self._map.read(size)
        if len(raw) != size:
            raise ValueError(f"{self.path}: truncated GGUF at byte {position}")
        return struct.unpack("<" + fmt, raw)[0]

    def _str(self):
        size = self._read("Q")
        if size > self._map.size():
            raise ValueError("Invalid GGUF string length")
        raw = self._map.read(size)
        if len(raw) != size:
            raise ValueError("Truncated GGUF string")
        return raw.decode("utf-8", errors="replace")

    def _value(self, value_type):
        if value_type == STRING:
            return self._str()
        if value_type == ARRAY:
            element_type = self._read("I")
            count = self._read("Q")
            if count > 100_000_000:
                raise ValueError("Unreasonable GGUF array length")
            return [self._value(element_type) for _ in range(count)]
        if value_type not in _STRUCT:
            raise ValueError(f"Unsupported GGUF metadata value type {value_type}")
        return self._read(_STRUCT[value_type])

    def tensor_bytes(self, info):
        """Return the encoded byte length for a supported GGML tensor type."""
        try:
            block, bytes_per_block = _BLOCK_LAYOUT[info.ggml_type]
        except KeyError:
            raise NotImplementedError(
                f"unsupported tensor type {info.ggml_type}; supported GGML types: "
                "F32(0), F16(1), Q4_0(2), Q4_1(3), Q5_0(6), Q5_1(7), "
                "Q8_0(8), Q4_K(12), Q5_K(13), Q6_K(14)"
            ) from None
        elements = math.prod(info.shape)
        if elements % block:
            raise ValueError(
                f"Tensor {info.name} has {elements} values, not divisible by block size {block}"
            )
        return (elements // block) * bytes_per_block

    def _parse(self):
        if self._map.read(4) != MAGIC:
            raise ValueError(f"{self.path} is not a GGUF file")
        self.version = self._read("I")
        if self.version not in (2, 3):
            raise ValueError(f"GGUF version {self.version} unsupported; expected v2/v3")

        tensor_count = self._read("Q")
        metadata_count = self._read("Q")
        if tensor_count > 10_000_000 or metadata_count > 1_000_000:
            raise ValueError("Invalid GGUF counts")

        for _ in range(metadata_count):
            key = self._str()
            value_type = self._read("I")
            self.metadata[key] = self._value(value_type)

        self.alignment = int(self.metadata.get("general.alignment", 32))
        if self.alignment <= 0 or self.alignment > 4096:
            self.alignment = 32

        infos = []
        names = set()
        for _ in range(tensor_count):
            name = self._str()
            dimensions = self._read("I")
            if dimensions < 1 or dimensions > 8:
                raise ValueError(f"Tensor {name}: invalid dimension count {dimensions}")
            shape = tuple(reversed(tuple(self._read("Q") for _ in range(dimensions))))
            ggml_type = self._read("I")
            offset = self._read("Q")
            if name in names:
                raise ValueError(f"Duplicate tensor name in GGUF: {name!r}")
            if any(dimension == 0 for dimension in shape):
                raise ValueError(f"Tensor {name}: dimensions must be positive")
            if offset % self.alignment:
                raise ValueError(
                    f"Tensor {name}: data offset {offset} is not aligned to {self.alignment} bytes"
                )
            names.add(name)
            infos.append(TensorInfo(name, shape, ggml_type, offset))

        position = self._map.tell()
        data_start = (position + self.alignment - 1) // self.alignment * self.alignment
        ranges = []
        for info in infos:
            info.offset += data_start
            try:
                info.nbytes = self.tensor_bytes(info)
            except NotImplementedError:
                # Unknown tensor formats remain inspectable by metadata tools.
                info.nbytes = 0
            if info.nbytes:
                end = info.offset + info.nbytes
                if end > self._map.size():
                    raise ValueError(
                        f"Tensor {info.name} extends past end of GGUF "
                        f"(end={end}, file_size={self._map.size()})"
                    )
                ranges.append((info.offset, end, info.name))
            self.tensors[info.name] = info

        ranges.sort()
        for previous, current in zip(ranges, ranges[1:]):
            if current[0] < previous[1]:
                raise ValueError(
                    f"Tensor data ranges overlap: {previous[2]!r} and {current[2]!r}"
                )

    def find(self, *suffixes):
        # Prefer exact names before suffix matches. Without this, asking for
        # `output.weight` can accidentally return `blk.N.attn_output.weight`.
        for suffix in suffixes:
            if suffix in self.tensors:
                return suffix
        for suffix in suffixes:
            for name in self.tensors:
                if name.endswith("." + suffix):
                    return name
        return None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
