"""Minimal GGUF metadata reader (header, key/values and tensor table; never reads weights).

Written from the public GGUF format description (ggml docs/gguf.md); no code copied.
Handles split models (``*-00001-of-0000N.gguf``) by reading every shard's tensor table.
"""
from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass, field

GGUF_MAGIC = b"GGUF"

# value types
_U8, _I8, _U16, _I16, _U32, _I32, _F32, _BOOL, _STR, _ARR, _U64, _I64, _F64 = range(13)
_SCALAR = {_U8: "<B", _I8: "<b", _U16: "<H", _I16: "<h", _U32: "<I", _I32: "<i",
           _F32: "<f", _BOOL: "<?", _U64: "<Q", _I64: "<q", _F64: "<d"}

# ggml type -> (block elements, bytes per block); used only when offsets cannot give the size
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17),
    41: ("Q1_0", 128, 18), 42: ("Q2_0", 64, 18), 43: ("F8_E4M3", 1, 1),
}


@dataclass
class Tensor:
    name: str
    shape: tuple[int, ...]
    ggml_type: int
    offset: int
    nbytes: int = 0
    shard: int = 0
    data_start: int = 0          # absolute file offset of this shard's tensor data section

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def type_name(self) -> str:
        return GGML_TYPES.get(self.ggml_type, (f"T{self.ggml_type}", 0, 0))[0]


@dataclass
class GGUF:
    paths: list[str]
    version: int
    kv: dict = field(default_factory=dict)
    tensors: list[Tensor] = field(default_factory=list)

    @property
    def file_bytes(self) -> int:
        return sum(os.path.getsize(p) for p in self.paths)

    @property
    def arch(self) -> str:
        return str(self.kv.get("general.architecture", "unknown"))

    def get(self, key: str, default=None):
        """Arch-relative lookup: get('block_count') reads '<arch>.block_count'."""
        if key in self.kv:
            return self.kv[key]
        return self.kv.get(f"{self.arch}.{key}", default)


class _Reader:
    def __init__(self, f):
        self.f = f

    def read(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError("truncated GGUF")
        return b

    def scalar(self, t: int):
        fmt = _SCALAR[t]
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        (n,) = struct.unpack("<Q", self.read(8))
        if n > 1 << 24:
            raise ValueError("implausible GGUF string length")
        return self.read(n).decode("utf-8", "replace")

    def value(self, t: int, keep_array: bool):
        if t == _STR:
            return self.string()
        if t == _ARR:
            (et,) = struct.unpack("<I", self.read(4))
            (n,) = struct.unpack("<Q", self.read(8))
            if et in _SCALAR and not keep_array:
                self.f.seek(n * struct.calcsize(_SCALAR[et]), 1)
                return _ArrayStub(n)
            if et in _SCALAR and et != _BOOL:
                fmt = _SCALAR[et]
                sz = struct.calcsize(fmt)
                raw = self.read(n * sz)
                return list(struct.unpack(f"<{n}{fmt[1]}", raw))
            items = [self.value(et, keep_array) for _ in range(n)]
            return items if keep_array else _ArrayStub(n)
        return self.scalar(t)


class _ArrayStub(int):
    """Long arrays (tokenizer vocab etc.) are skipped; only their length is kept."""


# arrays we keep (per-layer hyperparameters); everything else long is skipped
_KEEP_ARRAY_RE = re.compile(r"\.(head_count|head_count_kv|feed_forward_length|sliding_window_pattern|"
                            r"swa_layers|layer_types|n_expert_per_layer)$|^general\.tags$")
_SPLIT_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")


def _read_one(path: str, shard: int, want_kv: bool):
    with open(path, "rb", buffering=1 << 20) as f:
        r = _Reader(f)
        if r.read(4) != GGUF_MAGIC:
            raise ValueError(f"{path}: not a GGUF file")
        (version,) = struct.unpack("<I", r.read(4))
        if version < 2:
            raise ValueError(f"{path}: GGUF v{version} unsupported")
        n_tensors, n_kv = struct.unpack("<QQ", r.read(16))
        kv = {}
        for _ in range(n_kv):
            key = r.string()
            (t,) = struct.unpack("<I", r.read(4))
            v = r.value(t, keep_array=bool(_KEEP_ARRAY_RE.search(key)))
            if want_kv or key in ("general.alignment", "split.count"):
                kv[key] = v
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            (nd,) = struct.unpack("<I", r.read(4))
            shape = struct.unpack(f"<{nd}Q", r.read(8 * nd))
            gt, off = struct.unpack("<IQ", r.read(12))
            tensors.append(Tensor(name, tuple(shape), gt, off, shard=shard))
        align = int(kv.get("general.alignment", 32))
        data_start = (f.tell() + align - 1) // align * align
        fsize = os.path.getsize(path)
    for t in tensors:
        t.data_start = data_start
    # sizes from offset deltas (exact incl. padding); type table as a cross-check fallback
    order = sorted(tensors, key=lambda t: t.offset)
    for i, t in enumerate(order):
        end = order[i + 1].offset if i + 1 < len(order) else fsize - data_start
        t.nbytes = max(0, end - t.offset)
        info = GGML_TYPES.get(t.ggml_type)
        if info and info[1]:
            calc = t.n_elements // info[1] * info[2]
            if t.nbytes == 0 or t.nbytes > calc + 4096:   # last tensor / trailing data
                t.nbytes = calc
    return version, kv, tensors


def shard_paths(path: str) -> list[str]:
    m = _SPLIT_RE.match(os.path.basename(path))
    if not m:
        return [path]
    d = os.path.dirname(path)
    n = int(m.group(3))
    return [os.path.join(d, f"{m.group(1)}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1)]


def read_gguf(path: str) -> GGUF:
    paths = shard_paths(path)
    version, kv, tensors = _read_one(paths[0], 0, True)
    for i, p in enumerate(paths[1:], 1):
        _, _, more = _read_one(p, i, False)
        tensors.extend(more)
    return GGUF(paths=paths, version=version, kv=kv, tensors=tensors)
