"""Matryoshka truncation and the precisions Shrink measures.

Every precision is scored on its decoded float32 values, which ranks exactly like scoring
the codes. Binary decodes to +-1, so a dot product is `dims - 2 * Hamming distance`.
int8 follows FAISS `QT_8bit` (per-dimension min/max from the data, truncating encode,
mid-step decode), so results can be checked against FAISS.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PRECISIONS = ("float32", "float16", "int8", "binary")
_F16_MAX = float(np.finfo(np.float16).max)


@dataclass(frozen=True)
class Int8Ranges:
    lo: np.ndarray  # [dims] per-dimension minimum
    diff: np.ndarray  # [dims] max - min (0 for constant dimensions)

    @classmethod
    def fit(cls, sample: np.ndarray) -> Int8Ranges:
        x = np.asarray(sample, np.float32)
        x = x[np.isfinite(x).all(axis=1)]
        if len(x) == 0:
            d = sample.shape[1]
            return cls(np.zeros(d, np.float32), np.zeros(d, np.float32))
        lo = x.min(axis=0)
        return cls(lo, x.max(axis=0) - lo)


def truncate(x: np.ndarray, dims: int, renorm: bool) -> np.ndarray:
    """First `dims` columns as float32; renormalised to unit length when `renorm`."""
    t = np.array(x[:, :dims], dtype=np.float32, copy=True)
    if renorm:
        n = np.linalg.norm(t, axis=1, keepdims=True)
        np.divide(t, n, out=t, where=n > 0)
    return t


def is_unit_length(norms: np.ndarray, tol: float = 1e-3) -> bool:
    norms = np.asarray(norms, np.float64)
    norms = norms[np.isfinite(norms)]
    return bool(len(norms)) and float(np.median(np.abs(norms - 1.0))) < tol


def encode_int8(x: np.ndarray, r: Int8Ranges) -> np.ndarray:
    safe = np.where(r.diff > 0, r.diff, 1.0)
    t = np.clip((np.asarray(x, np.float32) - r.lo) / safe, 0.0, 1.0)
    return (t * 255.0).astype(np.uint8)


def decode_int8(codes: np.ndarray, r: Int8Ranges) -> np.ndarray:
    step = r.diff / 255.0
    return (r.lo + (codes.astype(np.float32) + 0.5) * step).astype(np.float32)


def encode_binary(x: np.ndarray) -> np.ndarray:
    """Sign bits packed 8 per byte (bit set where the value is > 0)."""
    return np.packbits(np.asarray(x) > 0, axis=1)


def decode(x: np.ndarray, precision: str, ranges: Int8Ranges | None = None) -> np.ndarray:
    """`x` stored at `precision`, back as float32 for scoring."""
    x = np.asarray(x, np.float32)
    if precision == "float32":
        return x
    if precision == "float16":
        return np.clip(x, -_F16_MAX, _F16_MAX).astype(np.float16).astype(np.float32)
    if precision == "int8":
        if ranges is None:
            raise ValueError("int8 needs ranges")
        return decode_int8(encode_int8(x, ranges), ranges)
    if precision == "binary":
        return np.where(x > 0, 1.0, -1.0).astype(np.float32)
    raise ValueError(f"unknown precision {precision!r}")


def bytes_per_vector(dims: int, precision: str) -> int:
    if precision == "binary":
        return (dims + 7) // 8
    return dims * {"float32": 4, "float16": 2, "int8": 1}[precision]
