"""F2: broken vectors (NaN/Inf, zero or near-zero norm, norm outliers). Runs on raw vectors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from smolvec.checks.base import CheckResult, Finding

NEAR_ZERO_RATIO = 1e-6  # norm below this fraction of the median counts as zero
OUTLIER_ROBUST_Z = 6.0  # conservative: prefer missing an outlier to a false alarm
MAD_FLOOR_RATIO = 1e-3  # unit-length indexes have MAD ~ 0; don't flag float noise
BLOCK_ROWS = 65_536


@dataclass(frozen=True)
class VectorHealth:
    valid: np.ndarray  # bool [N]: finite and non-zero, usable for search
    norms: np.ndarray  # float32 [N]: L2 norm (NaN for non-finite rows)


def vector_health(vectors: np.ndarray) -> tuple[VectorHealth, dict[str, np.ndarray]]:
    n = len(vectors)
    nan = np.zeros(n, bool)
    inf = np.zeros(n, bool)
    norms = np.full(n, np.nan, np.float32)
    for start in range(0, n, BLOCK_ROWS):
        block = np.asarray(vectors[start : start + BLOCK_ROWS], dtype=np.float32)
        sl = slice(start, start + len(block))
        nan[sl] = np.isnan(block).any(axis=1)
        inf[sl] = np.isinf(block).any(axis=1) & ~nan[sl]
        finite = ~(nan[sl] | inf[sl])
        with np.errstate(over="ignore"):
            norms[sl][finite] = np.linalg.norm(block[finite].astype(np.float64), axis=1)
    finite = ~(nan | inf)
    positive = finite & (norms > 0)
    median = float(np.median(norms[positive])) if positive.any() else 0.0
    zero = finite & (norms <= NEAR_ZERO_RATIO * median)
    usable = finite & ~zero
    outlier = np.zeros(n, bool)
    if usable.sum() >= 10:
        mad = float(np.median(np.abs(norms[usable] - median)))
        scale = max(mad, MAD_FLOOR_RATIO * median) / 0.6745
        outlier = usable & (np.abs(norms - median) / scale > OUTLIER_ROBUST_Z)
    masks = {"nan": nan, "inf": inf, "zero": zero, "norm_outlier": outlier}
    return VectorHealth(valid=usable, norms=norms), masks


_FIX = {
    "nan": "Re-embed these chunks; NaN vectors can't be searched.",
    "inf": "Re-embed these chunks; infinite values break similarity scores.",
    "zero": "Re-embed these chunks (or delete empty ones); a zero vector matches nothing.",
    "norm_outlier": "Check how these were embedded (wrong model, unnormalized, or scaled); "
    "re-embed them the same way as the rest.",
}
_DESCRIPTION = {
    "nan": "vector contains NaN",
    "inf": "vector contains Inf",
    "zero": "zero or near-zero vector",
    "norm_outlier": "vector length far from the rest of the index",
}


def check_broken(vectors: np.ndarray, ids: list[str]) -> tuple[CheckResult, VectorHealth]:
    health, masks = vector_health(vectors)
    finite = np.isfinite(health.norms)
    usable_norms = health.norms[health.valid]
    median = float(np.median(usable_norms)) if len(usable_norms) else 0.0
    findings = []
    for kind, mask in masks.items():
        rows = np.flatnonzero(mask)
        if len(rows) == 0:
            continue
        evidence: dict = {"count": int(len(rows)), "description": _DESCRIPTION[kind]}
        if kind == "norm_outlier":
            evidence["median_norm"] = median
            evidence["example_norms"] = [float(health.norms[r]) for r in rows[:5]]
        findings.append(
            Finding("broken", kind, [ids[r] for r in rows], "high", evidence, _FIX[kind])
        )
    summary = {
        "vectors": len(ids),
        "usable": int(health.valid.sum()),
        **{kind: int(mask.sum()) for kind, mask in masks.items()},
        "median_norm": median,
        "unit_length": bool(len(usable_norms) and np.allclose(usable_norms, 1.0, atol=1e-3)),
    }
    notes = []
    if not finite.all() or masks["zero"].any():
        notes.append("NaN, Inf and zero vectors are left out of every other check.")
    return CheckResult("broken", summary, findings, notes), health
