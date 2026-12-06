"""Large synthetic indexes for benchmarks and slow acceptance tests, written straight to .npy.

Same geometry as `synthetic.py` (common direction + topic centre + noise), vectorised.
A fraction of rows are near-duplicate copies (cosine ~0.999) of other rows.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

CENTER_WEIGHT = 0.6
NOISE_WEIGHT = 1.6


def write_large_index(
    path: Path,
    n: int,
    dim: int,
    *,
    dup_pairs: int = 0,
    n_topics: int = 50,
    seed: int = 0,
    block: int = 100_000,
) -> dict:
    """Write float32 [n, dim] unit vectors to `path`. The last `dup_pairs` rows copy
    earlier rows. Returns {"duplicate_rows": rows that have a twin}."""
    rng = np.random.default_rng(seed)
    basis, _ = np.linalg.qr(rng.standard_normal((dim, 1 + n_topics)))
    common, centers = basis[:, 0], basis[:, 1:].T.astype(np.float32)
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n, dim))
    n_base = n - dup_pairs
    for start in range(0, n_base, block):
        m = min(block, n_base - start)
        noise = rng.standard_normal((m, dim)).astype(np.float32)
        noise /= np.linalg.norm(noise, axis=1, keepdims=True)
        topics = rng.integers(0, n_topics, m)
        v = common[None, :] + CENTER_WEIGHT * centers[topics] + NOISE_WEIGHT * noise
        out[start : start + m] = v / np.linalg.norm(v, axis=1, keepdims=True)
    originals = np.sort(rng.choice(n_base, dup_pairs, replace=False)) if dup_pairs else []
    for i, orig in enumerate(originals):
        noise = rng.standard_normal(dim).astype(np.float32)
        v = out[orig] + 0.05 * noise / np.linalg.norm(noise)
        out[n_base + i] = v / np.linalg.norm(v)
    out.flush()
    dup_rows = np.concatenate([np.asarray(originals, np.int64), np.arange(n_base, n)])
    return {"duplicate_rows": dup_rows}
