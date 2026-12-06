"""Deterministic sampling by id hash (SPEC §5.2).

The same id always gets the same decision, across snapshots and runs, so two
snapshots of the same index sample the same chunks and can be diffed.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import xxhash

CHUNK_SALT = "chunk:"
QUERY_SALT = "query:"
_SCALE = 2**32


def hash_ids(ids: Sequence[str], salt: str) -> np.ndarray:
    """32-bit hash of `salt + id` for every id, as uint64."""
    return np.fromiter(
        (xxhash.xxh64_intdigest((salt + i).encode("utf-8")) & 0xFFFFFFFF for i in ids),
        dtype=np.uint64,
        count=len(ids),
    )


def keep_mask(ids: Sequence[str], p: float, salt: str = CHUNK_SALT) -> np.ndarray:
    """Boolean mask: keep an id when its hash falls in the lowest fraction `p`."""
    if not 0.0 < p <= 1.0:
        raise ValueError(f"sampling fraction must be in (0, 1], got {p}")
    if p >= 1.0:
        return np.ones(len(ids), dtype=bool)
    return hash_ids(ids, salt) < np.uint64(int(p * _SCALE))


def pick_queries(ids: Sequence[str], n: int, salt: str = QUERY_SALT) -> np.ndarray:
    """Indices of the `n` ids with the smallest hashes (all ids if fewer than `n`)."""
    if n <= 0:
        return np.array([], dtype=np.int64)
    h = hash_ids(ids, salt)
    order = np.lexsort((np.asarray(ids, dtype=object).astype(str), h))
    return np.sort(order[:n]).astype(np.int64)
