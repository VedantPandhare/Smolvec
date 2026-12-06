"""Near-duplicate pairs over the whole corpus (opt-in `--full-dedup`).

Banded LSH on random-hyperplane sign codes: a pair becomes a candidate when any band of
`bits` signs matches exactly; candidates are then verified with exact cosine. With 32
bands of 24 bits, pairs at cosine 0.98 are caught with probability > 0.999.
"""

from __future__ import annotations

import numpy as np

BANDS = 32
BITS = 24
SMALL_BUCKET_REACH = 8  # pairs inside buckets up to this size are generated vectorised
BLOCK_ROWS = 65_536


def _unit(block: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(block, axis=1, keepdims=True)
    return block / np.where(norms > 0, norms, 1.0)


def _band_keys(corpus: np.ndarray, planes: np.ndarray) -> np.ndarray:
    n = len(corpus)
    keys = np.zeros((n, BANDS), np.uint32)
    weights = (1 << np.arange(BITS, dtype=np.uint64)).astype(np.uint64)
    for start in range(0, n, BLOCK_ROWS):
        block = np.array(corpus[start : start + BLOCK_ROWS], np.float32)
        block[~np.isfinite(block).all(axis=1)] = 0.0
        signs = (_unit(block) @ planes) > 0
        signs = signs.reshape(len(block), BANDS, BITS).astype(np.uint64)
        keys[start : start + len(block)] = (signs * weights).sum(axis=2).astype(np.uint32)
    return keys


def _cosines(corpus: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.empty(len(a), np.float32)
    for start in range(0, len(a), BLOCK_ROWS):
        ia, ib = a[start : start + BLOCK_ROWS], b[start : start + BLOCK_ROWS]
        xa = _unit(np.asarray(corpus[np.sort(ia)], np.float32))[np.argsort(np.argsort(ia))]
        xb = _unit(np.asarray(corpus[np.sort(ib)], np.float32))[np.argsort(np.argsort(ib))]
        out[start : start + len(ia)] = (xa * xb).sum(axis=1)
    return out


def near_duplicate_pairs(
    corpus: np.ndarray,
    valid: np.ndarray,
    threshold: float,
    *,
    seed: int = 0,
    max_edges_per_row: int = 5,
) -> np.ndarray:
    """Pairs (i, j), i < j, of valid rows with cosine >= threshold. int64 [E, 2]."""
    rows = np.flatnonzero(valid)
    if len(rows) < 2:
        return np.zeros((0, 2), np.int64)
    rng = np.random.default_rng(seed)
    planes = rng.standard_normal((corpus.shape[1], BANDS * BITS)).astype(np.float32)
    keys = _band_keys(corpus, planes)[rows]
    candidates = []
    big_buckets = []
    for b in range(BANDS):
        order = np.argsort(keys[:, b], kind="stable")
        k = keys[order, b]
        for d in range(1, SMALL_BUCKET_REACH):
            same = np.flatnonzero(k[d:] == k[:-d])
            if len(same):
                candidates.append(np.stack([order[same], order[same + d]], axis=1))
        # buckets larger than the vectorised reach are handled one by one
        starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
        sizes = np.diff(np.r_[starts, len(k)])
        for s, size in zip(
            starts[sizes > SMALL_BUCKET_REACH], sizes[sizes > SMALL_BUCKET_REACH], strict=True
        ):
            big_buckets.append(order[s : s + size])
    pairs = [np.zeros((0, 2), np.int64)]
    if candidates:
        cand = np.concatenate(candidates)
        cand = np.unique(np.sort(cand, axis=1), axis=0)
        cand = cand[cand[:, 0] != cand[:, 1]]
        sims = _cosines(corpus, rows[cand[:, 0]], rows[cand[:, 1]])
        pairs.append(cand[sims >= threshold])
    seen_big: set[bytes] = set()
    for members in big_buckets:
        signature = np.sort(members).tobytes()
        if signature in seen_big:
            continue
        seen_big.add(signature)
        pairs.append(_bucket_pairs(corpus, rows, np.sort(members), threshold, max_edges_per_row))
    edges = np.unique(np.sort(np.concatenate(pairs), axis=1), axis=0)
    return rows[edges] if len(edges) else np.zeros((0, 2), np.int64)


def _bucket_pairs(
    corpus: np.ndarray, rows: np.ndarray, members: np.ndarray, threshold: float, cap: int
) -> np.ndarray:
    """All-pairs check inside one large bucket, keeping at most `cap` matches per row."""
    x = _unit(np.asarray(corpus[rows[members]], np.float32))
    out = []
    for start in range(0, len(members), 1024):
        sims = x[start : start + 1024] @ x.T
        for i, row in enumerate(sims):
            me = start + i
            match = np.flatnonzero(row[me + 1 :] >= threshold)[:cap] + me + 1
            if len(match):
                out.append(np.stack([np.full(len(match), members[me]), members[match]], axis=1))
    return np.concatenate(out) if out else np.zeros((0, 2), np.int64)
