"""Exact top-K neighbours, streamed in blocks so memory stays bounded (SPEC §5.1).

The corpus (usually a memory-mapped snapshot) is read once, block by block. For every
block, scores for a batch of queries are computed, the block's best K per query are
kept, and merged into a running top-K. The score matrix never exceeds `max_block_mb`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

METRICS = ("cosine", "dot", "l2", "l1")
_BYTES_PER_CELL = {"cosine": 16, "dot": 16, "l2": 16, "l1": 28}  # scores + temporaries
_MAX_QUERY_BATCH = 1024


@dataclass(frozen=True)
class NeighbourSet:
    query_rows: np.ndarray  # int64 [Q]: corpus row of each query, -1 if external
    indices: np.ndarray  # int64 [Q, K]: corpus rows, best first; -1 = no neighbour
    scores: np.ndarray  # float32 [Q, K]: higher = closer (cosine/dot sim, -l2², -l1)
    metric: str

    @property
    def k(self) -> int:
        return int(self.indices.shape[1])


def _prepare_queries(queries: np.ndarray, metric: str) -> np.ndarray:
    q = np.ascontiguousarray(queries, dtype=np.float32)
    if metric == "cosine":
        norms = np.linalg.norm(q, axis=1, keepdims=True)
        q = q / np.where(norms > 0, norms, 1.0)
    return q


@dataclass
class _Block:
    data: np.ndarray  # float32, prepared for the metric (unit rows for cosine)
    usable: np.ndarray  # bool: finite (and non-zero for cosine) and allowed by `valid`
    sq: np.ndarray | None  # squared norms (l2)
    all_usable: bool


def _prepare_block(block: np.ndarray, metric: str, valid: np.ndarray | None) -> _Block:
    """Done once per corpus block, shared by every query batch."""
    usable = np.isfinite(block).all(axis=1)
    if not usable.all():
        block = np.where(usable[:, None], block, 0.0).astype(np.float32)
    sq = None
    if metric == "cosine":
        norms = np.linalg.norm(block, axis=1)
        usable &= norms > 0
        block = block / np.where(norms > 0, norms, 1.0)[:, None]
    elif metric == "l2":
        sq = (block * block).sum(axis=1)
    if valid is not None:
        usable &= valid
    return _Block(np.ascontiguousarray(block, np.float32), usable, sq, bool(usable.all()))


def _block_scores(q: np.ndarray, block: _Block, metric: str) -> np.ndarray:
    """Scores [len(q), len(block)], higher = closer; unusable corpus rows get -inf."""
    if metric in ("cosine", "dot"):
        s = q @ block.data.T
    elif metric == "l2":
        s = q @ block.data.T
        s *= 2.0
        s -= (q * q).sum(axis=1)[:, None]
        s -= block.sq[None, :]
    elif metric == "l1":
        s = -cdist(q, block.data, "cityblock").astype(np.float32)
    else:
        raise ValueError(f"unknown metric {metric!r}")
    s = np.asarray(s, dtype=np.float32)
    if not block.all_usable:
        s[:, ~block.usable] = -np.inf
    return s


def exact_search(
    corpus: np.ndarray,
    queries: np.ndarray,
    k: int,
    metric: str,
    *,
    query_rows: np.ndarray | None = None,
    valid: np.ndarray | None = None,
    max_block_mb: int = 256,
    progress: Callable[[int, int], None] | None = None,
) -> NeighbourSet:
    """Exact top-`k` corpus rows for every query.

    `query_rows[i]` is the corpus row query i came from (excluded from its own results),
    or -1. `valid` masks corpus rows that may be returned. `progress(done, total)` gets
    corpus rows processed.
    """
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}")
    n, n_q = len(corpus), len(queries)
    q_all = _prepare_queries(queries, metric)
    rows = np.full(n_q, -1, np.int64) if query_rows is None else np.asarray(query_rows, np.int64)
    best_s = np.full((n_q, k), -np.inf, np.float32)
    best_i = np.full((n_q, k), -1, np.int64)
    if n == 0 or n_q == 0 or k == 0:
        return NeighbourSet(rows, best_i, best_s, metric)

    q_batch = max(1, min(n_q, _MAX_QUERY_BATCH))
    budget = max_block_mb * 2**20
    c_batch = int(max(k + 1, budget // (_BYTES_PER_CELL[metric] * q_batch)))

    for c0 in range(0, n, c_batch):
        c1 = min(n, c0 + c_batch)
        block_valid = None if valid is None else np.asarray(valid[c0:c1], bool)
        block = _prepare_block(np.asarray(corpus[c0:c1], dtype=np.float32), metric, block_valid)
        for q0 in range(0, n_q, q_batch):
            q1 = min(n_q, q0 + q_batch)
            s = _block_scores(q_all[q0:q1], block, metric)
            rel = rows[q0:q1] - c0
            own = (rel >= 0) & (rel < c1 - c0)
            if own.any():
                s[np.flatnonzero(own), rel[own]] = -np.inf
            _merge(best_s[q0:q1], best_i[q0:q1], s, c0, k)
        if progress:
            progress(c1, n)

    order = np.argsort(-best_s, axis=1, kind="stable")
    best_s = np.take_along_axis(best_s, order, axis=1)
    best_i = np.take_along_axis(best_i, order, axis=1)
    best_i[~np.isfinite(best_s)] = -1
    return NeighbourSet(rows, best_i, best_s, metric)


def _merge(best_s: np.ndarray, best_i: np.ndarray, s: np.ndarray, offset: int, k: int) -> None:
    """Merge one block's scores into the running top-k (in place)."""
    width = s.shape[1]
    if width > k:
        top = np.argpartition(s, width - k, axis=1)[:, width - k :]
    else:
        top = np.broadcast_to(np.arange(width), s.shape)
    ts = np.take_along_axis(s, top, axis=1)
    ti = top.astype(np.int64) + offset
    cand_s = np.concatenate([best_s, ts], axis=1)
    cand_i = np.concatenate([best_i, ti], axis=1)
    keep = np.argpartition(-cand_s, k - 1, axis=1)[:, :k]
    best_s[:] = np.take_along_axis(cand_s, keep, axis=1)
    best_i[:] = np.take_along_axis(cand_i, keep, axis=1)
