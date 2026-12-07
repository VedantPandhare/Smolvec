"""Rescoring and overlap@k against the exact full-precision answer (SPEC §5.4 F1).

For each query batch, every candidate row any cell shortlisted is read once. From those
rows we compute (a) float32 scores at the cell's own dims, used to rescore the shortlist,
and (b) exact full-dimension scores, used for the tolerance-aware overlap.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from smolvec.engine.neighbours import NeighbourSet
from smolvec.shrink.grid import OVERSAMPLES, RESCORED, Cell
from smolvec.shrink.quantize import truncate


@dataclass(frozen=True)
class CellResult:
    cell: Cell
    oversample: int
    strict: float  # share of exact top-k ids recovered
    tolerant: float  # share of top-k slots filled with a result within eps of the k-th score


def tolerance(metric: str, exact_scores: np.ndarray, tol: float) -> float:
    """eps: absolute for cosine; for other metrics relative to the typical top-1 score."""
    if metric == "cosine":
        return tol
    top1 = np.asarray(exact_scores, np.float64)[:, 0]
    top1 = top1[np.isfinite(top1)]
    return tol * float(np.median(np.abs(top1))) if len(top1) else tol


def overlap_strict(found: np.ndarray, exact: np.ndarray) -> tuple[int, int]:
    """(hits, total) where total counts valid exact neighbours."""
    hits = total = 0
    for f, e in zip(found, exact, strict=True):
        e = e[e >= 0]
        total += len(e)
        hits += int(np.isin(f[f >= 0], e).sum())
    return hits, total


def overlap_tolerant(
    found_scores: np.ndarray, kth: np.ndarray, eps: float, n_exact: np.ndarray
) -> tuple[int, int]:
    """(hits, total): found results scoring >= k-th exact score - eps, capped per query."""
    ok = found_scores >= (kth[:, None] - eps)
    hits = np.minimum(ok.sum(axis=1), n_exact)
    return int(hits.sum()), int(n_exact.sum())


def _pair_scores(q: np.ndarray, c: np.ndarray, metric: str) -> np.ndarray:
    """q [b, d], c [b, m, d] -> [b, m], higher = closer (same convention as the engine)."""
    if metric in ("cosine", "dot"):
        return np.einsum("bd,bmd->bm", q, c, optimize=True)
    diff = c - q[:, None, :]
    if metric == "l2":
        return -np.einsum("bmd,bmd->bm", diff, diff, optimize=True)
    return -np.abs(diff).sum(axis=2)


def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, n, out=np.zeros_like(x), where=n > 0)


def evaluate(
    corpus: np.ndarray,
    queries: np.ndarray,
    exact: NeighbourSet,
    lists: Mapping[Cell, tuple[np.ndarray, np.ndarray]],
    metric: str,
    renorm: bool,
    *,
    tol: float = 1e-3,
    max_block_mb: int = 256,
    progress: Callable[[int, int], None] | None = None,
) -> list[CellResult]:
    k = exact.k
    exact_idx = exact.indices
    finite = np.isfinite(exact.scores)
    n_exact = finite.sum(axis=1)
    kth = np.where(
        n_exact > 0, exact.scores[np.arange(len(n_exact)), np.maximum(n_exact - 1, 0)], 0
    )
    eps = tolerance(metric, exact.scores, tol)
    trunc_metric = "dot" if metric == "cosine" else metric

    queries = np.asarray(queries, np.float32)
    q_full = _unit(queries) if metric == "cosine" else queries
    n_q, dim = queries.shape
    cells = list(lists)
    depth = max((lists[c][0].shape[1] for c in cells), default=0)
    plans = {c: OVERSAMPLES if c.precision in RESCORED else (1,) for c in cells}
    acc = {(c, o): [0, 0, 0, 0] for c in cells for o in plans[c]}  # strict h/t, tol h/t

    per_query_bytes = max(1, len(cells) * depth * dim * 4 * 3)
    q_batch = int(max(1, min(n_q, max_block_mb * 2**20 // per_query_bytes)))
    for q0 in range(0, n_q, q_batch):
        q1 = min(n_q, q0 + q_batch)
        cand = [lists[c][0][q0:q1] for c in cells]
        uniq = np.unique(np.concatenate([a.ravel() for a in cand]))
        uniq = uniq[uniq >= 0]
        if len(uniq) == 0:  # nothing shortlisted (e.g. every row unusable): all misses
            uniq = np.zeros(1, np.int64)
        rows = np.asarray(corpus[uniq], np.float32)
        rows = np.where(np.isfinite(rows), rows, 0.0).astype(np.float32)
        full_rows = _unit(rows) if metric == "cosine" else rows
        sl = slice(q0, q1)
        for cell, idx in zip(cells, cand, strict=True):
            missing = idx < 0
            pos = np.searchsorted(uniq, np.where(missing, uniq[0], idx))
            full = _pair_scores(q_full[sl], full_rows[pos], metric)
            q_t = truncate(queries[sl], cell.dims, renorm)
            c_t = truncate(rows, cell.dims, renorm)[pos]
            resc = _pair_scores(q_t, c_t, trunc_metric)
            full[missing] = -np.inf
            resc[missing] = -np.inf
            for o in plans[cell]:
                m = min(o * k, idx.shape[1])
                top = np.argsort(-resc[:, :m], axis=1, kind="stable")[:, :k]
                f_idx = np.take_along_axis(idx[:, :m], top, axis=1)
                f_sc = np.take_along_axis(full[:, :m], top, axis=1)
                a = acc[(cell, o)]
                h, t = overlap_strict(f_idx, exact_idx[sl])
                a[0] += h
                a[1] += t
                h, t = overlap_tolerant(f_sc, kth[sl], eps, n_exact[sl])
                a[2] += h
                a[3] += t
        if progress:
            progress(q1, n_q)

    return [
        CellResult(c, o, a[0] / a[1] if a[1] else 1.0, a[2] / a[3] if a[3] else 1.0)
        for (c, o), a in acc.items()
    ]
