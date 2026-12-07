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


@dataclass(frozen=True)
class CellResult:
    cell: Cell
    oversample: int
    strict: float  # share of exact top-k ids recovered
    tolerant: float  # share of top-k slots filled with a result within eps of the k-th score
    hit_rate: float | None = None  # share of questions whose own chunk is in the top-k


def tolerance(metric: str, exact_scores: np.ndarray, tol: float) -> float:
    """eps: absolute for cosine; for other metrics relative to the typical top-1 score."""
    if metric == "cosine":
        return tol
    top1 = np.asarray(exact_scores, np.float64)[:, 0]
    top1 = top1[np.isfinite(top1)]
    return tol * float(np.median(np.abs(top1))) if len(top1) else tol


def overlap_strict(found: np.ndarray, exact: np.ndarray) -> tuple[int, int]:
    """(hits, total) where total counts valid exact neighbours."""
    found, exact = np.asarray(found), np.asarray(exact)
    match = (found[:, :, None] == exact[:, None, :]) & (exact >= 0)[:, None, :]
    match &= (found >= 0)[:, :, None]
    return int(match.any(axis=2).sum()), int((exact >= 0).sum())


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
        return np.matmul(c, q[:, :, None])[..., 0]
    if metric == "l2":
        # -|c - q|^2 = 2 c.q - |c|^2 - |q|^2, without a [b, m, d] temporary
        cq = np.matmul(c, q[:, :, None])[..., 0]
        return 2 * cq - np.einsum("bmd,bmd->bm", c, c) - (q * q).sum(axis=1)[:, None]
    return -np.abs(c - q[:, None, :]).sum(axis=2)


def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, n, out=np.zeros_like(x), where=n > 0)


def _rescore_order(
    c: np.ndarray, q: np.ndarray, dims: int, dim: int, renorm: bool, metric: str, full: np.ndarray
) -> np.ndarray:
    """float32 scores at the cell's dims; only their order per query matters."""
    if dims == dim and (not renorm or metric == "cosine"):
        return full.copy()
    ct, qt = c[..., :dims], q[:, :dims]
    if metric == "l1" and not renorm:
        return -np.abs(ct - qt[:, None, :]).sum(axis=2)
    dots = np.matmul(ct, qt[:, :, None])[..., 0]
    if renorm:  # unit vectors: cosine order (= l2 / dot order) after renormalising
        norms = np.sqrt(np.einsum("bmd,bmd->bm", ct, ct))
        return np.divide(dots, norms, out=np.full_like(dots, -np.inf), where=norms > 0)
    if metric == "l2":
        return 2 * dots - np.einsum("bmd,bmd->bm", ct, ct)
    return dots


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
    targets: np.ndarray | None = None,
) -> list[CellResult]:
    """`targets[i]`: the corpus row query i should find (its own chunk), or -1; gives the
    own-question hit rate per setting."""
    k = exact.k
    exact_idx = exact.indices
    finite = np.isfinite(exact.scores)
    n_exact = finite.sum(axis=1)
    kth = np.where(
        n_exact > 0, exact.scores[np.arange(len(n_exact)), np.maximum(n_exact - 1, 0)], 0
    )
    eps = tolerance(metric, exact.scores, tol)

    queries = np.asarray(queries, np.float32)
    n_q, dim = queries.shape
    q_norm = np.linalg.norm(queries, axis=1)
    q_sq = q_norm**2
    cells = list(lists)
    depth = max((lists[c][0].shape[1] for c in cells), default=0)
    plans = {c: OVERSAMPLES if c.precision in RESCORED else (1,) for c in cells}
    acc = {(c, o): [0, 0, 0, 0, 0] for c in cells for o in plans[c]}  # strict, tol, own hits
    has_target = None if targets is None else np.asarray(targets, np.int64)

    per_query_bytes = max(1, len(cells) * depth * dim * 4 + 4 * depth * dim * 4)
    q_batch = int(max(1, min(n_q, max_block_mb * 2**20 // per_query_bytes)))
    for q0 in range(0, n_q, q_batch):
        q1 = min(n_q, q0 + q_batch)
        cand = [lists[c][0][q0:q1] for c in cells]
        uniq = np.unique(np.concatenate([a.ravel() for a in cand]))
        uniq = uniq[uniq >= 0]
        if len(uniq) == 0:  # nothing shortlisted (e.g. every row unusable): all misses
            uniq = np.zeros(1, np.int64)
        rows = np.asarray(corpus[uniq], np.float32)
        if not np.isfinite(rows).all():
            rows = np.where(np.isfinite(rows), rows, 0.0).astype(np.float32)
        row_sq = np.einsum("nd,nd->n", rows, rows)
        row_norm = np.sqrt(row_sq)
        sl = slice(q0, q1)
        q = queries[sl]
        for cell, idx in zip(cells, cand, strict=True):
            missing = idx < 0
            pos = np.searchsorted(uniq, np.where(missing, uniq[0], idx))
            c = rows[pos]  # [b, m, dim]: this cell's candidates only
            if metric == "l1":
                full = -np.abs(c - q[:, None, :]).sum(axis=2)
            else:
                dots = np.matmul(c, q[:, :, None])[..., 0]
                if metric == "cosine":
                    denom = row_norm[pos] * q_norm[sl, None]
                    full = np.divide(dots, denom, out=np.zeros_like(dots), where=denom > 0)
                elif metric == "dot":
                    full = dots
                else:  # l2: -|c - q|^2
                    full = 2 * dots - row_sq[pos] - q_sq[sl, None]
            resc = _rescore_order(c, q, cell.dims, dim, renorm, metric, full)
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
                if has_target is not None:
                    tg = has_target[sl]
                    a[4] += int(((f_idx == tg[:, None]).any(axis=1) & (tg >= 0)).sum())
        if progress:
            progress(q1, n_q)

    n_targets = int((has_target >= 0).sum()) if has_target is not None else 0
    return [
        CellResult(
            c,
            o,
            a[0] / a[1] if a[1] else 1.0,
            a[2] / a[3] if a[3] else 1.0,
            a[4] / n_targets if n_targets else None,
        )
        for (c, o), a in acc.items()
    ]
