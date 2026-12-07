"""One pass over the corpus that builds a compressed-score shortlist for every grid cell.

Each corpus block is truncated (and renormalised when asked) and decoded at every
precision; each cell keeps a running top-`depth` by its compressed score. Queries stay
float32 (asymmetric, as FAISS scalar quantizers and Qdrant scalar quantization do),
except for binary, where queries are binarised too and the score is the +-1 product
(= dims - 2 * Hamming distance).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np

from smolvec.engine.neighbours import _Block, _block_scores, _merge
from smolvec.shrink.grid import Cell
from smolvec.shrink.quantize import Int8Ranges, decode, truncate

_SCORE_BYTES = 16  # per score cell, with temporaries (as in engine.neighbours)
_MAX_QUERY_BATCH = 1024
INT8_FIT_ROWS = 100_000


def _usable_rows(corpus: np.ndarray, valid: np.ndarray | None, limit: int) -> np.ndarray:
    rows = np.arange(len(corpus)) if valid is None else np.flatnonzero(valid)
    if len(rows) > limit:
        rows = rows[np.linspace(0, len(rows) - 1, limit).astype(np.int64)]
    return rows


def cell_ranges(
    corpus: np.ndarray,
    cells: Sequence[Cell],
    renorm: bool,
    *,
    valid: np.ndarray | None = None,
    sample: int = INT8_FIT_ROWS,
) -> dict[int, Int8Ranges]:
    """int8 ranges for each truncated size that has an int8 cell, from up to `sample` rows."""
    dims = sorted({c.dims for c in cells if c.precision == "int8"})
    if not dims:
        return {}
    rows = _usable_rows(corpus, valid, sample)
    base = np.asarray(corpus[np.sort(rows)], np.float32)
    return {d: Int8Ranges.fit(truncate(base, d, renorm)) for d in dims}


def _cell_metric(cell: Cell, metric: str) -> str:
    if cell.precision == "binary":
        return "dot"
    return "dot" if metric == "cosine" else metric  # cosine data is already unit length


def shortlists(
    corpus: np.ndarray,
    queries: np.ndarray,
    cells: Sequence[Cell],
    metric: str,
    *,
    depth: int,
    ranges: Mapping[int, Int8Ranges],
    renorm: bool,
    query_rows: np.ndarray | None = None,
    valid: np.ndarray | None = None,
    max_block_mb: int = 256,
    progress: Callable[[int, int], None] | None = None,
) -> dict[Cell, tuple[np.ndarray, np.ndarray]]:
    """For each cell: (indices [Q, depth], compressed scores [Q, depth]), best first."""
    n, n_q = len(corpus), len(queries)
    rows = np.full(n_q, -1, np.int64) if query_rows is None else np.asarray(query_rows, np.int64)
    queries = np.asarray(queries, np.float32)
    prepared = {}
    for cell in cells:
        q = truncate(queries, cell.dims, renorm)
        if cell.precision == "binary":
            q = decode(q, "binary")
        prepared[cell] = np.ascontiguousarray(q)
    best = {
        c: (np.full((n_q, depth), -np.inf, np.float32), np.full((n_q, depth), -1, np.int64))
        for c in cells
    }
    if n == 0 or n_q == 0 or depth == 0 or not cells:
        return {c: (i, s) for c, (s, i) in best.items()}

    max_dims = max(c.dims for c in cells)
    q_batch = max(1, min(n_q, _MAX_QUERY_BATCH))
    budget = max_block_mb * 2**20
    c_batch = int(max(depth + 1, budget // (_SCORE_BYTES * q_batch + 12 * max_dims)))
    by_dims: dict[int, list[Cell]] = {}
    for c in cells:
        by_dims.setdefault(c.dims, []).append(c)

    for c0 in range(0, n, c_batch):
        c1 = min(n, c0 + c_batch)
        raw = np.asarray(corpus[c0:c1], np.float32)
        usable = np.isfinite(raw).all(axis=1)
        if metric == "cosine":
            usable &= np.linalg.norm(np.where(usable[:, None], raw, 0.0), axis=1) > 0
        if valid is not None:
            usable &= np.asarray(valid[c0:c1], bool)
        raw = np.where(usable[:, None], raw, 0.0).astype(np.float32)
        all_usable = bool(usable.all())
        rel = rows - c0
        own = np.flatnonzero((rel >= 0) & (rel < c1 - c0))
        for dims, group in by_dims.items():
            base = truncate(raw, dims, renorm)
            for cell in group:
                data = np.ascontiguousarray(decode(base, cell.precision, ranges.get(dims)))
                m = _cell_metric(cell, metric)
                sq = (data * data).sum(axis=1) if m == "l2" else None
                block = _Block(data, usable, sq, all_usable)
                bs, bi = best[cell]
                for q0 in range(0, n_q, q_batch):
                    q1 = min(n_q, q0 + q_batch)
                    s = _block_scores(prepared[cell][q0:q1], block, m)
                    mine = own[(own >= q0) & (own < q1)]
                    if len(mine):
                        s[mine - q0, rel[mine]] = -np.inf
                    _merge(bs[q0:q1], bi[q0:q1], s, c0, depth)
                del data, block
        if progress:
            progress(c1, n)

    out = {}
    for cell, (bs, bi) in best.items():
        order = np.argsort(-bs, axis=1, kind="stable")
        bs = np.take_along_axis(bs, order, axis=1)
        bi = np.take_along_axis(bi, order, axis=1)
        bi[~np.isfinite(bs)] = -1
        out[cell] = (bi, bs)
    return out
