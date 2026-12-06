"""Exact brute-force nearest neighbours: the reference every engine is tested against."""

from __future__ import annotations

import numpy as np


def scores(corpus: np.ndarray, queries: np.ndarray, metric: str) -> np.ndarray:
    """Similarity of every query to every corpus row, shape [Q, N]. Higher means closer."""
    corpus = np.asarray(corpus, dtype=np.float64)
    queries = np.asarray(queries, dtype=np.float64)
    if metric == "cosine":
        corpus = corpus / np.linalg.norm(corpus, axis=1, keepdims=True)
        queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)
        return queries @ corpus.T
    if metric == "dot":
        return queries @ corpus.T
    if metric == "l2":
        sq = (queries**2).sum(1)[:, None] + (corpus**2).sum(1)[None, :] - 2 * queries @ corpus.T
        return -sq
    raise ValueError(f"unknown metric {metric!r}")


def top_k(
    corpus: np.ndarray,
    queries: np.ndarray,
    k: int,
    metric: str,
    exclude: np.ndarray | None = None,
) -> np.ndarray:
    """Row indices of the k closest corpus rows per query, best first.

    `exclude[i]` is a corpus row that query i must not return (e.g. the query itself).
    """
    s = scores(corpus, queries, metric)
    if exclude is not None:
        s[np.arange(len(s)), exclude] = -np.inf
    return np.argsort(-s, axis=1, kind="stable")[:, :k]
