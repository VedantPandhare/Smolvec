"""F4: hub chunks, split into bad hubs (retrieved by unrelated queries) and popular chunks.

A chunk is a hub when its k-occurrence N_k (how many query top-k lists include it) is
both statistically significant under Poisson(lambda = Q*k/N) with a Bonferroni correction,
and at least `ratio` times the average. High-dimensional data always has some natural
hubness; the ratio keeps it from being reported as a problem.
"""

from __future__ import annotations

import math
import re

import numpy as np
from scipy.stats import poisson, skew

from smolvec.checks.base import CheckResult, Finding
from smolvec.engine.neighbours import NeighbourSet

_BOILERPLATE = re.compile(
    r"cookie|copyright|all rights reserved|privacy policy|terms of (use|service)|"
    r"subscribe|sign in|log in|navigation|menu|click here",
    re.IGNORECASE,
)
# Bad hub: the queries that retrieve it are about as similar to each other as random
# query pairs, i.e. less than halfway from "random" to "true neighbours".
TOPICALITY_CUT = 0.5


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n > 0, n, 1.0)


def _mean_pairwise(u: np.ndarray) -> float:
    """Mean cosine over distinct pairs of unit rows, in O(n * d)."""
    n = len(u)
    if n < 2:
        return 1.0
    total = u.sum(axis=0)
    return float((total @ total - n) / (n * (n - 1)))


def _neighbour_similarity(qv: np.ndarray, ns: NeighbourSet, corpus: np.ndarray) -> float:
    """Mean cosine between a query and its top-k neighbours (sampled)."""
    take = np.arange(min(len(qv), 500))
    sims = []
    for i in take:
        nb = ns.indices[i][ns.indices[i] >= 0]
        if len(nb):
            vecs = _unit(np.asarray(corpus[np.sort(nb)], np.float64))
            sims.append(float((vecs @ qv[i]).mean()))
    return float(np.mean(sims)) if sims else 1.0


def threshold_count(
    n_queries: int, k: int, n_valid: int, alpha: float, min_count: int, ratio: float
) -> int:
    """Smallest k-occurrence that is flagged."""
    lam = n_queries * k / max(n_valid, 1)
    significant = int(poisson.isf(alpha / max(n_valid, 1), lam)) + 1 if lam > 0 else 1
    return max(min_count, math.ceil(ratio * lam), significant)


def check_hubs(
    ids: list[str],
    neighbours: NeighbourSet,
    corpus: np.ndarray,
    valid: np.ndarray,
    query_vectors: np.ndarray,
    *,
    texts: list[str | None] | None = None,
    alpha: float = 1e-4,
    min_count: int = 5,
    ratio: float = 10.0,
    max_retrievers: int = 2000,
) -> CheckResult:
    ns = neighbours
    n, q, k = len(ids), len(ns.query_rows), ns.k
    n_valid = int(valid.sum())
    flat = ns.indices[ns.indices >= 0]
    counts = np.bincount(flat, minlength=n)
    lam = q * k / max(n_valid, 1)
    cut = threshold_count(q, k, n_valid, alpha, min_count, ratio)
    hub_rows = np.flatnonzero(counts >= cut)
    hub_rows = hub_rows[np.argsort(-counts[hub_rows])]

    # Baselines for "how related are the queries that retrieve a chunk":
    # random query pairs (unrelated) vs a query and its own neighbours (one topic).
    qv = _unit(query_vectors)
    random_sim = _mean_pairwise(qv)
    neighbour_sim = _neighbour_similarity(qv, ns, corpus)

    mean_dir = _unit(np.asarray(corpus[valid][:100_000], np.float64).mean(0, keepdims=True))[0]
    sample = np.flatnonzero(valid)[:100_000]
    centroid_sims = _unit(np.asarray(corpus[sample], np.float64)) @ mean_dir
    centroid_p99 = float(np.percentile(centroid_sims, 99)) if len(sample) else 1.0
    lengths = [len(t) for t in texts if t] if texts else []
    median_len = float(np.median(lengths)) if lengths else 0.0

    findings = []
    bad = popular = 0
    for row in hub_rows:
        retrieving = np.flatnonzero((ns.indices == row).any(axis=1))[:max_retrievers]
        together = _mean_pairwise(qv[retrieving])
        span = neighbour_sim - random_sim
        topicality = (together - random_sim) / span if span > 1e-6 else 1.0
        is_bad = topicality < TOPICALITY_CUT
        fraction = counts[row] / max(q, 1)
        causes = []
        vec = np.asarray(corpus[row], np.float64)
        if np.linalg.norm(vec) > 0 and float(_unit(vec[None])[0] @ mean_dir) >= centroid_p99:
            causes.append("near the centre of the whole index")
        text = texts[row] if texts else None
        if text:
            if median_len and len(text) < 0.25 * median_len:
                causes.append("very short chunk")
            if median_len and len(text) > 4 * median_len:
                causes.append("very long chunk")
            if _BOILERPLATE.search(text):
                causes.append("possible boilerplate text")
        evidence = {
            "k_occurrence": int(counts[row]),
            "expected": round(lam, 4),
            "times_expected": round(float(counts[row] / lam), 1) if lam else None,
            "share_of_queries": round(float(fraction), 4),
            "retrieving_queries_similarity": round(together, 4),
            "random_query_similarity": round(random_sim, 4),
            "neighbour_similarity": round(neighbour_sim, 4),
            "topicality": round(float(topicality), 3),
            "likely_causes": causes,
        }
        if is_bad:
            bad += 1
            findings.append(
                Finding(
                    "hubs",
                    "bad_hub",
                    [ids[row]],
                    "high" if fraction >= 0.05 else "medium",
                    evidence,
                    "This chunk shows up for unrelated questions and pushes better results "
                    "down. Delete or rewrite it (often boilerplate), or down-weight hubs with "
                    "a hub-dampening re-ranker.",
                )
            )
        else:
            popular += 1
            findings.append(
                Finding(
                    "hubs",
                    "popular_chunk",
                    [ids[row]],
                    "low",
                    evidence,
                    "No action needed: retrieved often, but by queries on one topic.",
                )
            )
    valid_counts = counts[valid]
    summary = {
        "queries": q,
        "k": k,
        "expected_k_occurrence": round(lam, 4),
        "flag_threshold": cut,
        "smallest_detectable_share": round(cut / max(q, 1), 5),
        "k_occurrence_skewness": round(float(skew(valid_counts)), 3) if n_valid > 2 else 0.0,
        "bad_hubs": bad,
        "popular_chunks": popular,
    }
    notes = [
        f"A chunk is flagged when it appears in at least {cut} of {q:,} top-{k} lists "
        f"({ratio:g}x the average, and significant at p < {alpha:g} after correction)."
    ]
    return CheckResult("hubs", summary, findings, notes)
