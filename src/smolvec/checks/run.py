"""Run the vector-only checks (F2, F3, F4, F8) on a snapshot, sharing one neighbour search."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from smolvec.checks.base import CheckResult
from smolvec.checks.broken import check_broken
from smolvec.checks.duplicates import check_duplicates
from smolvec.checks.hubs import check_hubs
from smolvec.checks.mixed_model import check_mixed_model
from smolvec.engine.lsh import near_duplicate_pairs
from smolvec.engine.neighbours import exact_search
from smolvec.preflight import SMALL_MAX_BYTES, vector_bytes
from smolvec.sampling import pick_queries
from smolvec.snapshot import Snapshot

BASE_QUERIES = 5000
MAX_AUTO_QUERIES = 20_000
Progress = Callable[[str, int, int], None]


@dataclass
class VectorCheckOptions:
    queries: int | None = None  # None: automatic (SPEC §5.6)
    k: int = 10
    max_block_mb: int = 256
    full_dedup: bool = False
    duplicate_cosine: float = 0.98
    hub_p_value: float = 1e-4
    hub_min_count: int = 5
    hub_ratio: float = 10.0
    # real query vectors (from a query log): hubs are then measured on them (query source: log)
    log_queries: np.ndarray | None = None


@dataclass
class Checkup:
    snapshot: str
    context: dict[str, Any]
    results: list[CheckResult] = field(default_factory=list)
    # The shared exact search, for later stages (Shrink); not part of the JSON output.
    search: dict[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot": self.snapshot,
            "context": self.context,
            "results": [r.to_dict() for r in self.results],
        }


def auto_queries(n_valid: int, dim: int, requested: int | None = None) -> int:
    """5,000 queries; more for medium indexes so faint hubs stay detectable."""
    if requested:
        return min(requested, n_valid)
    q = BASE_QUERIES
    volume = vector_bytes(n_valid, dim)
    if volume > SMALL_MAX_BYTES:
        q = min(MAX_AUTO_QUERIES, int(BASE_QUERIES * volume / SMALL_MAX_BYTES))
    return min(q, n_valid)


def search_passes(metric: str) -> int:
    """How many full-corpus searches the checks need (duplicates always use cosine)."""
    return 1 if metric == "cosine" else 2


def run_vector_checks(
    snap: Snapshot, opts: VectorCheckOptions | None = None, progress: Progress | None = None
) -> Checkup:
    opts = opts or VectorCheckOptions()
    meta = snap.meta
    vectors = snap.vectors
    ids = snap.ids
    texts = snap.texts()
    metadata = snap.metadata()

    broken, health = check_broken(vectors, ids)
    valid = health.valid
    valid_rows = np.flatnonzero(valid)
    n_q = auto_queries(len(valid_rows), meta.dim, opts.queries)
    q_rows = valid_rows[pick_queries([ids[r] for r in valid_rows], n_q)]
    queries = np.asarray(vectors[q_rows], np.float32)

    def stage(name: str) -> Callable[[int, int], None] | None:
        return (lambda done, total: progress(name, done, total)) if progress else None

    ns_metric = exact_search(
        vectors,
        queries,
        opts.k,
        meta.metric,
        query_rows=q_rows,
        valid=valid,
        max_block_mb=opts.max_block_mb,
        progress=stage(f"Searching ({meta.metric})"),
    )
    if meta.metric == "cosine":
        ns_cos = ns_metric
    else:
        ns_cos = exact_search(
            vectors,
            queries,
            opts.k,
            "cosine",
            query_rows=q_rows,
            valid=valid,
            max_block_mb=opts.max_block_mb,
            progress=stage("Searching (cosine, duplicates)"),
        )
    pairs = None
    if opts.full_dedup:
        if progress:
            progress("Comparing every chunk (--full-dedup)", 0, 1)
        pairs = near_duplicate_pairs(vectors, valid, opts.duplicate_cosine)

    def cosine_of_pair(i: int, j: int) -> float:
        a, b = np.asarray(vectors[i], np.float64), np.asarray(vectors[j], np.float64)
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

    duplicates = check_duplicates(
        ids,
        ns_cos,
        len(valid_rows),
        opts.duplicate_cosine,
        texts=texts,
        full_pairs=pairs,
        cosine_of_pair=cosine_of_pair,
    )
    hub_ns, hub_queries, hub_source = ns_metric, queries, "pseudo"
    if opts.log_queries is not None:
        lq = np.asarray(opts.log_queries, np.float32)
        lq = lq[np.isfinite(lq).all(axis=1)]
        if len(lq):
            hub_queries, hub_source = lq, "log"
            hub_ns = exact_search(
                vectors,
                lq,
                opts.k,
                meta.metric,
                valid=valid,
                max_block_mb=opts.max_block_mb,
                progress=stage("Searching (query log)"),
            )
    hubs = check_hubs(
        ids,
        hub_ns,
        vectors,
        valid,
        hub_queries,
        texts=texts,
        alpha=opts.hub_p_value,
        min_count=opts.hub_min_count,
        ratio=opts.hub_ratio,
    )
    if hub_source == "log":
        hubs.notes.append(f"query source: log ({len(hub_queries):,} queries from your log).")
    else:
        hubs.notes.append(
            "query source: pseudo (chunk vectors used as queries). Real queries may behave "
            "differently, especially for models with separate query and document modes."
        )
    mixed = check_mixed_model(ids, vectors, valid, metadata)
    results = [broken, duplicates, hubs, mixed]

    if meta.mode == "within":
        label = f"within-sample estimate (p = {meta.sample_p:.1%})"
        bias = {
            "broken": "counts cover the sample only",
            "duplicates": "duplicates are undercounted (both copies must be sampled, ~p^2)",
            "hubs": "hub counts are unreliable when only part of the index is searched",
            "mixed_model": "group sizes cover the sample only",
        }
        for r in results:
            r.notes.insert(0, f"{label}: {bias[r.check]}.")
    if not meta.complete:
        for r in results:
            r.notes.insert(0, f"Snapshot is incomplete ({meta.note}).")

    context = {
        "metric": meta.metric,
        "mode": meta.mode,
        "sample_p": meta.sample_p,
        "chunks": meta.count,
        "usable_chunks": int(len(valid_rows)),
        "source_chunks": meta.source_count,
        "queries": int(n_q),
        "query_source": hub_source,
        "k": opts.k,
        "full_dedup": opts.full_dedup,
    }
    search = {"neighbours": ns_metric, "query_rows": q_rows, "valid": valid}
    return Checkup(meta.name, context, results, search)
