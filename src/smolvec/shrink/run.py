"""Run F1 Shrink on a snapshot (SPEC §5.4)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from smolvec.checks.base import CheckResult, Finding, wilson_interval
from smolvec.checks.broken import vector_health
from smolvec.engine.neighbours import NeighbourSet, exact_search
from smolvec.preflight import SEARCH_GFLOPS, human_bytes
from smolvec.sampling import pick_queries
from smolvec.shrink.configs import Target
from smolvec.shrink.grid import Cell, default_grid
from smolvec.shrink.overlap import CellResult, evaluate
from smolvec.shrink.quantize import PRECISIONS, is_unit_length
from smolvec.shrink.recommend import Recommendation, ShrinkRow, make_rows, pareto, recommend
from smolvec.shrink.search import cell_ranges, shortlists
from smolvec.snapshot import Snapshot

Progress = Callable[[str, int, int], None]
_NORM_SAMPLE = 10_000


@dataclass
class ShrinkOptions:
    queries: int = 1000
    k: int = 10
    depth_factor: int = 8  # shortlist = depth_factor x k, enough for oversample 1/2/4/8
    target_overlap: float = 0.95
    # within mode: overlap can be off by ~4 points either way (SciFact, 2 models, 5 seeds), so the
    # recommendation needs target + margin there (owner decision 2026-12-07)
    within_margin: float = 0.04
    # pseudo-queries (chunk vectors as queries) overstated binary on SciFact/nomic by ~3
    # points vs real queries; same margin, not stacked (owner decision 2026-12-07)
    pseudo_margin: float = 0.04
    # pseudo (chunk vectors) | sentence (sentence-writer questions; keeps the pseudo margin)
    # | generated (LLM questions) | log (the user's query log): no margin for the last two
    query_source: str = "pseudo"
    overlap_tolerance: float = 1e-3
    max_block_mb: int = 256


QUERY_SOURCE_NOTES = {
    "pseudo": "query source: pseudo (chunk vectors used as queries). Real queries may behave "
    "differently, especially for models with separate query and document modes.",
    "sentence": "query source: sentence-writer questions ({n}); they reuse the chunks' own "
    "words, so they behave much like pseudo-queries.",
    "generated": "query source: generated questions ({n}, one per sampled chunk, written by an "
    "LLM and embedded with your model).",
    "log": "query source: log ({n} queries from your query log).",
}


@dataclass
class ShrinkOutcome:
    result: CheckResult
    rows: list[ShrinkRow]
    recommendation: Recommendation
    target: Target
    reused_search: bool


# Calibrated by scripts/bench_shrink.py (docs/benchmarks.md): the compressed search ran at
# ~23.5 GFLOP/s (each block is decoded for every cell), rescoring ~0.55 ms per query and
# cell at 768 dims. Conservative values, so the estimate errs on the long side.
SHRINK_GFLOPS = 18.0
RESCORE_SECONDS = 7e-4  # per query x cell, at 768 dims


def estimate_shrink_seconds(
    n: int, dim: int, queries: int, source_type: str, reuse: bool = False
) -> float:
    """Rough time: one compressed scan per grid cell at its own dims, rescoring, and the
    exact search unless `smolvec check` already ran it."""
    cells = default_grid(dim, source_type)
    seconds = sum(2.0 * n * c.dims * queries for c in cells) / (SHRINK_GFLOPS * 1e9)
    seconds += RESCORE_SECONDS * queries * len(cells) * dim / 768
    if not reuse:
        seconds += 2.0 * n * dim * queries / (SEARCH_GFLOPS * 1e9)
    return seconds + n / 2e6


def _reuse(checkup: Any, q_rows: np.ndarray, k: int, metric: str) -> NeighbourSet | None:
    search = getattr(checkup, "search", None) or {}
    ns: NeighbourSet | None = search.get("neighbours")
    if ns is None or ns.k != k or ns.metric != metric:
        return None
    rows = np.asarray(search["query_rows"])
    pos = np.searchsorted(rows, q_rows)
    if (pos >= len(rows)).any() or not np.array_equal(rows[pos], q_rows):
        return None
    return NeighbourSet(q_rows, ns.indices[pos], ns.scores[pos], ns.metric)


def _unit_length(vectors: np.ndarray, valid_rows: np.ndarray) -> bool:
    take = valid_rows
    if len(take) > _NORM_SAMPLE:
        take = take[np.linspace(0, len(take) - 1, _NORM_SAMPLE).astype(np.int64)]
    sample = np.asarray(vectors[take], np.float64)
    return is_unit_length(np.linalg.norm(sample, axis=1))


def _sort_key(r: ShrinkRow) -> tuple:
    return (-r.cell.dims, PRECISIONS.index(r.cell.precision), r.oversample)


def measure(
    corpus: np.ndarray,
    queries: np.ndarray,
    metric: str,
    cells: Sequence[Cell],
    opts: ShrinkOptions,
    *,
    renorm: bool,
    query_rows: np.ndarray | None = None,
    valid: np.ndarray | None = None,
    exact: NeighbourSet | None = None,
    progress: Progress | None = None,
    targets: np.ndarray | None = None,
) -> list[CellResult]:
    """Overlap for every cell: exact search (unless given), shortlists, rescoring."""

    def stage(name: str) -> Callable[[int, int], None] | None:
        return (lambda done, total: progress(name, done, total)) if progress else None

    if exact is None:
        exact = exact_search(
            corpus,
            queries,
            opts.k,
            metric,
            query_rows=query_rows,
            valid=valid,
            max_block_mb=opts.max_block_mb,
            progress=stage("Shrink: exact search"),
        )
    lists = shortlists(
        corpus,
        queries,
        cells,
        metric,
        depth=opts.depth_factor * opts.k,
        ranges=cell_ranges(corpus, cells, renorm, valid=valid),
        renorm=renorm,
        query_rows=query_rows,
        valid=valid,
        max_block_mb=opts.max_block_mb,
        progress=stage("Shrink: compressed search"),
    )
    return evaluate(
        corpus,
        queries,
        exact,
        lists,
        metric,
        renorm,
        tol=opts.overlap_tolerance,
        max_block_mb=opts.max_block_mb,
        progress=stage("Shrink: rescoring"),
        targets=targets,
    )


def run_shrink(
    snap: Snapshot,
    opts: ShrinkOptions | None = None,
    *,
    checkup: Any = None,
    progress: Progress | None = None,
    queries: np.ndarray | None = None,
    targets: np.ndarray | None = None,
) -> ShrinkOutcome:
    """`queries`: real query vectors (log or generated questions) instead of chunk vectors;
    `targets[i]`: the chunk question i was written for (-1 for log queries)."""
    opts = opts or ShrinkOptions()
    meta = snap.meta
    vectors, ids, metric = snap.vectors, snap.ids, meta.metric
    search = getattr(checkup, "search", None) or {}
    valid = search.get("valid")
    if valid is None:
        valid = vector_health(vectors)[0].valid
    valid_rows = np.flatnonzero(valid)
    if queries is None:
        n_q = min(opts.queries, len(valid_rows))
        q_rows = valid_rows[pick_queries([ids[r] for r in valid_rows], n_q)]
        queries = np.asarray(vectors[q_rows], np.float32)
        exact = _reuse(checkup, q_rows, opts.k, metric) if checkup is not None else None
    else:
        queries = np.asarray(queries, np.float32)
        queries = queries[np.isfinite(queries).all(axis=1)][: opts.queries]
        if targets is not None:
            targets = np.asarray(targets, np.int64)[: len(queries)]
        n_q = len(queries)
        q_rows = np.full(n_q, -1, np.int64)  # external queries: nothing to exclude
        exact = None
    reused = exact is not None
    renorm = metric == "cosine" or _unit_length(vectors, valid_rows)
    cells = default_grid(meta.dim, meta.source_type)
    results = measure(
        vectors,
        queries,
        metric,
        cells,
        opts,
        renorm=renorm,
        query_rows=q_rows,
        valid=valid,
        exact=exact,
        progress=progress,
        targets=targets,
    )
    n_vectors = max(meta.source_count, meta.count)
    rows = sorted(make_rows(results, n_vectors, meta.dim), key=_sort_key)
    margin = 0.0
    if meta.mode == "within":
        margin = max(margin, opts.within_margin)
    if opts.query_source in ("pseudo", "sentence"):
        margin = max(margin, opts.pseudo_margin)
    required = min(1.0, opts.target_overlap + margin)
    rec = recommend(rows, required)
    target = Target(
        metric,
        meta.dim,
        renorm,
        meta.source_type,
        meta.collection or "items",
    )
    result = _result(meta, rows, rec, n_q, opts, renorm)
    return ShrinkOutcome(result, rows, rec, target, reused)


def _result(meta, rows, rec, n_q, opts, renorm) -> CheckResult:
    row = rec.row
    lo, hi = wilson_interval(round(row.tolerant * n_q), n_q)
    summary: dict[str, Any] = {
        "queries": n_q,
        "k": opts.k,
        "target_overlap": opts.target_overlap,
        "required_overlap": rec.target,  # target + margin (within mode / pseudo-queries)
        "overlap_tolerance": opts.overlap_tolerance,
        "query_source": opts.query_source,
        "recommended": {**row.to_dict(), "met_target": rec.met},
        "pareto": [f"{r.cell.label} x{r.oversample}" for r in pareto(rows)],
        "grid": [r.to_dict() for r in rows],
    }
    findings = []
    if rec.met and row.relative_size < 1:
        saving = 1 - row.relative_size
        evidence = {
            "setting": f"{row.cell.label}, oversample {row.oversample}",
            "overlap_at_10": round(row.tolerant, 4),
            "overlap_at_10_strict": round(row.strict, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "memory_saving": f"{saving:.0%}",
            "memory_before": human_bytes(rows[0].memory_bytes),
            "memory_after": human_bytes(row.memory_bytes),
            "originals_on_disk": human_bytes(row.originals_on_disk_bytes)
            if row.originals_on_disk_bytes
            else None,
            "rebuild_required": row.cell.dims < meta.dim or row.cell.precision == "float16",
        }
        fix = (
            f"Store vectors as {row.cell.label}"
            + (
                f" and rescore {row.oversample}x candidates with the originals"
                if row.oversample > 1
                else ""
            )
            + ". Config files are in fixes/compression_config.*; review and apply them yourself."
        )
        findings.append(
            Finding(
                "shrink",
                "compression_opportunity",
                [],
                "high" if lo >= rec.target and n_q >= 1000 and meta.mode == "full" else "medium",
                evidence,
                fix,
            )
        )

    notes = []
    if not rec.met:
        notes.append(
            f"No setting kept {rec.target:.0%} of top-{opts.k} results; keep the current setting."
        )
    elif row.relative_size >= 1:
        notes.append("The original setting is already the cheapest one that meets the target.")
    truncated = [r for r in rows if r.cell.precision == "float32" and r.cell.dims < meta.dim]
    if truncated:
        biggest = max(truncated, key=lambda r: r.cell.dims)
        if biggest.tolerant < 0.9:
            notes.append(
                f"Cutting dimensions loses many results ({biggest.tolerant:.0%} kept at "
                f"{biggest.cell.dims} dims): the model does not look Matryoshka-trained. "
                "Prefer lower precision over fewer dimensions."
            )
        else:
            notes.append(
                "Fewer dimensions only work for Matryoshka-trained models; the numbers above "
                "measure the loss either way."
            )
    if meta.source_type == "pinecone":
        notes.append(
            "Pinecone stores float32 only: just the dimension rows apply, and using fewer "
            "dimensions needs a new index and a re-upload."
        )
    if meta.metric in ("dot", "l2") and not renorm:
        notes.append(
            "Binary codes approximate angles; on vectors that are not unit length "
            f"({meta.metric}) binary can lose more than these numbers suggest."
        )
    notes.append(
        f"Overlap@{opts.k}: share of the exact top-{opts.k} kept. A result within "
        f"{opts.overlap_tolerance:g} of the {opts.k}th score counts as kept (near-ties and "
        "identical chunks). Memory counts vectors only; index structures come on top."
    )
    notes.append(QUERY_SOURCE_NOTES[opts.query_source].format(n=n_q))
    if rec.target > opts.target_overlap:
        why = []
        if opts.query_source in ("pseudo", "sentence"):
            why.append("pseudo-queries can overstate binary settings (by ~3 points on real data)")
        if meta.mode == "within":
            why.append("within-mode numbers can be off by ~4 points either way")
        notes.append(
            f"The recommendation needs {rec.target:.0%} instead of {opts.target_overlap:.0%}: "
            + "; ".join(why)
            + "."
        )
    if meta.mode == "within":
        notes.insert(
            0,
            f"within-sample estimate (p = {meta.sample_p:.1%}): Shrink numbers can be off by "
            "about 4 points either way (on real data, oversampled settings looked better and "
            "dimension cuts worse than on the full index).",
        )
    if not meta.complete:
        notes.insert(0, f"Snapshot is incomplete ({meta.note}).")
    return CheckResult("shrink", summary, findings, notes)
