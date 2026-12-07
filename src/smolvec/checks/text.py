"""Text-based checks: the own-question test (F5) behind the embedder verification gate."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from smolvec.checks.base import CheckResult
from smolvec.checks.reachability import (
    K_MAX,
    check_reachability,
    reach_sample,
    reachability_estimate,
)
from smolvec.embedders.base import Embedder
from smolvec.embedders.verify import FAILED, Verification
from smolvec.questions.resolve import Factory, QuestionSet, WriterPlan, write_questions
from smolvec.snapshot import Snapshot

Progress = Callable[[str, int, int], None]


@dataclass
class TextCheckOptions:
    reachability_chunks: int = 500
    k: int = 10
    k_max: int = K_MAX
    duplicate_cosine: float = 0.98
    max_block_mb: int = 256


@dataclass
class TextOutcome:
    result: CheckResult
    questions: QuestionSet | None = None
    rows: np.ndarray | None = None  # sampled chunk rows, aligned with question_vectors
    question_vectors: np.ndarray | None = None  # NaN rows: no question
    query_source: str | None = None  # "generated" | "sentence"


def _bad_hub_rows(checkup: Any, ids: list[str]) -> set[int]:
    pos = {c: i for i, c in enumerate(ids)}
    out = set()
    for r in getattr(checkup, "results", []):
        if r.check == "hubs":
            for f in r.findings:
                if f.kind == "bad_hub":
                    out |= {pos[c] for c in f.chunk_ids if c in pos}
    return out


def run_reachability(
    snap: Snapshot,
    checkup: Any,
    *,
    embedder: Embedder | None,
    verification: Verification | None,
    plan: WriterPlan | None,
    factory: Factory | None,
    log_hits: np.ndarray | None = None,
    opts: TextCheckOptions | None = None,
    cache_dir: Path | None = None,
    progress: Progress | None = None,
    rows: np.ndarray | None = None,
) -> TextOutcome:
    """`rows`: test these chunks instead of an id-hash sample (diff: the same matched chunks
    in both snapshots)."""
    opts = opts or TextCheckOptions()
    meta = snap.meta
    ids = snap.ids
    search = getattr(checkup, "search", {}) or {}
    valid = search.get("valid")
    if valid is None:
        valid = np.isfinite(np.asarray(snap.vectors)).all(axis=1)

    if embedder is None:
        ns = search.get("neighbours")
        if ns is None:
            return TextOutcome(
                CheckResult(
                    "reachability",
                    {"status": "skipped"},
                    [],
                    ["No embedder and no neighbour search to estimate from."],
                )
            )
        res = reachability_estimate(ids, ns, valid, meta.mode)
        res.notes.append("embedder: none (offline). Own-question test skipped.")
        return TextOutcome(res)

    if verification is not None and not verification.usable:
        return TextOutcome(
            CheckResult(
                "reachability",
                {"status": FAILED, "verification": verification.to_dict()},
                [],
                [
                    FAILED + ". Likely causes:",
                    *verification.causes,
                    "The vector-only checks above are unaffected.",
                ],
            )
        )
    texts = snap.texts()
    if not texts or not any(texts):
        return TextOutcome(
            CheckResult(
                "reachability",
                {"status": "skipped: no stored chunk text"},
                [],
                ["The own-question test needs chunk text; this index stores none."],
            )
        )
    assert plan is not None and factory is not None
    if rows is None:
        rows = reach_sample(ids, valid, texts, opts.reachability_chunks)
    chunk_texts = [str(texts[r]) for r in rows]
    qs = write_questions(plan, chunk_texts, factory, cache_dir=cache_dir, progress=progress)
    have = [i for i, q in enumerate(qs.questions) if q]
    qv = np.full((len(rows), meta.dim), np.nan, np.float32)
    if have:
        if progress:
            progress("Embedding questions", 0, len(have))
        got = embedder.embed_queries([qs.questions[i] for i in have])  # type: ignore[misc]
        qv[have] = got
        if progress:
            progress("Embedding questions", len(have), len(have))
    source = "sentence" if qs.label else "generated"
    labels = [x for x in ((verification.label if verification else None), qs.label) if x]
    res = check_reachability(
        ids,
        snap.vectors,
        valid,
        meta.metric,
        texts,
        rows,
        qv,
        questions=qs.questions,
        query_source=source,
        labels=labels,
        bad_hub_rows=_bad_hub_rows(checkup, ids),
        log_hits=log_hits,
        model_name=getattr(embedder, "name", ""),
        k=opts.k,
        k_max=opts.k_max,
        duplicate_cosine=opts.duplicate_cosine,
        max_block_mb=opts.max_block_mb,
        notes=qs.notes,
    )
    res.summary["questions_by_writer"] = qs.by_writer
    res.summary["embedder"] = getattr(embedder, "name", "")
    if verification is not None:
        res.summary["verification"] = verification.to_dict()
    if meta.mode == "within":
        res.notes.insert(
            0,
            "within-sample estimate: questions search the sample only, so chunks look easier "
            "to reach than in the full index.",
        )
    return TextOutcome(res, qs, rows, qv, source)
