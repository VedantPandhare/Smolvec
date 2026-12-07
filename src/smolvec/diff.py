"""F7 Snapshot diff and CI gate (SPEC §5.4)."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from smolvec.checks.base import CheckResult
from smolvec.checks.broken import vector_health
from smolvec.engine.neighbours import exact_search
from smolvec.sampling import pick_queries
from smolvec.shrink.overlap import tolerance
from smolvec.snapshot import Snapshot

MIN_ID_MATCH = 0.5  # below this, try content-hash matching (re-chunked / re-ided index)
CHANGED_COSINE = 0.999  # a matched vector below this is "changed"
MODEL_CHANGE_COSINE = 0.9  # unchanged text but vectors this far apart: different model
DIFF_QUERIES = 1000
_WS = re.compile(r"\s+")

Progress = Callable[[str, int, int], None]


def text_key(text: str | None) -> str | None:
    if text is None or not str(text).strip():
        return None
    norm = _WS.sub(" ", str(text).strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


@dataclass
class Matching:
    a_rows: np.ndarray  # matched pairs: A row i <-> B row j
    b_rows: np.ndarray
    method: str  # "id" | "content hash"
    n_a: int
    n_b: int

    @property
    def matched(self) -> int:
        return len(self.a_rows)

    @property
    def rate(self) -> float:
        """Share of the larger snapshot that was matched."""
        return self.matched / max(self.n_a, self.n_b, 1)


def match_snapshots(
    ids_a: Sequence[str],
    ids_b: Sequence[str],
    texts_a: Sequence[str | None] | None,
    texts_b: Sequence[str | None] | None,
) -> Matching:
    pos_b = {c: j for j, c in enumerate(ids_b)}
    pairs = [(i, pos_b[c]) for i, c in enumerate(ids_a) if c in pos_b]
    m = _pairs(pairs, "id", len(ids_a), len(ids_b))
    if m.rate >= MIN_ID_MATCH or not texts_a or not texts_b:
        return m
    # content hash: equal normalised text; duplicate texts are paired in order
    queue: dict[str, deque[int]] = defaultdict(deque)
    for j, t in enumerate(texts_b):
        k = text_key(t)
        if k is not None:
            queue[k].append(j)
    pairs = []
    for i, t in enumerate(texts_a):
        k = text_key(t)
        if k is not None and queue.get(k):
            pairs.append((i, queue[k].popleft()))
    by_text = _pairs(pairs, "content hash", len(ids_a), len(ids_b))
    return by_text if by_text.matched > m.matched else m


def _pairs(pairs: list[tuple[int, int]], method: str, n_a: int, n_b: int) -> Matching:
    arr = np.asarray(pairs, np.int64).reshape(-1, 2)
    return Matching(arr[:, 0], arr[:, 1], method, n_a, n_b)


def _cos_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    n = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide((a * b).sum(axis=1), n, out=np.zeros(len(a)), where=n > 0)


@dataclass
class DiffResult:
    summary: dict[str, Any]
    notes: list[str] = field(default_factory=list)
    gate: list[dict[str, Any]] = field(default_factory=list)

    @property
    def gate_failed(self) -> bool:
        return any(g["status"] == "fail" for g in self.gate)

    def to_dict(self) -> dict[str, Any]:
        return {"summary": self.summary, "notes": self.notes, "gate": self.gate}


def changes(a: Snapshot, b: Snapshot, m: Matching) -> tuple[dict[str, Any], bool, list[str]]:
    """Added/removed/changed counts, and whether the embedding model changed."""
    notes: list[str] = []
    ta, tb = a.texts(), b.texts()
    va, vb = a.vectors, b.vectors
    same_dim = a.meta.dim == b.meta.dim
    text_changed = np.zeros(m.matched, bool)
    if ta and tb and m.method == "id":
        text_changed = np.array(
            [text_key(ta[i]) != text_key(tb[j]) for i, j in zip(m.a_rows, m.b_rows, strict=True)]
        )
    vec_changed = np.zeros(m.matched, bool)
    cos = np.ones(m.matched)
    if same_dim and m.matched:
        for s in range(0, m.matched, 50_000):
            sl = slice(s, s + 50_000)
            ra, rb = np.asarray(va[m.a_rows[sl]]), np.asarray(vb[m.b_rows[sl]])
            same = ((ra == rb) | (np.isnan(ra) & np.isnan(rb))).all(axis=1)
            with np.errstate(invalid="ignore"):
                c = _cos_rows(ra, rb)
            cos[sl] = np.where(same, 1.0, np.nan_to_num(c, nan=0.0))
        vec_changed = cos < CHANGED_COSINE
    model_changed = not same_dim
    reason = f"dimensions differ ({a.meta.dim} vs {b.meta.dim})" if not same_dim else ""
    ma, mb = a.meta.embedding_model, b.meta.embedding_model
    if ma and mb and ma != mb:
        model_changed, reason = True, f"embedding model {ma} -> {mb}"
    same_text = ~text_changed
    if same_dim and same_text.any() and not model_changed:
        med = float(np.median(cos[same_text]))
        if med < MODEL_CHANGE_COSINE:
            model_changed = True
            reason = f"unchanged chunks' vectors differ (median cosine {med:.3f})"
    if model_changed:
        notes.append(
            f"The embedding model changed ({reason}): vectors aren't comparable, so the "
            "vector-to-vector numbers are skipped. Compare neighbour-free metrics instead."
        )
    changed = text_changed | (vec_changed & ~np.array(model_changed))
    summary = {
        "matching": {
            "method": m.method,
            "matched": m.matched,
            "rate": round(m.rate, 4),
        },
        "chunks_a": m.n_a,
        "chunks_b": m.n_b,
        "added": m.n_b - m.matched,
        "removed": m.n_a - m.matched,
        "changed": int(changed.sum()),
        "unchanged": int(m.matched - changed.sum()),
        "model_changed": model_changed,
    }
    return summary, model_changed, notes


def neighbour_overlap(
    a: Snapshot,
    b: Snapshot,
    m: Matching,
    *,
    queries: int = DIFF_QUERIES,
    k: int = 10,
    tol: float = 1e-3,
    max_block_mb: int = 256,
    progress: Progress | None = None,
) -> dict[str, Any] | None:
    """For sampled shared chunks: how much of A's top-k is still in B's top-k (tolerance-aware:
    an A neighbour counts if its score in B is within eps of B's k-th score)."""
    if m.matched == 0 or a.meta.metric != b.meta.metric:
        return None
    metric = a.meta.metric
    va, vb = a.vectors, b.vectors
    valid_a = vector_health(va)[0].valid
    valid_b = vector_health(vb)[0].valid
    ok = valid_a[m.a_rows] & valid_b[m.b_rows]
    pa, pb = m.a_rows[ok], m.b_rows[ok]
    if len(pa) == 0:
        return None
    ids_a = a.ids
    pick = pick_queries([ids_a[r] for r in pa], min(queries, len(pa)))
    qa, qb = pa[pick], pb[pick]

    def stage(name: str):
        return (lambda d, t: progress(name, d, t)) if progress else None

    ns_a = exact_search(
        va,
        np.asarray(va[qa], np.float32),
        k,
        metric,
        query_rows=qa,
        valid=valid_a,
        max_block_mb=max_block_mb,
        progress=stage("Diff: search A"),
    )
    q_b = np.asarray(vb[qb], np.float32)
    ns_b = exact_search(
        vb,
        q_b,
        k,
        metric,
        query_rows=qb,
        valid=valid_b,
        max_block_mb=max_block_mb,
        progress=stage("Diff: search B"),
    )
    a_to_b = np.full(len(ids_a), -1, np.int64)
    a_to_b[m.a_rows] = m.b_rows
    mapped = np.where(ns_a.indices >= 0, a_to_b[np.maximum(ns_a.indices, 0)], -1)
    eps = tolerance(metric, ns_b.scores, tol)
    kth = ns_b.scores[:, -1].astype(np.float64)
    per_query = np.zeros(len(qb))
    for i in range(len(qb)):
        rows = mapped[i][mapped[i] >= 0]
        n_exact = int((ns_a.indices[i] >= 0).sum())
        if n_exact == 0:
            per_query[i] = 1.0
            continue
        if len(rows) == 0:
            continue
        s = _scores(q_b[i], np.asarray(vb[rows], np.float64), metric)
        per_query[i] = min(int((s >= kth[i] - eps).sum()), n_exact) / n_exact
    return {
        "queries": int(len(qb)),
        "k": k,
        "mean": round(float(per_query.mean()), 4),
        "p10": round(float(np.percentile(per_query, 10)), 4),
        "p50": round(float(np.percentile(per_query, 50)), 4),
        "share_below_0_5": round(float((per_query < 0.5).mean()), 4),
    }


def _scores(q: np.ndarray, rows: np.ndarray, metric: str) -> np.ndarray:
    q = np.asarray(q, np.float64)
    if metric == "cosine":
        n = np.linalg.norm(rows, axis=1) * np.linalg.norm(q)
        return np.divide(rows @ q, n, out=np.zeros(len(rows)), where=n > 0)
    if metric == "dot":
        return rows @ q
    if metric == "l2":
        return -((rows - q) ** 2).sum(axis=1)
    return -np.abs(rows - q).sum(axis=1)


def _bad_hubs(results: Sequence[CheckResult]) -> set[str]:
    return {
        c
        for r in results
        if r.check == "hubs"
        for f in r.findings
        if f.kind == "bad_hub"
        for c in f.chunk_ids
    }


def check_deltas(
    a_results: Sequence[CheckResult],
    b_results: Sequence[CheckResult],
    a: Snapshot,
    b: Snapshot,
    m: Matching,
) -> dict[str, Any]:
    """Hub / duplicate / broken / mixed-model changes between two checkups."""
    by_a = {r.check: r for r in a_results}
    by_b = {r.check: r for r in b_results}
    hubs_a, hubs_b = _bad_hubs(a_results), _bad_hubs(b_results)
    b_to_a = {b.ids[j]: a.ids[i] for i, j in zip(m.a_rows, m.b_rows, strict=True)}
    new_hubs = sorted(h for h in hubs_b if b_to_a.get(h) not in hubs_a)
    out: dict[str, Any] = {
        "bad_hubs": {"a": len(hubs_a), "b": len(hubs_b), "new": len(new_hubs)},
        "new_hub_ids": new_hubs[:20],
    }
    if "duplicates" in by_a and "duplicates" in by_b:
        ra = by_a["duplicates"].summary["duplicate_rate"]
        rb = by_b["duplicates"].summary["duplicate_rate"]
        out["duplicate_rate"] = {"a": ra, "b": rb, "change": round(rb - ra, 6)}
    if "broken" in by_a and "broken" in by_b:
        kinds = ("nan", "inf", "zero", "norm_outlier")
        na = sum(by_a["broken"].summary[k] for k in kinds)
        nb = sum(by_b["broken"].summary[k] for k in kinds)
        out["broken"] = {"a": na, "b": nb, "change": nb - na}
    if "mixed_model" in by_a and "mixed_model" in by_b:
        out["possible_mixed_model"] = {
            "a": bool(by_a["mixed_model"].findings),
            "b": bool(by_b["mixed_model"].findings),
        }
    return out


@dataclass
class GateThresholds:
    max_hit_drop: float = 0.02
    min_overlap: float = 0.90
    max_new_hubs: int = 10
    max_new_duplicates: float = 0.01
    max_new_broken: int = 0


def evaluate_gate(
    summary: dict[str, Any], t: GateThresholds, *, strict: bool = False
) -> list[dict[str, Any]]:
    """One row per threshold: value, limit, status pass | fail | not measured."""
    d = summary.get("checks", {})
    hit = summary.get("own_question_hit_rate")
    overlap = summary.get("neighbour_overlap")
    rows = [
        (
            "own-question hit-rate drop",
            None if not hit else hit["a"] - hit["b"],
            t.max_hit_drop,
            "max",
        ),
        ("mean neighbour overlap", None if not overlap else overlap["mean"], t.min_overlap, "min"),
        ("new bad hubs", d.get("bad_hubs", {}).get("new"), t.max_new_hubs, "max"),
        (
            "duplicate-rate increase",
            d.get("duplicate_rate", {}).get("change"),
            t.max_new_duplicates,
            "max",
        ),
        ("new broken vectors", d.get("broken", {}).get("change"), t.max_new_broken, "max"),
    ]
    out = []
    for name, value, limit, kind in rows:
        if value is None:
            status = "fail" if strict else "not measured"
        elif kind == "max":
            status = "fail" if value > limit else "pass"
        else:
            status = "fail" if value < limit else "pass"
        out.append(
            {
                "threshold": name,
                "value": None if value is None else round(float(value), 4),
                "limit": limit,
                "rule": "at most" if kind == "max" else "at least",
                "status": status,
            }
        )
    return out


def run_diff(
    a: Snapshot,
    b: Snapshot,
    *,
    thresholds: GateThresholds | None = None,
    strict: bool = False,
    queries: int = DIFF_QUERIES,
    vector_opts: Any = None,
    run_checks: bool = True,
    hit_rates: tuple[float, float] | None = None,
    max_block_mb: int = 256,
    progress: Progress | None = None,
) -> DiffResult:
    """Everything `smolvec diff` reports. `hit_rates`: own-question hit rate in A and B on the
    same matched chunks, if an embedder was used."""
    from smolvec.checks.run import run_vector_checks

    m = match_snapshots(a.ids, b.ids, a.texts(), b.texts())
    summary, model_changed, notes = changes(a, b, m)
    summary["snapshots"] = {"a": a.meta.name, "b": b.meta.name}
    if m.method == "content hash":
        notes.append(
            f"Chunk ids changed, so chunks were matched by their text ({m.matched:,} of "
            f"{max(m.n_a, m.n_b):,}); chunks whose text changed count as removed + added."
        )
    if a.meta.mode == "within" or b.meta.mode == "within":
        notes.append("A snapshot is a within-mode sample: counts cover the samples only.")
    summary["neighbour_overlap"] = None
    if not model_changed:
        summary["neighbour_overlap"] = neighbour_overlap(
            a, b, m, queries=queries, max_block_mb=max_block_mb, progress=progress
        )
    if run_checks:
        ca = run_vector_checks(a, vector_opts, progress)
        cb = run_vector_checks(b, vector_opts, progress)
        summary["checks"] = check_deltas(ca.results, cb.results, a, b, m)
    if hit_rates is not None:
        ha, hb = hit_rates
        summary["own_question_hit_rate"] = {"a": ha, "b": hb, "change": round(hb - ha, 4)}
    result = DiffResult(summary, notes)
    result.gate = evaluate_gate(summary, thresholds or GateThresholds(), strict=strict)
    return result


def markdown(result: DiffResult) -> str:
    """A short summary for a pull-request comment."""
    s = result.summary
    lines = [
        f"### smolvec diff: {s['snapshots']['a']} -> {s['snapshots']['b']}",
        "",
        f"- Chunks: {s['chunks_a']:,} -> {s['chunks_b']:,} (+{s['added']:,} added, "
        f"-{s['removed']:,} removed, {s['changed']:,} changed; matched by "
        f"{s['matching']['method']}, {s['matching']['rate']:.1%})",
    ]
    ov = s.get("neighbour_overlap")
    if ov:
        lines.append(
            f"- Top-{ov['k']} overlap of shared chunks: mean {ov['mean']:.3f}, p10 {ov['p10']:.3f}"
        )
    if result.gate:
        lines += ["", "| Gate | Value | Limit | Status |", "|---|---|---|---|"]
        for g in result.gate:
            v = "-" if g["value"] is None else g["value"]
            lines.append(f"| {g['threshold']} | {v} | {g['rule']} {g['limit']} | {g['status']} |")
    lines += [""] + [f"> {n}" for n in result.notes]
    return "\n".join(lines).rstrip() + "\n"
