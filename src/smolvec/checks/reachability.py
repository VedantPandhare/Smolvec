"""F5 Reachability: does a chunk's own question find it? (SPEC §5.4)

Each sampled chunk gets a question (LLM, query log or sentence writer), embedded as a query
with the index's model. An exact top-50 search over the whole index gives the chunk's rank:

    unreachable   not in the top 50
    crowded out   in the top 50, not the top 10 (the chunks above it are named)
    unused        reachable, but no query in the log retrieved it
    unknown       reachable; usage unknown without a query log
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import numpy as np

from smolvec.checks.base import CheckResult, Finding, wilson_interval
from smolvec.checks.hubs import BOILERPLATE
from smolvec.engine.neighbours import NeighbourSet, exact_search
from smolvec.sampling import pick_queries

K_MAX = 50
REACH_SALT = "reach:"
TOP_K_SLACK = 5  # crowded out at ranks k+1 .. k+5: a slightly larger top-k would find it
HIGH_MARGIN = 0.05  # score gap (cosine; relative to |top-1| otherwise) for high confidence
_LATIN = re.compile(r"[A-Za-zÀ-ɏ]")
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
_ENGLISH_ONLY = re.compile(
    r"(-en\b|-en-|/e5-(small|base|large)|nomic-embed-text|all-minilm|all-mpnet|msmarco)"
)


def reach_sample(
    ids: Sequence[str], valid: np.ndarray, texts: Sequence[str | None] | None, n: int
) -> np.ndarray:
    """Rows to test: valid vectors with text, `n` of them picked by id hash."""
    ok = np.asarray(valid, bool).copy()
    if texts is not None:
        ok &= np.array([bool(t and str(t).strip()) for t in texts])
    else:
        ok[:] = False
    rows = np.flatnonzero(ok)
    return rows[pick_queries([ids[r] for r in rows], n, REACH_SALT)]


def _scores(q: np.ndarray, v: np.ndarray, metric: str) -> np.ndarray:
    """Score of each query against one vector per query (engine convention: higher = closer)."""
    q, v = np.asarray(q, np.float64), np.asarray(v, np.float64)
    if metric == "cosine":
        n = np.linalg.norm(q, axis=1) * np.linalg.norm(v, axis=1)
        return (q * v).sum(axis=1) / np.maximum(n, 1e-30)
    if metric == "dot":
        return (q * v).sum(axis=1)
    if metric == "l2":
        return -((q - v) ** 2).sum(axis=1)
    return -np.abs(q - v).sum(axis=1)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))


def non_latin_share(text: str) -> float:
    letters = _LETTER.findall(text)
    if not letters:
        return 0.0
    return 1 - len(_LATIN.findall(text)) / len(letters)


def check_reachability(
    ids: Sequence[str],
    vectors: np.ndarray,
    valid: np.ndarray,
    metric: str,
    texts: Sequence[str | None],
    rows: np.ndarray,
    question_vectors: np.ndarray,
    *,
    questions: Sequence[str | None] | None = None,
    query_source: str = "generated",  # generated | sentence | log
    labels: Sequence[str] = (),  # e.g. "optimistic lower bound", "embedder unverified"
    bad_hub_rows: set[int] | None = None,
    log_hits: np.ndarray | None = None,  # hits per corpus row from the query log
    model_name: str = "",
    k: int = 10,
    k_max: int = K_MAX,
    duplicate_cosine: float = 0.98,
    max_block_mb: int = 256,
    notes: Sequence[str] = (),
) -> CheckResult:
    """Label each sampled chunk. `question_vectors[i]` belongs to `rows[i]`; rows without a
    question (NaN vector) are skipped."""
    rows = np.asarray(rows, np.int64)
    qv = np.asarray(question_vectors, np.float32)
    has_q = np.isfinite(qv).all(axis=1)
    rows, qv = rows[has_q], qv[has_q]
    qtext = [q for q, ok in zip(questions or [None] * len(has_q), has_q, strict=True) if ok]
    n = len(rows)
    bad_hub_rows = bad_hub_rows or set()
    optimistic = query_source == "sentence"

    ns: NeighbourSet = (
        exact_search(
            vectors,
            qv,
            min(k_max, int(np.asarray(valid).sum())),
            metric,
            valid=valid,
            max_block_mb=max_block_mb,
        )
        if n
        else NeighbourSet(
            np.zeros(0, np.int64),
            np.zeros((0, k_max), np.int64),
            np.zeros((0, k_max), np.float32),
            metric,
        )
    )
    own = _scores(qv, np.asarray(vectors[rows], np.float32), metric) if n else np.zeros(0)
    top1 = ns.scores[:, 0].astype(np.float64) if n else np.zeros(0)
    scale = 1.0 if metric == "cosine" else max(float(np.median(np.abs(top1))) if n else 1.0, 1e-9)
    lengths = [len(str(texts[r] or "")) for r in rows]
    median_len = float(np.median(lengths)) if lengths else 0.0
    english_only = bool(_ENGLISH_ONLY.search(model_name.lower()))

    labels_out: list[str] = []
    ranks: list[int | None] = []
    findings: list[Finding] = []
    unused_ids: list[str] = []
    for i, row in enumerate(rows):
        hit = np.flatnonzero(ns.indices[i] == row)
        rank = int(hit[0]) + 1 if len(hit) else None
        ranks.append(rank)
        if rank is not None and rank <= k:
            if log_hits is None:
                labels_out.append("unknown")
            elif log_hits[row] == 0:
                labels_out.append("unused")
                unused_ids.append(ids[row])
            else:
                labels_out.append("used")
            continue
        label = "unreachable" if rank is None else "crowded_out"
        labels_out.append(label)
        above = ns.indices[i, : (rank - 1 if rank else k)]
        above = above[above >= 0]
        culprits = [ids[int(r)] for r in above[:k]]
        causes = []
        if any(int(r) in bad_hub_rows for r in above):
            causes.append("hub: a bad hub (F4) ranks above it")
        dup = [
            ids[int(r)] for r in above if _cos(vectors[int(r)], vectors[row]) >= duplicate_cosine
        ]
        if dup:
            causes.append(f"duplicate: near-identical chunk(s) {', '.join(dup[:3])} rank above it")
        text = str(texts[row] or "")
        if median_len and len(text) > 4 * median_len:
            causes.append("too long or mixed topic: more than 4x the median chunk length")
        if BOILERPLATE.search(text):
            causes.append("boilerplate: looks like navigation, legal or cookie text")
        if english_only and non_latin_share(text) > 0.3:
            causes.append("language/model mismatch: mostly non-Latin text, English-only model")
        if rank is not None and rank <= k + TOP_K_SLACK:
            causes.append(f"top-k configuration: found at rank {rank}; top-{rank} would return it")
        # how far its score is below the last slot it needed (k-th, or k_max-th)
        cutoff = ns.scores[i, k - 1] if label == "crowded_out" else ns.scores[i, ns.k - 1]
        margin = (float(cutoff) - float(own[i])) / scale
        if optimistic:
            confidence = "low"
        else:
            confidence = "high" if margin >= HIGH_MARGIN else "medium"
        evidence: dict[str, Any] = {
            "rank": rank,
            "k": k,
            "k_max": ns.k,
            "question": qtext[i] if i < len(qtext) else None,
            "question_source": query_source,
            "score_gap": round(margin, 4),
            "ranked_above": culprits,
            "likely_causes": causes,
        }
        if label == "unreachable":
            fix = (
                f"Its own question does not find it in the top {ns.k}. Rewrite or re-chunk it "
                "(state its topic plainly), or check the causes listed."
            )
        else:
            fix = (
                f"Found at rank {rank}, below the top {k}. The chunks above it take its place: "
                "remove duplicates or hubs among them, or raise top-k."
            )
        findings.append(
            Finding("reachability", label + "_chunk", [ids[row]], confidence, evidence, fix)
        )

    counts = {
        lab: labels_out.count(lab)
        for lab in ("unreachable", "crowded_out", "unused", "used", "unknown")
    }
    found = n - counts["unreachable"] - counts["crowded_out"]

    def rate(c: int) -> dict[str, Any]:
        lo, hi = wilson_interval(c, n)
        return {
            "count": c,
            "rate": round(c / n, 4) if n else 0.0,
            "ci95": [round(lo, 4), round(hi, 4)],
        }

    summary: dict[str, Any] = {
        "sampled": n,
        "query_source": query_source,
        "k": k,
        "k_max": ns.k,
        "unreachable": rate(counts["unreachable"]),
        "crowded_out": rate(counts["crowded_out"]),
        "own_question_hit_rate": round(found / n, 4) if n else None,
        "usage": "from query log" if log_hits is not None else "unknown (no query log)",
    }
    if log_hits is not None:
        summary["unused"] = rate(counts["unused"])
        if unused_ids:
            findings.append(
                Finding(
                    "reachability",
                    "unused_chunks",
                    unused_ids,
                    "medium",
                    {"count": len(unused_ids), "sampled": n},
                    "Reachable, but no query in your log retrieved them: content nobody asks "
                    "about. Not a bug; consider whether they are needed.",
                )
            )
    out_notes = list(notes)
    for lab in labels:
        out_notes.insert(0, lab)
    if optimistic:
        out_notes.append(
            "optimistic lower bound: questions come from the chunks' own sentences, which makes "
            "chunks easier to find than real questions do. Use a local LLM writer "
            "(smolvec[local]) or --allow-remote for a fair test."
        )
    elif query_source == "generated":
        out_notes.append(
            "LLM-written questions find their chunk more easily than real users do (on SciFact: "
            "100% vs 86.5% for the real test queries), so a chunk its own question misses is a "
            "strong signal, while a pass does not prove users find it."
        )
    out_notes.append(
        f"Own-question test on {n} sampled chunks: exact top-{ns.k} search of the whole index."
    )
    result = CheckResult("reachability", summary, findings, out_notes)
    result.summary["labels"] = list(labels)
    return result


def reachability_estimate(
    ids: Sequence[str], ns: NeighbourSet, valid: np.ndarray, mode: str = "full"
) -> CheckResult:
    """No embedder: chunks that never appear in any chunk-query's top-k (antihubs).
    Geometry only, labelled an estimate."""
    valid = np.asarray(valid, bool)
    n_valid = int(valid.sum())
    q, k = len(ns.query_rows), ns.k
    lam = q * k / max(n_valid, 1)
    counts = np.bincount(ns.indices[ns.indices >= 0].ravel(), minlength=len(valid))
    notes = [
        "estimate: no embedder, so no questions; geometry only (chunks no other chunk "
        "retrieves). Run with an embedder for the own-question test."
    ]
    summary: dict[str, Any] = {
        "method": "geometry estimate",
        "queries": q,
        "k": k,
        "expected_k_occurrence": round(lam, 3),
    }
    if lam < 1:
        summary["status"] = "not measurable at this sample size"
        notes.append(
            f"Each chunk is expected in only {lam:.2f} result lists by chance, so chunks that "
            "are never retrieved can't be told apart from chance."
        )
        return CheckResult("reachability", summary, [], notes)
    zero = np.flatnonzero((counts == 0) & valid)
    expected_zero = n_valid * float(np.exp(-lam))
    summary.update(
        status="estimate",
        never_retrieved=int(len(zero)),
        expected_by_chance=round(expected_zero, 2),
        never_retrieved_examples=[ids[int(r)] for r in zero[:20]],
    )
    if mode == "within":
        notes.insert(0, "within-sample estimate: counts cover the sample only.")
    return CheckResult("reachability", summary, [], notes)
