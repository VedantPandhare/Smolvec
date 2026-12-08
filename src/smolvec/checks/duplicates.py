"""F3: near-duplicate chunks (always measured by cosine) and exact text duplicates."""

from __future__ import annotations

import hashlib
import re

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from smolvec.checks.base import CheckResult, Finding, wilson_interval
from smolvec.engine.neighbours import NeighbourSet

_SPACE = re.compile(r"\s+")


def _groups(edges: np.ndarray, n: int) -> list[np.ndarray]:
    if len(edges) == 0:
        return []
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    involved = np.unique(edges)
    by_label: dict[int, list[int]] = {}
    for row in involved:
        by_label.setdefault(int(labels[row]), []).append(int(row))
    return [np.array(sorted(g)) for g in by_label.values() if len(g) > 1]


def _group_finding(rows: np.ndarray, ids: list[str], min_cos: float) -> Finding:
    members = sorted(ids[r] for r in rows)
    keeper, rest = members[0], members[1:]
    return Finding(
        check="duplicates",
        kind="near_duplicate_group",
        chunk_ids=members,
        confidence="high" if min_cos >= 0.995 else "medium",
        evidence={"size": len(members), "min_cosine": round(min_cos, 4), "keeper": keeper},
        fix=f"Likely the same content: review, then keep {keeper} and delete the "
        f"{len(rest)} other(s). Not added to delete_ids.txt: near-duplicates can differ.",
    )


def _text_duplicates(texts: list[str | None] | None, ids: list[str]) -> list[Finding]:
    if not texts:
        return []
    by_hash: dict[str, list[str]] = {}
    for cid, text in zip(ids, texts, strict=True):
        if not text or not text.strip():
            continue
        norm = _SPACE.sub(" ", text.strip().lower())
        by_hash.setdefault(hashlib.sha1(norm.encode("utf-8")).hexdigest(), []).append(cid)
    findings = []
    for members in by_hash.values():
        if len(members) > 1:
            members = sorted(members)
            findings.append(
                Finding(
                    "duplicates",
                    "exact_text_duplicate",
                    members,
                    "high",
                    {"size": len(members), "keeper": members[0]},
                    f"Keep {members[0]}; delete {len(members) - 1} other(s) with identical text.",
                )
            )
    return findings


def check_duplicates(
    ids: list[str],
    cosine_neighbours: NeighbourSet,
    n_valid: int,
    threshold: float,
    *,
    texts: list[str | None] | None = None,
    full_pairs: np.ndarray | None = None,
    cosine_of_pair=None,
) -> CheckResult:
    """Duplicate rate from sampled queries (full corpus searched), plus the groups found.

    With `full_pairs` (from `--full-dedup`), every near-duplicate pair in the index is used.
    """
    n = len(ids)
    ns = cosine_neighbours
    q = len(ns.query_rows)
    top = ns.scores[:, 0] if ns.k else np.full(q, -np.inf)
    has_twin = top >= threshold
    notes = []
    if full_pairs is not None:
        edges = full_pairs
        in_pair = np.zeros(n, bool)
        in_pair[edges.ravel()] = True
        rate, lo, hi = in_pair.sum() / max(n_valid, 1), None, None
        mode = "full"
        notes.append("Every chunk was compared (--full-dedup).")
    else:
        mask = ns.scores >= threshold
        qi, kj = np.nonzero(mask)
        edges = np.stack([ns.query_rows[qi], ns.indices[qi, kj]], axis=1).astype(np.int64)
        rate = float(has_twin.mean()) if q else 0.0
        lo, hi = wilson_interval(int(has_twin.sum()), q)
        mode = "sampled"
        notes.append(
            f"Duplicate rate estimated from {q:,} sampled chunks, each compared with the whole "
            "index. Groups listed are those found for sampled chunks; use --full-dedup for all."
        )

    findings = []
    score_of: dict[tuple[int, int], float] = {}
    if full_pairs is None:
        for (a, b), s in zip(edges, ns.scores[ns.scores >= threshold], strict=True):
            score_of[(min(a, b), max(a, b))] = float(s)
    for rows in _groups(edges, n):
        member_set = set(rows.tolist())
        sims = [s for (a, b), s in score_of.items() if a in member_set and b in member_set]
        if not sims and cosine_of_pair is not None:
            sims = [cosine_of_pair(int(rows[0]), int(r)) for r in rows[1:]]
        findings.append(_group_finding(rows, ids, min(sims) if sims else threshold))
    findings.sort(key=lambda f: -f.evidence["size"])
    text_findings = _text_duplicates(texts, ids)
    summary = {
        "mode": mode,
        "threshold_cosine": threshold,
        "duplicate_rate": round(float(rate), 6),
        "ci95": None if lo is None else [round(lo, 6), round(hi, 6)],
        "estimated_chunks_with_a_twin": int(round(rate * n_valid)),
        "groups_found": len(findings),
        "text_duplicate_groups": len(text_findings),
        "queries": q,
    }
    return CheckResult("duplicates", summary, findings + text_findings, notes)
