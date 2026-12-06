"""F8: possible mixed embedding models in one index (heuristic, reported as "possible").

Vectors from two different models live in unrelated spaces: chunks within each group are
similar to each other, but the two groups are close to orthogonal. Candidate splits come
from 2-means (several restarts) and from "low similarity to the index's mean direction".
A split is reported when the groups' cross-similarity is far below their within-group
similarity. A `model` metadata field with several values is reported directly.
"""

from __future__ import annotations

import numpy as np
from scipy.cluster.vq import kmeans2

from smolvec.checks.base import CheckResult, Finding

SAMPLE = 20_000
CROSS_RATIO = 0.3  # cross-group similarity below 30% of within-group similarity
MIN_WITHIN = 0.05
MIN_GROUP_SHARE = 0.005
MIN_GROUP_ROWS = 20
MODEL_FIELDS = ("model", "embedding_model", "embed_model", "embedding_model_name")


def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n > 0, n, 1.0)


def _mean_pairwise(u: np.ndarray) -> float:
    n = len(u)
    if n < 2:
        return 1.0
    t = u.sum(0)
    return float((t @ t - n) / (n * (n - 1)))


def _split_stats(u: np.ndarray, labels: np.ndarray) -> dict | None:
    a, b = u[labels == 0], u[labels == 1]
    if min(len(a), len(b)) < max(MIN_GROUP_ROWS, MIN_GROUP_SHARE * len(u)):
        return None
    within_a, within_b = _mean_pairwise(a), _mean_pairwise(b)
    cross = float(a.mean(0) @ b.mean(0))
    return {
        "within_a": within_a,
        "within_b": within_b,
        "cross": cross,
        "minority_share": min(len(a), len(b)) / len(u),
        "labels": labels,
    }


def _flagged(stats: dict) -> bool:
    within = min(stats["within_a"], stats["within_b"])
    return within > MIN_WITHIN and stats["cross"] < CROSS_RATIO * within


def check_mixed_model(
    ids: list[str],
    corpus: np.ndarray,
    valid: np.ndarray,
    metadata: list[dict] | None = None,
    *,
    seed: int = 0,
) -> CheckResult:
    findings = []
    notes = ["Heuristic: reported as 'possible', with the evidence."]

    if metadata:
        for field in MODEL_FIELDS:
            values: dict[str, list[str]] = {}
            for cid, meta in zip(ids, metadata, strict=True):
                if field in meta and meta[field] is not None:
                    values.setdefault(str(meta[field]), []).append(cid)
            if len(values) > 1:
                minority = min(values, key=lambda v: len(values[v]))
                findings.append(
                    Finding(
                        "mixed_model",
                        "model_field_differs",
                        values[minority],
                        "high",
                        {"field": field, "counts": {v: len(c) for v, c in values.items()}},
                        "Re-embed the minority group with the index's main model, or split "
                        "it into its own collection.",
                    )
                )
                break

    rows = np.flatnonzero(valid)
    rng = np.random.default_rng(seed)
    if len(rows) > SAMPLE:
        rows = np.sort(rng.choice(rows, SAMPLE, replace=False))
    if len(rows) < 2 * MIN_GROUP_ROWS:
        return CheckResult("mixed_model", {"sampled": int(len(rows))}, findings, notes)
    u = _unit(np.asarray(corpus[rows], np.float64))

    candidates = []
    for s in range(5):
        _, labels = kmeans2(u, 2, minit="++", seed=seed + s)
        candidates.append(labels)
    mean_sim = u @ _unit(u.mean(0, keepdims=True))[0]
    gaps = np.sort(mean_sim)
    cut = int(np.argmax(np.diff(gaps))) if len(gaps) > 1 else 0
    candidates.append((mean_sim > gaps[cut]).astype(int))

    best = None
    for labels in candidates:
        stats = _split_stats(u, labels)
        if stats and _flagged(stats):
            score = stats["cross"] / min(stats["within_a"], stats["within_b"])
            if best is None or score < best[0]:
                best = (score, stats)

    summary = {"sampled": int(len(rows)), "possible_mixed_model": best is not None}
    if best is not None:
        stats = best[1]
        labels = stats["labels"]
        minority_label = 0 if (labels == 0).sum() < (labels == 1).sum() else 1
        minority_rows = rows[labels == minority_label]
        sampled_note = len(rows) < int(valid.sum())
        findings.append(
            Finding(
                "mixed_model",
                "possible_second_model",
                [ids[r] for r in minority_rows],
                "medium",
                {
                    "minority_share": round(stats["minority_share"], 4),
                    "within_group_similarity": [
                        round(stats["within_a"], 3),
                        round(stats["within_b"], 3),
                    ],
                    "cross_group_similarity": round(stats["cross"], 3),
                    "chunk_ids_from_sample_only": sampled_note,
                },
                "Check how these chunks were embedded. If a different model or version was "
                "used, re-embed them with the index's model.",
            )
        )
        summary.update(
            minority_share=round(stats["minority_share"], 4),
            cross_group_similarity=round(stats["cross"], 3),
        )
    return CheckResult("mixed_model", summary, findings, notes)
