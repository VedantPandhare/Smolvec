"""Embedder verification gate (SPEC §5.3).

Re-embed a few stored chunks with the document settings and compare with the stored
vectors. Only a passing (or explicitly trusted) embedder is used for text-based checks.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from smolvec.embedders.base import Embedder, fill_template
from smolvec.sampling import pick_queries

VERIFY_CHUNKS = 20
VERIFY_SALT = "verify:"
_TEMPLATE_FIELDS = ("title", "heading", "header", "section", "name")

FAILED = "skipped: embedder failed verification"
UNVERIFIED = "embedder unverified"


@dataclass
class Verification:
    status: str  # "passed" | "failed" | "trusted" | "unverified" | "skipped"
    threshold: float
    median_cosine: float | None = None
    checked: int = 0
    causes: list[str] = field(default_factory=list)
    suggested_template: str | None = None

    @property
    def usable(self) -> bool:
        return self.status in ("passed", "trusted", "unverified")

    @property
    def label(self) -> str | None:
        if self.status == "failed":
            return FAILED
        if self.status in ("trusted", "unverified"):
            return UNVERIFIED
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "median_cosine": None if self.median_cosine is None else round(self.median_cosine, 4),
            "threshold": self.threshold,
            "checked": self.checked,
            "causes": self.causes,
            "suggested_template": self.suggested_template,
        }


def _cosines(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    return (a * b).sum(axis=1) / np.maximum(na * nb, 1e-30)


def _looks_quantized(stored: np.ndarray) -> bool:
    """Few distinct values per row (int8/binary codes stored as floats)."""
    distinct = np.median([len(np.unique(r)) for r in stored])
    return bool(distinct <= 256 and distinct < stored.shape[1] / 2)


def verify_embedder(
    embedder: Embedder,
    ids: Sequence[str],
    vectors: np.ndarray,
    texts: Sequence[str | None] | None,
    metadata: Sequence[Mapping[str, Any]] | None = None,
    *,
    template: str = "{text}",
    valid: np.ndarray | None = None,
    n: int = VERIFY_CHUNKS,
    threshold: float = 0.99,
    trust: bool = False,
) -> Verification:
    if trust:
        return Verification("trusted", threshold, causes=["--trust-embedder: gate skipped"])
    has_text = np.array([bool(t and str(t).strip()) for t in (texts or [None] * len(ids))])
    if valid is not None:
        has_text &= np.asarray(valid, bool)
    candidates = np.flatnonzero(has_text)
    if len(candidates) == 0:
        return Verification(
            "unverified", threshold, causes=["no stored chunk text to compare against"]
        )
    rows = candidates[pick_queries([ids[r] for r in candidates], n, VERIFY_SALT)]
    meta = [dict(metadata[r]) if metadata else {} for r in rows]
    chunk_texts = [str(texts[r]) for r in rows]  # type: ignore[index]
    stored = np.asarray(vectors[rows], np.float32)

    def score(tmpl: str) -> tuple[float, np.ndarray]:
        docs = [fill_template(tmpl, t, m) for t, m in zip(chunk_texts, meta, strict=True)]
        got = embedder.embed_documents(docs)
        if got.shape[1] != stored.shape[1]:
            return float("nan"), got
        return float(np.median(_cosines(got, stored))), got

    med, got = score(template)
    if got.shape[1] != stored.shape[1]:
        return Verification(
            "failed",
            threshold,
            checked=len(rows),
            causes=[
                f"wrong dimension setting: the embedder gives {got.shape[1]} dims, the index "
                f"has {stored.shape[1]} (for Matryoshka models set output_dimensionality)"
            ],
        )
    if med >= threshold:
        return Verification("passed", threshold, med, len(rows))

    out = Verification("failed", threshold, med, len(rows))
    if template == "{text}":
        present = [f for f in _TEMPLATE_FIELDS if any(str(m.get(f) or "").strip() for m in meta)]
        for f in present[:2]:
            for tmpl in (f"{{{f}}}\n{{text}}", f"{{{f}}} {{text}}"):
                alt, _ = score(tmpl)
                if alt >= threshold:
                    out.suggested_template = tmpl
                    out.causes.append(
                        f"template mismatch: your pipeline embedded more than the text; with "
                        f"document_template = {tmpl!r} the median cosine is {alt:.3f}"
                    )
                    return out
    if _looks_quantized(stored):
        out.causes.append(
            "stored vectors look quantized (few distinct values); if so, use --trust-embedder"
        )
    elif med >= 0.9:
        out.causes.append(
            f"median cosine {med:.3f} is close to {threshold}: stored vectors may be quantized "
            "or post-processed; if you are sure the model is right, use --trust-embedder"
        )
    p = embedder.prefixes
    out.causes.append(
        f"wrong model, or a different document prefix (now {p.document_prefix!r}) or template "
        f"(now {template!r}) than your pipeline used"
    )
    return out
