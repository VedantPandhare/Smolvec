"""Assemble `report.json` (schema v1) from a checkup. The HTML is rendered from this dict."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from smolvec import __version__
from smolvec.report.labels import labels_for

SCHEMA_VERSION = "1.0"
PREVIEW_CHARS = 200
PREVIEW_CHUNKS = 5  # previews per finding; the ids are all listed
# findings that inform rather than flag a problem: they don't make a check "attention"
INFORMATIONAL = frozenset({"popular_chunk", "unused_chunks", "compression_opportunity"})
STATUSES = ("ok", "attention", "not_measured")
_SNAPSHOT_FIELDS = (
    "name",
    "source_type",
    "collection",
    "metric",
    "dim",
    "count",
    "source_count",
    "mode",
    "sample_p",
    "created_at",
    "embedding_model",
    "complete",
    "note",
)


def build_report(
    checkup: Any,
    meta: Any,
    *,
    texts: Mapping[str, str | None] | None = None,
    fixes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """`texts`: chunk id -> stored text, for previews. None writes ids only (--no-text)."""
    data = _plain(checkup.to_dict())
    context = data["context"]
    checks = [_check(r, context, texts) for r in data["results"]]
    contains_text = any(f["previews"] for c in checks for f in c["findings"])
    return {
        "schema_version": SCHEMA_VERSION,
        "smolvec_version": __version__,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "snapshot": _plain({f: getattr(meta, f, None) for f in _SNAPSHOT_FIELDS}),
        "context": context,
        "contains_text": contains_text,
        "checks": checks,
        "fixes": list(fixes or []),
    }


def status_of(result: dict[str, Any]) -> str:
    status = str(result.get("summary", {}).get("status", ""))
    if status.startswith(("skipped", "stopped", "not measurable")):
        return "not_measured"
    if any(f["kind"] not in INFORMATIONAL for f in result.get("findings", [])):
        return "attention"
    s = result.get("summary", {})
    if status == "estimate" and "never_retrieved" in s:
        # geometry estimate (no embedder): no findings, but far more never-retrieved chunks
        # than chance explains is worth a look
        if s["never_retrieved"] > 2 * float(s.get("expected_by_chance", 0)) + 5:
            return "attention"
    return "ok"


def _check(
    result: dict[str, Any], context: dict[str, Any], texts: Mapping[str, str | None] | None
) -> dict[str, Any]:
    return {
        "check": result["check"],
        "status": status_of(result),
        "headline": headline(result),
        "labels": labels_for(result, context),
        "summary": result["summary"],
        "findings": [_finding(f, texts) for f in result["findings"]],
        "notes": result["notes"],
    }


def _finding(f: dict[str, Any], texts: Mapping[str, str | None] | None) -> dict[str, Any]:
    previews: dict[str, str] = {}
    if texts is not None:
        for cid in f["chunk_ids"]:
            if len(previews) == PREVIEW_CHUNKS:
                break
            t = texts.get(cid)
            if t:
                previews[cid] = _preview(str(t))
    return {**f, "previews": previews}


def _preview(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS].rstrip() + "…"


def _pct(x: float) -> str:
    return f"{x:.1%}"


def headline(result: dict[str, Any]) -> str:
    """One line with the check's key number."""
    check, s = result["check"], result.get("summary", {})
    status = str(s.get("status", ""))
    if status.startswith(("skipped", "stopped", "not measurable")):
        return status
    if check == "broken":
        bad = sum(int(s.get(k, 0)) for k in ("nan", "inf", "zero", "norm_outlier"))
        if not bad:
            return f"No broken vectors in {s.get('vectors', 0):,}"
        parts = [f"{s[k]} {k.replace('_', ' ')}" for k in ("nan", "inf", "zero", "norm_outlier")]
        return f"{bad} broken of {s.get('vectors', 0):,}: " + ", ".join(
            p for p in parts if not p.startswith("0 ")
        )
    if check == "duplicates":
        ci = s.get("ci95")
        interval = f" (95% CI {_pct(ci[0])}–{_pct(ci[1])})" if ci else ""
        return (
            f"duplicate rate {_pct(s.get('duplicate_rate') or 0)}{interval}, "
            f"{s.get('groups_found', 0)} groups found"
        )
    if check == "hubs":
        n = s.get("bad_hubs", 0)
        return f"{n} bad hub{'s' if n != 1 else ''}" if n else "No bad hubs"
    if check == "mixed_model":
        if s.get("possible_mixed_model"):
            return f"Possible second model: {_pct(s.get('minority_share', 0))} of chunks"
        return "One embedding model"
    if check == "reachability":
        if "unreachable" in s:
            return (
                f"unreachable {_pct(s['unreachable']['rate'])}, crowded out "
                f"{_pct(s['crowded_out']['rate'])}, own-question hit@{s.get('k', 10)} "
                f"{_pct(s.get('own_question_hit_rate') or 0)} ({s.get('sampled', 0)} sampled)"
            )
        if "never_retrieved" in s:
            return (
                f"{s['never_retrieved']} chunks never retrieved "
                f"(about {s.get('expected_by_chance', 0)} expected by chance)"
            )
        return status or "not measured"
    if check == "staleness":

        def n(key: str) -> Any:
            v = s.get(key)
            return v.get("sources", 0) if isinstance(v, dict) else "?"

        return f"{n('orphan')} orphan, {n('stale')} stale, {n('missing')} missing sources"
    if check == "shrink":
        rec = s.get("recommended", {})
        if not rec.get("met_target"):
            return "Keep the current setting: no compressed setting met the target"
        if rec.get("relative_size", 1) >= 1:
            return "The current setting is already the cheapest that meets the target"
        return (
            f"{rec['dims']}d {rec['precision']}, oversample {rec['oversample']}: "
            f"{1 - rec['relative_size']:.0%} less memory, overlap@10 "
            f"{rec['overlap_at_10']:.1%}"
        )
    return status or check


def _plain(obj: Any) -> Any:
    """Plain JSON values: numpy scalars to Python, NaN/Inf to None, tuples to lists."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        try:
            obj = obj.item()
        except (TypeError, ValueError):
            return str(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    return str(obj)
