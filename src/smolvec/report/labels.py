"""Report labels (SPEC §5.5), derived from the run context and each check's summary.

Notes stay free text; labels are the short, fixed strings a reader (or a tool) can rely on.
"""

from __future__ import annotations

from typing import Any

from smolvec.embedders.verify import FAILED, UNVERIFIED
from smolvec.questions.base import OPTIMISTIC

PSEUDO = "estimate: document vectors used as queries"
NOT_MEASURABLE = "not measurable at this sample size"
ALL = (FAILED, UNVERIFIED, OPTIMISTIC, PSEUDO, NOT_MEASURABLE)

# checks whose numbers come from a set of queries, and where to find its source
_QUERY_SOURCE_IN_CONTEXT = ("hubs",)
_QUERY_SOURCE_IN_SUMMARY = ("shrink", "reachability")


def within_label(sample_p: float) -> str:
    return f"within-sample estimate (p = {sample_p:.1%})"


def labels_for(result: dict[str, Any], context: dict[str, Any]) -> list[str]:
    check, summary = result["check"], result.get("summary", {})
    out: list[str] = []
    if context.get("mode") == "within":
        out.append(within_label(float(context.get("sample_p", 1.0))))
    source = None
    if check in _QUERY_SOURCE_IN_CONTEXT:
        source = context.get("query_source")
    elif check in _QUERY_SOURCE_IN_SUMMARY:
        source = summary.get("query_source")
    if source:
        out.append(f"query source: {source}")
        if source == "pseudo":
            out.append(PSEUDO)
    status = str(summary.get("status", ""))
    if status in (FAILED, NOT_MEASURABLE):
        out.append(status)
    for lab in summary.get("labels", []) or []:
        if lab in ALL and lab not in out:
            out.append(lab)
    return out
