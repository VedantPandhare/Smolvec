"""Query/document prefixes and task types per model family (SPEC §5.3).

Checked against the model cards (2026-12-07):
- intfloat/e5-*-v2, multilingual-e5-*: "query: " / "passage: ".
- BAAI/bge-*-en-v1.5: queries get the instruction below, documents nothing.
- nomic-ai/nomic-embed-text-v1 / v1.5: "search_query: " / "search_document: ".
- gemini-embedding-001: task types RETRIEVAL_QUERY / RETRIEVAL_DOCUMENT.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Preset:
    name: str
    query_prefix: str = ""
    document_prefix: str = ""
    query_task_type: str | None = None
    document_task_type: str | None = None


BGE_QUERY = "Represent this sentence for searching relevant passages: "

PRESETS: dict[str, Preset] = {
    "e5": Preset("e5", "query: ", "passage: "),
    "bge": Preset("bge", BGE_QUERY, ""),
    "nomic": Preset("nomic", "search_query: ", "search_document: "),
    "gemini": Preset(
        "gemini", query_task_type="RETRIEVAL_QUERY", document_task_type="RETRIEVAL_DOCUMENT"
    ),
    "none": Preset("none"),
}

# (pattern on the lower-cased model name, preset). e5-mistral uses instructions, not "query: ".
_AUTO = [
    (re.compile(r"(^|/)(multilingual-)?e5-(small|base|large)"), "e5"),
    (re.compile(r"(^|/)bge-(small|base|large)-en"), "bge"),
    (re.compile(r"(^|/)nomic-embed-text"), "nomic"),
    (re.compile(r"(^|/)(gemini-embedding|text-embedding-00\d)"), "gemini"),
]


def preset_for_model(model: str) -> Preset | None:
    """The preset for a known model family, else None."""
    name = model.lower()
    for pattern, key in _AUTO:
        if pattern.search(name):
            return PRESETS[key]
    return None


@dataclass(frozen=True)
class PrefixSettings:
    """What the embedder adds to each text. `warning` is set when we had to guess."""

    query_prefix: str
    document_prefix: str
    query_task_type: str | None
    document_task_type: str | None
    source: str  # preset name, "config", "model prompts" or "none"
    warning: str | None = None


def resolve_prefixes(
    model: str,
    preset: str = "auto",
    query_prefix: str = "",
    document_prefix: str = "",
    model_prompts: dict[str, str] | None = None,
) -> PrefixSettings:
    """Explicit prefixes win; then a named preset; then auto by model name; then the model's
    own sentence-transformers prompts; else no prefix, with a warning."""
    if query_prefix or document_prefix:
        p = preset_for_model(model) if preset == "auto" else PRESETS.get(preset)
        return PrefixSettings(
            query_prefix,
            document_prefix,
            p.query_task_type if p else None,
            p.document_task_type if p else None,
            "config",
        )
    if preset != "auto":
        if preset not in PRESETS:
            raise ValueError(f"unknown preset {preset!r}; one of: auto, {', '.join(PRESETS)}")
        p = PRESETS[preset]
        return PrefixSettings(
            p.query_prefix, p.document_prefix, p.query_task_type, p.document_task_type, p.name
        )
    p = preset_for_model(model)
    if p is not None:
        return PrefixSettings(
            p.query_prefix, p.document_prefix, p.query_task_type, p.document_task_type, p.name
        )
    prompts = model_prompts or {}
    q = prompts.get("query", "")
    d = prompts.get("document", prompts.get("passage", ""))
    if q or d:
        return PrefixSettings(q, d, None, None, "model prompts")
    return PrefixSettings(
        "",
        "",
        None,
        None,
        "none",
        warning=(
            f"No prefix preset known for {model!r}: texts are embedded without a prefix. "
            "If your pipeline added one, set query_prefix / document_prefix in [embedder]."
        ),
    )
