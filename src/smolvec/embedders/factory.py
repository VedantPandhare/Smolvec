"""Build the configured embedder (`st:<model>`, `gemini:<model>`, `none`)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from smolvec.embedders.base import Embedder
from smolvec.errors import ConfigError


def resolve_kind(kind: str, snapshot_model: str | None) -> str:
    """`auto` means the model the snapshot recorded (as `st:<model>`), else `none`."""
    kind = (kind or "auto").strip()
    if kind == "auto":
        return f"st:{snapshot_model}" if snapshot_model else "none"
    backend = kind.split(":", 1)[0]
    if backend not in ("st", "gemini", "none") or (backend != "none" and ":" not in kind):
        raise ConfigError(f"unknown embedder {kind!r}: st:<model> | gemini:<model> | none")
    return kind


def build_embedder(
    kind: str,
    *,
    preset: str = "auto",
    query_prefix: str = "",
    document_prefix: str = "",
    output_dimensionality: int = 0,
    trust_remote_code: bool = False,
    rpm: float = 10,
    cache_dir: Path | None = None,
    notify: Callable[[str], None] | None = None,
) -> Embedder | None:
    backend, _, model = kind.partition(":")
    if backend == "none":
        return None
    if backend == "st":
        from smolvec.embedders.st import load_st

        return load_st(
            model,
            preset=preset,
            query_prefix=query_prefix,
            document_prefix=document_prefix,
            trust_remote_code=trust_remote_code,
        )
    from smolvec.embedders.gemini import load_gemini

    return load_gemini(
        model,
        preset=preset,
        query_prefix=query_prefix,
        document_prefix=document_prefix,
        output_dimensionality=output_dimensionality,
        rpm=rpm,
        cache_dir=cache_dir,
        notify=notify,
    )
