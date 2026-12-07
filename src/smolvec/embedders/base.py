"""Embedder interface and the document template (SPEC §5.3)."""

from __future__ import annotations

import string
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from smolvec.embedders.presets import PrefixSettings


@dataclass(frozen=True)
class EmbedderSettings:
    kind: str = "none"  # "st:<model>" | "gemini:<model>" | "none"
    preset: str = "auto"
    query_prefix: str = ""
    document_prefix: str = ""
    document_template: str = "{text}"
    output_dimensionality: int = 0  # Gemini only
    verify: bool = True

    @property
    def backend(self) -> str:
        return self.kind.split(":", 1)[0]

    @property
    def model(self) -> str:
        return self.kind.split(":", 1)[1] if ":" in self.kind else ""


class Embedder(ABC):
    """Turns texts into vectors the way the user's pipeline did."""

    name: str
    remote: bool = False

    def __init__(self, prefixes: PrefixSettings) -> None:
        self.prefixes = prefixes

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        p = self.prefixes
        return self._encode([p.query_prefix + t for t in texts], p.query_task_type)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        p = self.prefixes
        return self._encode([p.document_prefix + t for t in texts], p.document_task_type)

    @abstractmethod
    def _encode(self, texts: list[str], task_type: str | None) -> np.ndarray:
        """float32 [n, d], one row per text."""


class _Fields(dict):
    def __missing__(self, key: str) -> str:
        return ""


def template_fields(template: str) -> list[str]:
    return [f for _, f, _, _ in string.Formatter().parse(template) if f]


def fill_template(template: str, text: str, metadata: Mapping[str, Any] | None = None) -> str:
    """`document_template` filled from the chunk text and its metadata; missing fields are ""."""
    fields = _Fields({k: "" if v is None else v for k, v in (metadata or {}).items()})
    fields["text"] = text
    return template.format_map(fields)
