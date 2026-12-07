"""Stub embedder and question writer for CI: no model, fixed answers from a synthetic index.

- `StubEmbedder.embed_documents(text)` returns the stored vector of the chunk with that text,
  so it passes the verification gate. `rotate=True` returns a rotated copy ("wrong model").
- `StubWriter.write(text)` returns a fixed question string per chunk text, and
  `StubEmbedder.embed_queries(question)` returns that chunk's planted question vector.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np

from smolvec.embedders.base import Embedder
from smolvec.embedders.presets import PrefixSettings
from tests.fixtures.synthetic import SyntheticIndex


def stub_question(text: str) -> str:
    return "stub question " + hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


class StubEmbedder(Embedder):
    name = "stub"

    def __init__(
        self,
        index: SyntheticIndex,
        *,
        rotate: bool = False,
        document_prefix: str = "",
        query_prefix: str = "",
        dim: int | None = None,
    ) -> None:
        super().__init__(PrefixSettings(query_prefix, document_prefix, None, None, "config"))
        self.docs: dict[str, np.ndarray] = {}
        self.questions: dict[str, np.ndarray] = {}
        for text, v, q in zip(index.texts, index.vectors, index.questions, strict=True):
            self.docs.setdefault(document_prefix + text, v)
            self.questions.setdefault(query_prefix + stub_question(text), q)
        d = index.vectors.shape[1]
        self.rotation = None
        if rotate:
            rng = np.random.default_rng(99)
            self.rotation, _ = np.linalg.qr(rng.standard_normal((d, d)))
        self.out_dim = dim or d
        self.calls: list[tuple[str, int]] = []
        self.rng = np.random.default_rng(7)

    def _encode(self, texts: list[str], task_type: str | None) -> np.ndarray:
        out = np.empty((len(texts), self.out_dim), np.float32)
        d = min(self.out_dim, next(iter(self.docs.values())).shape[0])
        for i, t in enumerate(texts):
            v = self.questions.get(t)
            if v is None:
                v = self.docs.get(t)
            if v is None:  # unknown text: a random direction
                v = self.rng.standard_normal(len(next(iter(self.docs.values()))))
            v = np.asarray(v, np.float64)
            if self.rotation is not None:
                v = self.rotation @ v
            row = np.zeros(self.out_dim)
            row[:d] = v[:d]
            out[i] = row
        self.calls.append(("encode", len(texts)))
        return out


class StubWriter:
    name = "stub"
    model = "stub"
    label: str | None = None
    remote = False

    def write(self, texts: Sequence[str]) -> list[str | None]:
        return [stub_question(t) for t in texts]
