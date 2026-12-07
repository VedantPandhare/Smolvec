"""sentence-transformers embedder, local CPU (extra: smolvec[st])."""

from __future__ import annotations

from typing import Any

import numpy as np

from smolvec.embedders.base import Embedder
from smolvec.embedders.presets import PrefixSettings, resolve_prefixes
from smolvec.errors import ConfigError


class STEmbedder(Embedder):
    remote = False

    def __init__(self, model: Any, name: str, prefixes: PrefixSettings, batch_size: int = 32):
        super().__init__(prefixes)
        self.model = model
        self.name = f"st:{name}"
        self.batch_size = batch_size

    @property
    def dim(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def _encode(self, texts: list[str], task_type: str | None) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), np.float32)
        out = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        return np.asarray(out, np.float32)


def load_st(
    name: str,
    *,
    preset: str = "auto",
    query_prefix: str = "",
    document_prefix: str = "",
    trust_remote_code: bool = False,
    model: Any = None,
) -> STEmbedder:
    """Load a sentence-transformers model on CPU (or wrap a given one, for tests)."""
    if model is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ConfigError(
                "The st embedder needs sentence-transformers: pip install 'smolvec[st]'"
            ) from e
        model = SentenceTransformer(name, device="cpu", trust_remote_code=trust_remote_code)
    prompts = dict(getattr(model, "prompts", None) or {})
    prefixes = resolve_prefixes(name, preset, query_prefix, document_prefix, prompts)
    return STEmbedder(model, name, prefixes)
