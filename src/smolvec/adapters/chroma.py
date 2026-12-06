"""Chroma (local folder or server). Read-only: only `get` and `count` are called."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from urllib.parse import urlparse

from smolvec.adapters.base import Batch, SourceInfo, to_vectors
from smolvec.errors import ConfigError, SourceError

_SPACES = {"l2": "l2", "ip": "dot", "cosine": "cosine"}


def chroma_metric(configuration: dict[str, Any] | None, metadata: dict[str, Any] | None) -> str:
    """Metric of a collection: configuration hnsw/spann space, legacy `hnsw:space`, else l2."""
    space = None
    for key in ("hnsw", "spann"):
        sub = (configuration or {}).get(key) or {}
        if sub.get("space"):
            space = sub["space"]
            break
    legacy = (metadata or {}).get("hnsw:space")
    if legacy:
        space = legacy
    space = str(space or "l2").lower()
    if space not in _SPACES:
        raise SourceError(f"unsupported Chroma space {space!r}")
    return _SPACES[space]


class ChromaAdapter:
    source_type = "chroma"

    def __init__(self, collection: str, path: str = "", url: str = "", client: Any = None) -> None:
        if not collection:
            raise ConfigError("source.collection is required for Chroma")
        if client is None:
            try:
                import chromadb
            except ImportError as e:
                msg = "Chroma support is not installed: pip install smolvec[chroma]"
                raise ConfigError(msg) from e
            if path:
                client = chromadb.PersistentClient(path=path)
            elif url:
                u = urlparse(url)
                client = chromadb.HttpClient(
                    host=u.hostname or "localhost",
                    port=u.port or (443 if u.scheme == "https" else 8000),
                    ssl=u.scheme == "https",
                )
            else:
                raise ConfigError("set source.path (local folder) or source.url for Chroma")
        try:
            self.collection = client.get_collection(collection)
        except Exception as e:  # chroma raises several types for "not found"
            raise SourceError(f"cannot open Chroma collection {collection!r}: {e}") from e
        self.name = collection

    def describe(self) -> SourceInfo:
        col = self.collection
        first = col.get(include=["embeddings"], limit=1)
        embeddings = first.get("embeddings")
        dim = len(embeddings[0]) if embeddings is not None and len(embeddings) else 0
        metric = chroma_metric(getattr(col, "configuration", None), col.metadata)
        return SourceInfo("chroma", self.name, int(col.count()), dim, metric)

    def iter_batches(self, batch_size: int) -> Iterator[Batch]:
        offset = 0
        dim = None
        while True:
            page = self.collection.get(
                include=["embeddings", "metadatas", "documents"], limit=batch_size, offset=offset
            )
            ids = list(page["ids"])
            if not ids:
                return
            vectors = to_vectors(page["embeddings"], dim)
            dim = vectors.shape[1]
            metas = [dict(m or {}) for m in (page.get("metadatas") or [None] * len(ids))]
            texts = list(page.get("documents") or [None] * len(ids))
            yield Batch(ids, vectors, metas, texts)
            offset += len(ids)
