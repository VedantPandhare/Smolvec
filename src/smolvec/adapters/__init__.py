"""Source adapters. DB client libraries are imported lazily, inside each adapter."""

from __future__ import annotations

from smolvec.adapters.base import METRICS, Batch, SourceAdapter, SourceInfo
from smolvec.config import SourceConfig
from smolvec.errors import ConfigError

__all__ = ["METRICS", "Batch", "SourceAdapter", "SourceInfo", "normalize_metric", "open_source"]

_ALIASES = {
    "ip": "dot",
    "inner_product": "dot",
    "dotproduct": "dot",
    "euclid": "l2",
    "euclidean": "l2",
    "manhattan": "l1",
}


def normalize_metric(metric: str) -> str:
    m = metric.strip().lower()
    m = _ALIASES.get(m, m)
    if m not in METRICS:
        raise ConfigError(f"unknown metric {metric!r}; use one of {', '.join(METRICS)}")
    return m


def open_source(cfg: SourceConfig, max_read_units: int | None = None) -> SourceAdapter:
    """Build the read-only adapter for a `[source]` config section."""
    if cfg.type == "files":
        from smolvec.adapters.files import FilesAdapter

        if not cfg.vectors:
            raise ConfigError("source.vectors (path to a .npy) is required for type = 'files'")
        return FilesAdapter(
            cfg.vectors, cfg.metric, cfg.records or None, cfg.text_field, cfg.id_field
        )
    if cfg.type == "chroma":
        from smolvec.adapters.chroma import ChromaAdapter

        return ChromaAdapter(cfg.collection, path=cfg.path, url=cfg.url)
    if cfg.type == "qdrant":
        from smolvec.adapters.qdrant import QdrantAdapter

        return QdrantAdapter(
            cfg.collection,
            url=cfg.url,
            path=cfg.path,
            vector_name=cfg.vector_name,
            text_field=cfg.text_field,
            id_field=cfg.id_field,
        )
    if cfg.type == "pgvector":
        from smolvec.adapters.pgvector import PgvectorAdapter

        return PgvectorAdapter(
            cfg.collection,
            vector_field=cfg.vector_field,
            id_field=cfg.id_field,
            text_field=cfg.text_field,
            metric=cfg.metric,
        )
    if cfg.type == "pinecone":
        from smolvec.adapters.pinecone import PineconeAdapter

        return PineconeAdapter(
            cfg.collection,
            namespace=cfg.namespace,
            text_field=cfg.text_field,
            max_read_units=max_read_units,
        )
    raise ConfigError(f"unknown source type {cfg.type!r}")
