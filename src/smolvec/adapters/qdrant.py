"""Qdrant (server, or local folder). Read-only: only get_collection, count and scroll."""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

from smolvec.adapters.base import Batch, SourceInfo, split_payload, to_vectors
from smolvec.errors import ConfigError, SourceError

_DISTANCES = {"cosine": "cosine", "dot": "dot", "euclid": "l2", "manhattan": "l1"}


class QdrantAdapter:
    source_type = "qdrant"

    def __init__(
        self,
        collection: str,
        url: str = "",
        path: str = "",
        vector_name: str = "",
        text_field: str = "text",
        id_field: str = "",
        client: Any = None,
    ) -> None:
        if not collection:
            raise ConfigError("source.collection is required for Qdrant")
        if client is None:
            try:
                from qdrant_client import QdrantClient
            except ImportError as e:
                msg = "Qdrant support is not installed: pip install smolvec[qdrant]"
                raise ConfigError(msg) from e
            if url:
                client = QdrantClient(url=url, api_key=os.environ.get("QDRANT_API_KEY"))
            elif path:
                client = QdrantClient(path=path)
            else:
                raise ConfigError("set source.url or source.path for Qdrant")
        self.client = client
        self.name = collection
        self.text_field = text_field
        self.id_field = id_field
        try:
            info = client.get_collection(collection)
        except Exception as e:
            raise SourceError(f"cannot open Qdrant collection {collection!r}: {e}") from e

        params = info.config.params.vectors
        if isinstance(params, dict):
            if not vector_name:
                names = ", ".join(sorted(params))
                raise ConfigError(f"collection has named vectors ({names}): set source.vector_name")
            if vector_name not in params:
                raise ConfigError(f"no vector named {vector_name!r} in {collection!r}")
            params = params[vector_name]
            self.vector_name: str | None = vector_name
        else:
            if vector_name:
                raise ConfigError(f"{collection!r} has a single unnamed vector; unset vector_name")
            self.vector_name = None
        if getattr(params, "multivector_config", None) is not None:
            raise SourceError("multivector collections are not supported")
        distance = str(getattr(params.distance, "value", params.distance)).lower()
        if distance not in _DISTANCES:
            raise SourceError(f"unsupported Qdrant distance {distance!r}")
        self.metric = _DISTANCES[distance]
        self.dim = int(params.size)

    def describe(self) -> SourceInfo:
        count = self.client.count(self.name, exact=True).count
        return SourceInfo("qdrant", self.name, int(count), self.dim, self.metric)

    def iter_batches(self, batch_size: int) -> Iterator[Batch]:
        offset = None
        with_vectors: Any = [self.vector_name] if self.vector_name else True
        while True:
            points, offset = self.client.scroll(
                self.name,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=with_vectors,
            )
            if points:
                ids, raw, metas, texts = [], [], [], []
                for p in points:
                    vector = p.vector[self.vector_name] if self.vector_name else p.vector
                    payload = p.payload or {}
                    if self.id_field and self.id_field not in payload:
                        raise SourceError(f"point {p.id} has no payload field {self.id_field!r}")
                    ids.append(str(payload[self.id_field]) if self.id_field else str(p.id))
                    text, meta = split_payload(payload, self.text_field, self.id_field)
                    raw.append(vector)
                    texts.append(text)
                    metas.append(meta)
                yield Batch(ids, to_vectors(raw, self.dim), metas, texts)
            if offset is None:
                return
