"""Pinecone (serverless). Lists ids, applies the sampling rule, then fetches only selected ids.

Every call costs read units (RUs), so a hard budget is enforced before each call.
Costs (docs.pinecone.io, checked 2026-12-06): list = 1 RU per call (<= 100 ids);
fetch = 1 RU per 10 records, minimum 1, at most 1,000 ids per call.
The API key comes only from the PINECONE_API_KEY environment variable.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

from smolvec.adapters.base import Batch, SourceInfo, split_payload, to_vectors
from smolvec.errors import BudgetReached, ConfigError, SourceError

LIST_PAGE = 100
FETCH_MAX_IDS = 1000


def fetch_units(n_ids: int) -> int:
    return max(1, math.ceil(n_ids / 10))


class ReadBudget:
    def __init__(self, max_units: int | None) -> None:
        self.max_units = max_units
        self.used = 0

    def charge(self, units: int, what: str) -> None:
        if self.max_units is not None and self.used + units > self.max_units:
            raise BudgetReached(
                f"Pinecone read budget reached: {self.used:,} of {self.max_units:,} read units "
                f"used; the next {what} needs {units}"
            )
        self.used += units


class PineconeAdapter:
    source_type = "pinecone"
    accepts_select = True  # sampling happens before fetch, so unselected ids cost nothing

    def __init__(
        self,
        index_name: str,
        namespace: str = "",
        text_field: str = "text",
        max_read_units: int | None = None,
        client: Any = None,
    ) -> None:
        from smolvec.adapters import normalize_metric

        if not index_name:
            raise ConfigError("source.collection (the index name) is required for Pinecone")
        if client is None:
            try:
                from pinecone import Pinecone
            except ImportError as e:
                msg = "Pinecone support is not installed: pip install smolvec[pinecone]"
                raise ConfigError(msg) from e
            key = os.environ.get("PINECONE_API_KEY")
            if not key:
                raise ConfigError("set the PINECONE_API_KEY environment variable")
            client = Pinecone(api_key=key)
        try:
            desc = client.describe_index(index_name)
        except Exception as e:
            raise SourceError(f"cannot open Pinecone index {index_name!r}: {e}") from None
        if getattr(desc.spec, "serverless", None) is None:
            raise ConfigError(
                "listing ids only works on serverless indexes. For pod-based indexes, export "
                "your vectors to .npy/.parquet and use source type 'files'."
            )
        # Vector indexes report reserved fields (_values, _sparse_values); document
        # indexes have user-named fields and refuse the vectors API.
        fields = getattr(getattr(desc, "schema", None), "fields", None) or {}
        if any(not str(name).startswith("_") for name in fields):
            raise ConfigError(
                f"{index_name!r} is a Pinecone document index (created with a schema). smolvec "
                "reads vector indexes only for now; document index support is planned. Export "
                "your vectors to .npy/.parquet and use source type 'files' meanwhile."
            )
        if getattr(desc, "vector_type", "dense") != "dense":
            raise SourceError("only dense Pinecone indexes are supported")
        self.name = index_name
        self.namespace = namespace
        self.text_field = text_field
        self.metric = normalize_metric(str(desc.metric))
        self.dim = int(desc.dimension)
        self.index = client.Index(host=desc.host)
        self.budget = ReadBudget(max_read_units)

    def describe(self) -> SourceInfo:
        stats = self.index.describe_index_stats()
        key = self.namespace or "__default__"
        summary = (stats.namespaces or {}).get(key)
        if summary is None:
            names = ", ".join(sorted(stats.namespaces or {})) or "none"
            raise SourceError(f"namespace {key!r} not found (namespaces: {names})")
        label = f"{self.name}/{self.namespace}" if self.namespace else self.name
        return SourceInfo("pinecone", label, int(summary.vector_count), self.dim, self.metric)

    def iter_batches(
        self, batch_size: int, select: Callable[[list[str]], np.ndarray] | None = None
    ) -> Iterator[Batch]:
        fetch_size = max(1, min(batch_size, FETCH_MAX_IDS))
        token = None
        pending: list[str] = []
        scanned = 0
        while True:
            self.budget.charge(1, "list call")
            page = self.index.list_paginated(
                limit=LIST_PAGE, pagination_token=token, namespace=self.namespace
            )
            ids = [v.id for v in page.vectors or []]
            scanned += len(ids)
            if select is not None and ids:
                ids = [i for i, keep in zip(ids, select(ids), strict=True) if keep]
            pending.extend(ids)
            token = page.pagination.next if page.pagination else None
            while len(pending) >= fetch_size or (token is None and pending):
                chunk, pending = pending[:fetch_size], pending[fetch_size:]
                yield self._fetch(chunk, scanned)
            if token is None:
                return

    def _fetch(self, ids: list[str], scanned: int) -> Batch:
        self.budget.charge(fetch_units(len(ids)), f"fetch of {len(ids)} records")
        found = self.index.fetch(ids=ids, namespace=self.namespace).vectors or {}
        out_ids, raw, metas, texts = [], [], [], []
        for cid in ids:
            record = found.get(cid)
            if record is None:  # deleted between list and fetch
                continue
            if not record.values:
                raise SourceError(f"record {cid!r} has no dense values")
            text, meta = split_payload(dict(record.metadata or {}), self.text_field, "")
            out_ids.append(cid)
            raw.append(record.values)
            metas.append(meta)
            texts.append(text)
        vectors = to_vectors(raw, self.dim) if raw else np.zeros((0, self.dim), np.float32)
        return Batch(out_ids, vectors, metas, texts, scanned=scanned)
