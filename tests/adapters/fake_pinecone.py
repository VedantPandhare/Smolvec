"""An in-memory stand-in for the Pinecone client that charges read units like the real one."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np


class FakeIndex:
    def __init__(self, records: dict[str, dict], namespace: str = "") -> None:
        self.records = records  # id -> {"values": [...], "metadata": {...}}
        self.namespace = namespace
        self.read_units = 0
        self.list_calls = 0
        self.fetch_calls = 0

    def describe_index_stats(self):
        key = self.namespace or "__default__"
        return SimpleNamespace(namespaces={key: SimpleNamespace(vector_count=len(self.records))})

    def list_paginated(self, *, limit=100, pagination_token=None, namespace=""):
        assert namespace == self.namespace
        assert limit <= 100
        self.read_units += 1
        self.list_calls += 1
        ids = sorted(self.records)
        start = int(pagination_token or 0)
        page = ids[start : start + limit]
        nxt = start + limit
        pagination = SimpleNamespace(next=str(nxt)) if nxt < len(ids) else None
        return SimpleNamespace(vectors=[SimpleNamespace(id=i) for i in page], pagination=pagination)

    def fetch(self, *, ids, namespace=""):
        assert namespace == self.namespace
        assert len(ids) <= 1000
        self.read_units += max(1, math.ceil(len(set(ids)) / 10))
        self.fetch_calls += 1
        found = {
            i: SimpleNamespace(
                values=self.records[i]["values"], metadata=self.records[i]["metadata"]
            )
            for i in ids
            if i in self.records
        }
        return SimpleNamespace(vectors=found)


class FakePinecone:
    def __init__(self, index: FakeIndex, metric="cosine", dim=8, serverless=True) -> None:
        self.index = index
        self.desc = SimpleNamespace(
            metric=metric,
            dimension=dim,
            host="fake-host",
            vector_type="dense",
            spec=SimpleNamespace(
                serverless=SimpleNamespace(cloud="aws") if serverless else None,
                pod=None if serverless else SimpleNamespace(pod_type="p1.x1"),
            ),
        )

    def describe_index(self, name):
        if name != "docs":
            raise RuntimeError("not found")
        return self.desc

    def Index(self, host=""):  # noqa: N802 - mirrors the real client
        assert host == "fake-host"
        return self.index


def fake_from_synthetic(index, namespace: str = "") -> tuple[FakePinecone, FakeIndex]:
    records = {
        cid: {"values": v.tolist(), "metadata": {"text": t, "source": s}}
        for cid, v, t, s in zip(index.ids, index.vectors, index.texts, index.sources, strict=True)
    }
    fake_index = FakeIndex(records, namespace)
    metric = {"cosine": "cosine", "dot": "dotproduct", "l2": "euclidean"}[index.metric]
    return FakePinecone(fake_index, metric, int(np.asarray(index.vectors).shape[1])), fake_index
