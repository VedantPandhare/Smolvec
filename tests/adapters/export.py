"""Load a synthetic index into each kind of source, the way a user's pipeline would."""

from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tests.fixtures.synthetic import SyntheticIndex

CHROMA_SPACE = {"cosine": "cosine", "dot": "ip", "l2": "l2"}


def to_files(
    index: SyntheticIndex, folder: Path, fmt: str = "parquet", hashes: bool = False
) -> tuple[Path, Path]:
    vectors = folder / "vectors.npy"
    np.save(vectors, index.vectors)
    cols = {"id": index.ids, "text": index.texts, "source": index.sources}
    if hashes:
        cols["content_hash"] = index.indexed_hashes
    table = pa.table(cols)
    records = folder / f"records.{fmt}"
    if fmt == "parquet":
        pq.write_table(table, records)
    else:
        import json

        with records.open("w", encoding="utf-8") as f:
            for row in table.to_pylist():
                f.write(json.dumps(row) + "\n")
    return vectors, records


def to_chroma(index: SyntheticIndex, client, name: str, space: str | None = "default"):
    kwargs = {}
    if space == "default":
        space = CHROMA_SPACE[index.metric]
    if space is not None:
        kwargs["configuration"] = {"hnsw": {"space": space}}
    col = client.create_collection(name, embedding_function=None, **kwargs)
    for start in range(0, len(index.ids), 500):
        sl = slice(start, start + 500)
        col.add(
            ids=index.ids[sl],
            embeddings=index.vectors[sl],
            documents=index.texts[sl],
            metadatas=[{"source": s} for s in index.sources[sl]],
        )
    return col


def to_qdrant(index: SyntheticIndex, client, name: str, vector_name: str | None = None):
    from qdrant_client import models

    distance = {
        "cosine": models.Distance.COSINE,
        "dot": models.Distance.DOT,
        "l2": models.Distance.EUCLID,
    }[index.metric]
    params = models.VectorParams(size=index.vectors.shape[1], distance=distance)
    client.create_collection(name, vectors_config={vector_name: params} if vector_name else params)
    points = []
    for cid, vector, text, source in zip(
        index.ids, index.vectors, index.texts, index.sources, strict=True
    ):
        points.append(
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, cid)),
                vector={vector_name: vector.tolist()} if vector_name else vector.tolist(),
                payload={"chunk_id": cid, "text": text, "source": source},
            )
        )
    client.upsert(name, points=points)
