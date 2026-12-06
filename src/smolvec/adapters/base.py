"""What every source adapter provides. Adapters only ever read."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from smolvec.errors import SourceError

METRICS = ("cosine", "dot", "l2", "l1")


@dataclass(frozen=True)
class SourceInfo:
    source_type: str
    collection: str
    count: int  # records in the source
    dim: int
    metric: str  # one of METRICS


@dataclass
class Batch:
    ids: list[str]
    vectors: np.ndarray  # float32 [B, D], raw
    metadata: list[dict[str, Any]]
    texts: list[str | None]
    scanned: int | None = None  # records looked at to make this batch (if sampled at source)

    def __post_init__(self) -> None:
        n = len(self.ids)
        if not (len(self.vectors) == len(self.metadata) == len(self.texts) == n):
            raise SourceError("batch fields have different lengths")

    def select(self, mask: np.ndarray) -> Batch:
        idx = np.flatnonzero(mask)
        return Batch(
            ids=[self.ids[i] for i in idx],
            vectors=self.vectors[idx],
            metadata=[self.metadata[i] for i in idx],
            texts=[self.texts[i] for i in idx],
        )


class SourceAdapter(Protocol):
    source_type: str

    def describe(self) -> SourceInfo: ...

    def iter_batches(self, batch_size: int) -> Iterator[Batch]: ...


def to_vectors(rows: Any, dim: int | None = None) -> np.ndarray:
    """Stack raw vectors as float32 [B, D]; a ragged or wrong-width batch is a hard error."""
    try:
        arr = np.asarray(rows, dtype=np.float32)
    except ValueError as e:
        raise SourceError(f"vectors have different dimensions: {e}") from e
    if arr.ndim != 2:
        raise SourceError(f"expected a 2-D array of vectors, got shape {arr.shape}")
    if dim is not None and arr.shape[1] != dim:
        raise SourceError(f"wrong dimension: got {arr.shape[1]}, index has {dim}")
    return arr


def split_payload(
    payload: dict[str, Any] | None, text_field: str, id_field: str
) -> tuple[str | None, dict[str, Any]]:
    """Separate the chunk text from the rest of the metadata (the id field is dropped)."""
    meta = dict(payload or {})
    text = meta.pop(text_field, None) if text_field else None
    if id_field:
        meta.pop(id_field, None)
    return (None if text is None else str(text)), meta
