"""Files: a .npy of vectors plus an optional .parquet / .jsonl of records (same row order)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.json as pajson
import pyarrow.parquet as pq

from smolvec.adapters.base import Batch, SourceInfo, split_payload, to_vectors
from smolvec.errors import ConfigError, SourceError


class FilesAdapter:
    source_type = "files"

    def __init__(
        self,
        vectors: str | Path,
        metric: str,
        records: str | Path | None = None,
        text_field: str = "text",
        id_field: str = "",
    ) -> None:
        from smolvec.adapters import normalize_metric

        if not metric:
            raise ConfigError("source.metric is required for type = 'files' (cosine|dot|l2|l1)")
        self.metric = normalize_metric(metric)
        self.path = Path(vectors)
        try:
            self.vectors = np.load(self.path, mmap_mode="r")
        except (OSError, ValueError) as e:
            raise SourceError(f"cannot read vectors from {self.path}: {e}") from e
        if self.vectors.ndim != 2:
            raise SourceError(f"{self.path}: expected shape [N, D], got {self.vectors.shape}")
        self.records = self._read_records(Path(records)) if records else None
        if self.records is not None and self.records.num_rows != self.vectors.shape[0]:
            raise ConfigError(
                f"records has {self.records.num_rows} rows but vectors has {self.vectors.shape[0]}"
            )
        self.text_field = text_field
        columns = self.records.column_names if self.records is not None else []
        self.id_field = id_field or ("id" if "id" in columns else "")
        if id_field and id_field not in columns:
            raise ConfigError(f"id_field {id_field!r} is not a column of the records file")

    @staticmethod
    def _read_records(path: Path) -> pa.Table:
        try:
            if path.suffix == ".parquet":
                return pq.read_table(path)
            if path.suffix in (".jsonl", ".ndjson", ".json"):
                return pajson.read_json(path)
        except (OSError, pa.ArrowInvalid) as e:
            raise SourceError(f"cannot read records from {path}: {e}") from e
        raise ConfigError(f"records must be .parquet or .jsonl, got {path.name}")

    def describe(self) -> SourceInfo:
        n, d = self.vectors.shape
        return SourceInfo("files", self.path.stem, int(n), int(d), self.metric)

    def iter_batches(self, batch_size: int) -> Iterator[Batch]:
        n, d = self.vectors.shape
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            vectors = to_vectors(self.vectors[start:stop], d)
            if self.records is None:
                rows: list[dict] = [{} for _ in range(stop - start)]
            else:
                rows = self.records.slice(start, stop - start).to_pylist()
            ids, texts, metas = [], [], []
            for offset, row in enumerate(rows):
                ids.append(str(row[self.id_field]) if self.id_field else str(start + offset))
                text, meta = split_payload(row, self.text_field, self.id_field)
                texts.append(text)
                metas.append(meta)
            yield Batch(ids, vectors, metas, texts)
