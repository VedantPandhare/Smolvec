"""Snapshots: a local, read-only copy of an index that every check runs on (SPEC §5.2)."""

from __future__ import annotations

import dataclasses
import json
import shutil
import struct
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from smolvec import __version__
from smolvec.adapters.base import Batch, SourceAdapter
from smolvec.errors import BudgetReached, ConfigError, SourceError
from smolvec.sampling import CHUNK_SALT, keep_mask

FORMAT_VERSION = 1
DEFAULT_ROOT = Path(".smolvec") / "snapshots"
_NPY_HEADER_LEN = 128  # fixed, so the row count can be rewritten in place at the end


@dataclass(frozen=True)
class SnapshotMeta:
    name: str
    source_type: str
    collection: str
    metric: str
    dim: int
    count: int  # rows stored in this snapshot
    source_count: int  # records in the source at snapshot time
    mode: str  # "full" | "within"
    sample_p: float
    sample_salt: str
    created_at: str
    smolvec_version: str = __version__
    format_version: int = FORMAT_VERSION
    embedding_model: str | None = None
    complete: bool = True  # False when reading stopped early (e.g. a read budget was reached)
    note: str | None = None

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> SnapshotMeta:
        data = json.loads(text)
        if data.get("format_version") != FORMAT_VERSION:
            raise ConfigError(f"unsupported snapshot format {data.get('format_version')}")
        return cls(**data)


def _npy_header(rows: int, dim: int) -> bytes:
    body = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {dim}), }}"
    body_len = _NPY_HEADER_LEN - 10
    if len(body) >= body_len:
        raise ValueError("shape too large for the fixed .npy header")
    text = body.ljust(body_len - 1) + "\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", body_len) + text.encode("latin1")


_IDS = pa.schema([("row", pa.int64()), ("id", pa.string())])
_META = pa.schema([("row", pa.int64()), ("metadata", pa.string())])
_TEXT = pa.schema([("row", pa.int64()), ("text", pa.string())])


class SnapshotWriter:
    """Streams batches into `<path>.partial/`, then renames it to `<path>` on finish."""

    def __init__(self, path: Path, dim: int) -> None:
        if path.exists():
            raise ConfigError(f"snapshot {path} already exists; pick another --name")
        self.path = path
        self.dim = dim
        self.partial = path.with_name(path.name + ".partial")
        if self.partial.exists():
            shutil.rmtree(self.partial)
        self.partial.mkdir(parents=True)
        self.rows = 0
        self.has_text = False
        self._vectors = open(self.partial / "vectors.npy", "wb")  # noqa: SIM115
        self._vectors.write(_npy_header(0, dim))
        self._ids = pq.ParquetWriter(self.partial / "ids.parquet", _IDS)
        self._meta = pq.ParquetWriter(self.partial / "metadata.parquet", _META)
        self._text = pq.ParquetWriter(self.partial / "text.parquet", _TEXT)

    def add(self, batch: Batch) -> None:
        if not batch.ids:
            return
        vectors = np.ascontiguousarray(batch.vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise SourceError(
                f"wrong dimension: chunk {batch.ids[0]!r} has {vectors.shape[-1]}, "
                f"index has {self.dim}"
            )
        rows = pa.array(range(self.rows, self.rows + len(batch.ids)), pa.int64())
        self._vectors.write(vectors.tobytes())
        self._ids.write_table(pa.table([rows, pa.array(batch.ids, pa.string())], schema=_IDS))
        meta = [json.dumps(m, sort_keys=True, default=str) for m in batch.metadata]
        self._meta.write_table(pa.table([rows, pa.array(meta, pa.string())], schema=_META))
        self._text.write_table(pa.table([rows, pa.array(batch.texts, pa.string())], schema=_TEXT))
        self.has_text = self.has_text or any(t is not None for t in batch.texts)
        self.rows += len(batch.ids)

    def _close_files(self) -> None:
        for writer in (self._ids, self._meta, self._text):
            writer.close()
        if not self._vectors.closed:
            self._vectors.seek(0)
            self._vectors.write(_npy_header(self.rows, self.dim))
            self._vectors.close()

    def finish(self, meta: SnapshotMeta) -> Snapshot:
        self._close_files()
        if not self.has_text:
            (self.partial / "text.parquet").unlink()
        meta = dataclasses.replace(meta, count=self.rows)
        (self.partial / "meta.json").write_text(meta.to_json(), encoding="utf-8")
        self.partial.rename(self.path)
        return Snapshot.open(self.path)

    def abort(self) -> None:
        try:
            self._close_files()
        finally:
            shutil.rmtree(self.partial, ignore_errors=True)


class Snapshot:
    def __init__(self, path: Path, meta: SnapshotMeta) -> None:
        self.path = path
        self.meta = meta

    @classmethod
    def open(cls, path: str | Path) -> Snapshot:
        path = Path(path)
        meta_file = path / "meta.json"
        if not meta_file.exists():
            raise ConfigError(f"{path} is not a smolvec snapshot (no meta.json)")
        return cls(path, SnapshotMeta.from_json(meta_file.read_text(encoding="utf-8")))

    @property
    def vectors(self) -> np.ndarray:
        """float32 [N, D] memory-mapped, read-only."""
        return np.load(self.path / "vectors.npy", mmap_mode="r")

    @property
    def ids(self) -> list[str]:
        return pq.read_table(self.path / "ids.parquet", columns=["id"])["id"].to_pylist()

    def metadata(self) -> list[dict[str, Any]]:
        col = pq.read_table(self.path / "metadata.parquet", columns=["metadata"])["metadata"]
        return [json.loads(m) for m in col.to_pylist()]

    def texts(self) -> list[str | None] | None:
        file = self.path / "text.parquet"
        if not file.exists():
            return None
        return pq.read_table(file, columns=["text"])["text"].to_pylist()


def default_name(collection: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")  # noqa: UP017
    return f"{collection or 'snapshot'}-{stamp}"


def take_snapshot(
    adapter: SourceAdapter,
    *,
    root: Path = DEFAULT_ROOT,
    name: str | None = None,
    mode: str = "full",
    sample_p: float = 1.0,
    batch_size: int = 1000,
    progress: Callable[[int], None] | None = None,
) -> Snapshot:
    """Read the source once and write a snapshot. `progress(n)` gets records read so far."""
    if mode not in ("full", "within"):
        raise ConfigError(f"mode must be 'full' or 'within', got {mode!r}")
    p = 1.0 if mode == "full" else sample_p
    info = adapter.describe()
    name = name or default_name(info.collection)
    writer = SnapshotWriter(root / name, info.dim)
    read = 0
    note = None

    def select(ids: list[str]) -> np.ndarray:
        return keep_mask(ids, p, CHUNK_SALT)

    if p < 1.0 and getattr(adapter, "accepts_select", False):
        batches = adapter.iter_batches(batch_size, select=select)  # type: ignore[call-arg]
    else:
        batches = adapter.iter_batches(batch_size)
    try:
        try:
            for batch in batches:
                read = batch.scanned if batch.scanned is not None else read + len(batch.ids)
                writer.add(batch if p >= 1.0 else batch.select(select(batch.ids)))
                if progress:
                    progress(read)
        except BudgetReached as e:
            note = f"incomplete: {e}"
        meta = SnapshotMeta(
            name=name,
            source_type=info.source_type,
            collection=info.collection,
            metric=info.metric,
            dim=info.dim,
            count=0,
            source_count=info.count,
            mode=mode,
            sample_p=p,
            sample_salt=CHUNK_SALT,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),  # noqa: UP017
            complete=note is None,
            note=note,
        )
        return writer.finish(meta)
    except BaseException:
        writer.abort()
        raise
