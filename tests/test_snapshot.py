import json

import numpy as np
import pytest

from smolvec.adapters.base import Batch, SourceInfo
from smolvec.errors import ConfigError, SourceError
from smolvec.snapshot import Snapshot, SnapshotMeta, SnapshotWriter, take_snapshot


class FakeAdapter:
    source_type = "fake"

    def __init__(self, n=250, dim=8, texts=True, bad_row=None, metric="cosine"):
        rng = np.random.default_rng(0)
        self.vectors = rng.standard_normal((n, dim)).astype(np.float32)
        self.n, self.dim, self.with_text, self.bad_row, self.metric = n, dim, texts, bad_row, metric

    def describe(self):
        return SourceInfo("fake", "col", self.n, self.dim, self.metric)

    def iter_batches(self, batch_size):
        for start in range(0, self.n, batch_size):
            stop = min(start + batch_size, self.n)
            vectors = self.vectors[start:stop]
            if self.bad_row is not None and start <= self.bad_row < stop:
                vectors = np.zeros((stop - start, self.dim + 1), np.float32)
            ids = [f"id-{i}" for i in range(start, stop)]
            texts = [f"text {i}" if self.with_text else None for i in range(start, stop)]
            metas = [{"source": f"s{i // 3}", "n": i} for i in range(start, stop)]
            yield Batch(ids, vectors, metas, texts)


def test_full_snapshot_roundtrip(tmp_path):
    adapter = FakeAdapter()
    seen = []
    snap = take_snapshot(adapter, root=tmp_path, name="s1", batch_size=64, progress=seen.append)
    assert seen[-1] == 250
    assert snap.meta.count == snap.meta.source_count == 250
    assert snap.meta.metric == "cosine"
    assert snap.meta.mode == "full" and snap.meta.sample_p == 1.0
    vectors = snap.vectors
    assert isinstance(vectors, np.memmap)
    assert vectors.dtype == np.float32
    assert np.array_equal(vectors, adapter.vectors)
    assert snap.ids == [f"id-{i}" for i in range(250)]
    assert snap.metadata()[7] == {"n": 7, "source": "s2"}
    assert snap.texts()[3] == "text 3"
    reopened = Snapshot.open(tmp_path / "s1")
    assert reopened.meta == snap.meta
    assert not (tmp_path / "s1.partial").exists()


def test_meta_json_is_readable(tmp_path):
    take_snapshot(FakeAdapter(), root=tmp_path, name="s1")
    data = json.loads((tmp_path / "s1" / "meta.json").read_text())
    assert data["format_version"] == 1
    assert data["smolvec_version"]


def test_text_file_omitted_when_no_text(tmp_path):
    snap = take_snapshot(FakeAdapter(texts=False), root=tmp_path, name="s1")
    assert snap.texts() is None
    assert not (tmp_path / "s1" / "text.parquet").exists()


def test_within_mode_is_deterministic(tmp_path):
    a = take_snapshot(FakeAdapter(n=2000), root=tmp_path, name="a", mode="within", sample_p=0.1)
    b = take_snapshot(FakeAdapter(n=2000), root=tmp_path, name="b", mode="within", sample_p=0.1)
    assert a.ids == b.ids
    assert 150 < a.meta.count < 250
    assert a.meta.source_count == 2000
    assert a.meta.sample_p == 0.1


def test_existing_snapshot_name_is_refused(tmp_path):
    take_snapshot(FakeAdapter(), root=tmp_path, name="s1")
    with pytest.raises(ConfigError, match="already exists"):
        take_snapshot(FakeAdapter(), root=tmp_path, name="s1")


def test_wrong_dimension_aborts_and_cleans_up(tmp_path):
    with pytest.raises(SourceError, match="wrong dimension"):
        take_snapshot(FakeAdapter(bad_row=100), root=tmp_path, name="s1", batch_size=64)
    assert not (tmp_path / "s1").exists()
    assert not (tmp_path / "s1.partial").exists()


def test_empty_source_gives_empty_snapshot(tmp_path):
    snap = take_snapshot(FakeAdapter(n=0), root=tmp_path, name="s1")
    assert snap.meta.count == 0
    assert snap.vectors.shape == (0, 8)


def test_open_rejects_non_snapshot(tmp_path):
    with pytest.raises(ConfigError, match="not a smolvec snapshot"):
        Snapshot.open(tmp_path)


def test_writer_refuses_existing_path(tmp_path):
    (tmp_path / "x").mkdir()
    with pytest.raises(ConfigError):
        SnapshotWriter(tmp_path / "x", 4)


def test_meta_rejects_unknown_format():
    with pytest.raises(ConfigError, match="format"):
        SnapshotMeta.from_json('{"format_version": 99}')
