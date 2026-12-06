import uuid

import numpy as np
import pytest

from smolvec.adapters import normalize_metric, open_source
from smolvec.adapters.chroma import ChromaAdapter, chroma_metric
from smolvec.adapters.files import FilesAdapter
from smolvec.adapters.qdrant import QdrantAdapter
from smolvec.config import SourceConfig
from smolvec.errors import ConfigError, SourceError
from smolvec.snapshot import take_snapshot
from tests.adapters.export import to_chroma, to_files, to_qdrant
from tests.fixtures.synthetic import METRICS, make_index

chromadb = pytest.importorskip("chromadb")
qdrant_client = pytest.importorskip("qdrant_client")


def _index(metric="cosine"):
    return make_index(seed=1, n=300, dim=64, n_topics=10, metric=metric, plant=False)


def _sorted(snap):
    ids = snap.ids
    order = np.argsort(ids)
    texts = snap.texts()
    return (
        [ids[i] for i in order],
        np.asarray(snap.vectors)[order],
        [snap.metadata()[i] for i in order],
        [texts[i] for i in order] if texts else None,
        snap.meta.metric,
    )


def _expected(index):
    order = np.argsort(index.ids)
    return (
        [index.ids[i] for i in order],
        index.vectors[order],
        [{"source": index.sources[i]} for i in order],
        [index.texts[i] for i in order],
        index.metric,
    )


def _assert_same(got, want):
    assert got[0] == want[0]
    assert np.allclose(got[1], want[1], atol=1e-6)
    assert got[2] == want[2]
    assert got[3] == want[3]
    assert got[4] == want[4]


def _chroma_client(tmp_path):
    return chromadb.PersistentClient(path=str(tmp_path / "chroma"))


def _adapters(index, tmp_path):
    vectors, records = to_files(index, tmp_path)
    files = FilesAdapter(vectors, index.metric, records)
    client = _chroma_client(tmp_path)
    to_chroma(index, client, "docs")
    chroma = ChromaAdapter("docs", client=client)
    qclient = qdrant_client.QdrantClient(":memory:")
    to_qdrant(index, qclient, "docs")
    qdrant = QdrantAdapter("docs", client=qclient, id_field="chunk_id")
    return {"files": files, "chroma": chroma, "qdrant": qdrant}


@pytest.mark.parametrize("metric", METRICS)
def test_every_adapter_gives_the_same_snapshot(metric, tmp_path):
    index = _index(metric)
    want = _expected(index)
    for name, adapter in _adapters(index, tmp_path).items():
        info = adapter.describe()
        assert (info.count, info.dim, info.metric) == (300, 64, metric), name
        snap = take_snapshot(adapter, root=tmp_path / "snaps", name=name, batch_size=128)
        _assert_same(_sorted(snap), want)


def test_within_mode_picks_same_ids_from_every_adapter(tmp_path):
    index = _index()
    picked = []
    for name, adapter in _adapters(index, tmp_path).items():
        for run in ("a", "b"):
            snap = take_snapshot(
                adapter,
                root=tmp_path / "snaps",
                name=f"{name}-{run}",
                mode="within",
                sample_p=0.3,
                batch_size=50,
            )
            picked.append(sorted(snap.ids))
    assert all(p == picked[0] for p in picked)
    assert 50 < len(picked[0]) < 130


def test_chroma_default_collection_reads_as_l2(tmp_path):
    client = _chroma_client(tmp_path)
    to_chroma(_index(), client, "plain", space=None)
    assert ChromaAdapter("plain", client=client).describe().metric == "l2"


def test_chroma_legacy_metadata_space(tmp_path):
    client = _chroma_client(tmp_path)
    client.create_collection("legacy", metadata={"hnsw:space": "cosine"}, embedding_function=None)
    assert ChromaAdapter("legacy", client=client).describe().metric == "cosine"


def test_chroma_metric_parsing():
    assert chroma_metric({"hnsw": {"space": "ip"}}, None) == "dot"
    assert chroma_metric({"spann": {"space": "cosine"}}, None) == "cosine"
    assert chroma_metric(None, None) == "l2"
    with pytest.raises(SourceError):
        chroma_metric({"hnsw": {"space": "hamming"}}, None)


def test_chroma_missing_collection(tmp_path):
    with pytest.raises(SourceError, match="nope"):
        ChromaAdapter("nope", client=_chroma_client(tmp_path))


def test_qdrant_named_vectors(tmp_path):
    index = _index("dot")
    client = qdrant_client.QdrantClient(":memory:")
    to_qdrant(index, client, "named", vector_name="dense")
    with pytest.raises(ConfigError, match="dense"):
        QdrantAdapter("named", client=client)
    adapter = QdrantAdapter("named", client=client, vector_name="dense", id_field="chunk_id")
    snap = take_snapshot(adapter, root=tmp_path, name="n")
    _assert_same(_sorted(snap), _expected(index))


def test_qdrant_default_ids_are_point_ids(tmp_path):
    index = _index()
    client = qdrant_client.QdrantClient(":memory:")
    to_qdrant(index, client, "docs")
    snap = take_snapshot(QdrantAdapter("docs", client=client), root=tmp_path, name="q")
    assert set(snap.ids) == {str(uuid.uuid5(uuid.NAMESPACE_URL, c)) for c in index.ids}
    assert {"chunk_id", "source"} <= set(snap.metadata()[0])


def test_qdrant_missing_id_field_is_an_error(tmp_path):
    client = qdrant_client.QdrantClient(":memory:")
    to_qdrant(_index(), client, "docs")
    adapter = QdrantAdapter("docs", client=client, id_field="not_there")
    with pytest.raises(SourceError, match="not_there"):
        take_snapshot(adapter, root=tmp_path, name="q")


def test_files_jsonl_records_and_no_records(tmp_path):
    index = _index("l2")
    vectors, records = to_files(index, tmp_path, fmt="jsonl")
    snap = take_snapshot(FilesAdapter(vectors, "l2", records), root=tmp_path, name="j")
    _assert_same(_sorted(snap), _expected(index))
    bare = take_snapshot(FilesAdapter(vectors, "euclidean"), root=tmp_path, name="bare")
    assert bare.ids[:3] == ["0", "1", "2"]
    assert bare.texts() is None
    assert bare.meta.metric == "l2"


def test_files_requires_metric_and_matching_rows(tmp_path):
    index = _index()
    vectors, records = to_files(index, tmp_path)
    with pytest.raises(ConfigError, match="metric"):
        FilesAdapter(vectors, "", records)
    np.save(tmp_path / "short.npy", index.vectors[:10])
    with pytest.raises(ConfigError, match="rows"):
        FilesAdapter(tmp_path / "short.npy", "cosine", records)


def test_open_source_factory(tmp_path):
    vectors, records = to_files(_index(), tmp_path)
    cfg = SourceConfig(type="files", vectors=str(vectors), records=str(records), metric="ip")
    assert open_source(cfg).describe().metric == "dot"
    with pytest.raises(ConfigError, match="DATABASE_URL"):
        open_source(SourceConfig(type="pgvector", collection="docs"))
    with pytest.raises(ConfigError, match="vectors"):
        open_source(SourceConfig(type="files"))


def test_normalize_metric():
    assert normalize_metric(" IP ") == "dot"
    assert normalize_metric("manhattan") == "l1"
    with pytest.raises(ConfigError):
        normalize_metric("hamming")
