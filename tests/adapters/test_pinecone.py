import numpy as np
import pytest

from smolvec.adapters.pinecone import PineconeAdapter
from smolvec.errors import ConfigError, SourceError
from smolvec.preflight import pinecone_fit, pinecone_read_units
from smolvec.snapshot import take_snapshot
from tests.adapters.fake_pinecone import fake_from_synthetic
from tests.fixtures.synthetic import METRICS, make_index


def _index(metric="cosine", n=1000):
    return make_index(seed=2, n=n, dim=32, n_topics=10, metric=metric, plant=False)


def _adapter(index, cap=None, namespace=""):
    client, fake = fake_from_synthetic(index, namespace)
    return PineconeAdapter("docs", namespace=namespace, max_read_units=cap, client=client), fake


@pytest.mark.parametrize("metric", METRICS)
def test_full_snapshot_matches_source(metric, tmp_path):
    index = _index(metric)
    adapter, fake = _adapter(index)
    info = adapter.describe()
    assert (info.count, info.dim, info.metric) == (1000, 32, metric)
    snap = take_snapshot(adapter, root=tmp_path, name="p", batch_size=1000)
    order = np.argsort(index.ids)
    got = np.argsort(snap.ids)
    assert [snap.ids[i] for i in got] == [index.ids[i] for i in order]
    assert np.allclose(np.asarray(snap.vectors)[got], index.vectors[order])
    assert snap.texts()[got[0]] == index.texts[order[0]]
    assert snap.metadata()[got[0]] == {"source": index.sources[order[0]]}
    assert snap.meta.complete
    assert fake.read_units == adapter.budget.used <= pinecone_read_units(1000, 1.0)


def test_within_mode_fetches_only_sampled_ids(tmp_path):
    index = _index(n=5000)
    adapter, fake = _adapter(index)
    snap = take_snapshot(adapter, root=tmp_path, name="w", mode="within", sample_p=0.05)
    assert 180 < snap.meta.count < 320
    fetched_ru = fake.read_units - fake.list_calls
    assert fake.list_calls == 50
    assert fetched_ru <= np.ceil(snap.meta.count / 10) + 1  # sampled before fetch
    assert fake.read_units <= pinecone_read_units(5000, 0.05)


def test_sampled_ids_match_other_sources(tmp_path):
    from smolvec.adapters.files import FilesAdapter
    from tests.adapters.export import to_files

    index = _index(n=2000)
    adapter, _ = _adapter(index)
    a = take_snapshot(adapter, root=tmp_path, name="pc", mode="within", sample_p=0.2)
    vectors, records = to_files(index, tmp_path)
    b = take_snapshot(
        FilesAdapter(vectors, "cosine", records),
        root=tmp_path,
        name="f",
        mode="within",
        sample_p=0.2,
    )
    assert sorted(a.ids) == sorted(b.ids)


def test_budget_is_never_exceeded_and_snapshot_marked_incomplete(tmp_path):
    index = _index(n=3000)
    adapter, fake = _adapter(index, cap=150)
    snap = take_snapshot(adapter, root=tmp_path, name="cap", batch_size=1000)
    assert fake.read_units <= 150
    assert not snap.meta.complete
    assert "budget" in snap.meta.note
    assert 0 < snap.meta.count < 3000


def test_fit_gives_a_sample_that_stays_under_the_cap(tmp_path):
    index = _index(n=5000)
    p = pinecone_fit(5000, 200)
    assert p is not None and 0 < p < 1
    assert pinecone_read_units(5000, p) <= 200
    adapter, fake = _adapter(index, cap=200)
    snap = take_snapshot(adapter, root=tmp_path, name="fit", mode="within", sample_p=p)
    assert snap.meta.complete
    assert fake.read_units <= 200


def test_fit_none_when_listing_alone_is_over_cap():
    assert pinecone_fit(1_000_000, 5_000) is None
    assert pinecone_fit(500, 10_000) == 1.0


def test_namespace(tmp_path):
    index = _index(n=200)
    adapter, _ = _adapter(index, namespace="prod")
    assert adapter.describe().collection == "docs/prod"
    assert take_snapshot(adapter, root=tmp_path, name="ns").meta.count == 200


def test_missing_namespace_is_an_error():
    client, _ = fake_from_synthetic(_index(n=10))
    adapter = PineconeAdapter("docs", namespace="nope", client=client)
    with pytest.raises(SourceError, match="nope"):
        adapter.describe()


def test_pod_index_is_refused():
    from tests.adapters.fake_pinecone import FakeIndex, FakePinecone

    with pytest.raises(ConfigError, match="serverless"):
        PineconeAdapter("docs", client=FakePinecone(FakeIndex({}), serverless=False))


def test_document_index_is_refused_with_a_clear_message():
    # Indexes made with a schema (the console's "Schema definition") only accept the
    # documents API; the vectors API that smolvec uses is refused by Pinecone.
    from types import SimpleNamespace

    from tests.adapters.fake_pinecone import FakeIndex, FakePinecone

    client = FakePinecone(FakeIndex({}))
    field = SimpleNamespace(dimension=8, metric="cosine")
    client.desc.schema = SimpleNamespace(fields={"embedding": field})
    with pytest.raises(ConfigError, match="document"):
        PineconeAdapter("docs", client=client)


@pytest.mark.parametrize("fields", [{}, {"_values": "dense", "_sparse_values": "sparse"}])
def test_vector_index_schema_is_accepted(fields):
    # Real vector indexes (checked 2026-12-09, SDK 10.3) report the reserved fields.
    from types import SimpleNamespace

    from tests.adapters.fake_pinecone import FakeIndex, FakePinecone

    client = FakePinecone(FakeIndex({}))
    client.desc.schema = SimpleNamespace(fields=fields)
    PineconeAdapter("docs", client=client)


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="PINECONE_API_KEY"):
        PineconeAdapter("docs")


def test_unknown_index():
    client, _ = fake_from_synthetic(_index(n=10))
    with pytest.raises(SourceError, match="other"):
        PineconeAdapter("other", client=client)


def test_read_unit_estimate_matches_docs():
    # 1,000 ids: 10 list calls + 100 RUs to fetch + 1 per fetch call (rounding slack)
    assert pinecone_read_units(1000, 1.0) == 10 + 100 + 1
    assert pinecone_read_units(5_000_000, 1.0) == 50_000 + 500_000 + 5_000
    # sampling adds a small upper-bound margin
    assert 50 + 25 < pinecone_read_units(5000, 0.05) <= 50 + 25 + 10
