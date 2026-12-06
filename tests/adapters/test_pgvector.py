"""pgvector tests. They need a PostgreSQL with pgvector: set SMOLVEC_TEST_PG_DSN (CI does)."""

import os
import uuid

import numpy as np
import pytest

from smolvec.adapters.pgvector import PgvectorAdapter, metrics_from_indexdefs
from smolvec.errors import ConfigError, SourceError
from smolvec.snapshot import take_snapshot
from tests.fixtures.synthetic import METRICS, make_index

psycopg = pytest.importorskip("psycopg")
DSN = os.environ.get("SMOLVEC_TEST_PG_DSN")
needs_pg = pytest.mark.skipif(not DSN, reason="set SMOLVEC_TEST_PG_DSN to run pgvector tests")
OPCLASS = {"cosine": "vector_cosine_ops", "dot": "vector_ip_ops", "l2": "vector_l2_ops"}


def test_metrics_from_indexdefs():
    defs = [
        "CREATE INDEX a ON public.docs USING hnsw (embedding vector_cosine_ops)",
        'CREATE INDEX b ON public.docs USING ivfflat ("embedding" halfvec_l2_ops) WITH (lists=1)',
        "CREATE INDEX c ON public.docs USING btree (source)",
        "CREATE INDEX d ON public.docs USING hnsw (other vector_ip_ops)",
    ]
    assert metrics_from_indexdefs(defs, "embedding") == {"cosine", "l2"}
    assert metrics_from_indexdefs(defs[3:], "other") == {"dot"}
    assert metrics_from_indexdefs(defs[2:3], "embedding") == set()


@pytest.fixture
def pg():
    if not DSN:
        pytest.skip("set SMOLVEC_TEST_PG_DSN to run pgvector tests")
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        tables: list[str] = []

        def make_table(index, *, opclass=None, vtype="vector", with_text=True):
            name = f"t_{uuid.uuid4().hex[:10]}"
            tables.append(name)
            dim = index.vectors.shape[1]
            text_col = ", body text" if with_text else ""
            conn.execute(
                f"CREATE TABLE {name} (chunk_id text PRIMARY KEY, emb {vtype}({dim}), "
                f"source text{text_col})"
            )
            cols = "chunk_id, emb, source" + (", body" if with_text else "")
            marks = "%s, %s::" + vtype + ", %s" + (", %s" if with_text else "")
            with conn.cursor() as cur:
                rows = []
                for cid, v, s, t in zip(
                    index.ids, index.vectors, index.sources, index.texts, strict=True
                ):
                    vec = "[" + ",".join(repr(float(x)) for x in v) + "]"
                    rows.append((cid, vec, s, t) if with_text else (cid, vec, s))
                cur.executemany(f"INSERT INTO {name} ({cols}) VALUES ({marks})", rows)
            if opclass:
                conn.execute(f"CREATE INDEX ON {name} USING hnsw (emb {opclass})")
            return name

        yield conn, make_table
        for t in tables:
            conn.execute(f"DROP TABLE IF EXISTS {t}")


def _index(metric="cosine"):
    return make_index(seed=4, n=300, dim=32, n_topics=10, metric=metric, plant=False)


def _adapter(table, **kw):
    kw.setdefault("vector_field", "emb")
    kw.setdefault("id_field", "chunk_id")
    kw.setdefault("text_field", "body")
    return PgvectorAdapter(table, dsn=DSN, **kw)


@needs_pg
@pytest.mark.parametrize("metric", METRICS)
def test_snapshot_matches_source_and_detects_metric(pg, metric, tmp_path):
    _, make_table = pg
    index = _index(metric)
    table = make_table(index, opclass=OPCLASS[metric])
    adapter = _adapter(table)
    info = adapter.describe()
    assert (info.count, info.dim, info.metric) == (300, 32, metric)
    snap = take_snapshot(adapter, root=tmp_path, name="pg", batch_size=64)
    order, got = np.argsort(index.ids), np.argsort(snap.ids)
    assert [snap.ids[i] for i in got] == [index.ids[i] for i in order]
    assert np.allclose(np.asarray(snap.vectors)[got], index.vectors[order], atol=1e-6)
    assert [snap.texts()[i] for i in got] == [index.texts[i] for i in order]
    assert snap.metadata()[got[0]] == {"source": index.sources[order[0]]}
    adapter.close()


@needs_pg
def test_writes_are_impossible(pg):
    _, make_table = pg
    table = make_table(_index(), opclass="vector_cosine_ops")
    adapter = _adapter(table)
    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        adapter.conn.execute(f"DELETE FROM {table}")
    adapter.conn.rollback()
    list(adapter.iter_batches(100))  # reading still works after the failed write
    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        adapter.conn.execute(f"INSERT INTO {table} (chunk_id) VALUES ('x')")
    adapter.close()


@needs_pg
def test_no_index_needs_explicit_metric(pg, tmp_path):
    _, make_table = pg
    table = make_table(_index("dot"))
    with pytest.raises(ConfigError, match="source.metric"):
        _adapter(table)
    assert _adapter(table, metric="ip").describe().metric == "dot"


@needs_pg
def test_null_vector_becomes_nan_row_and_no_text_column(pg, tmp_path):
    conn, make_table = pg
    table = make_table(_index(), opclass="vector_l2_ops", with_text=False)
    conn.execute(f"INSERT INTO {table} (chunk_id, source) VALUES ('empty', 's')")
    snap = take_snapshot(_adapter(table), root=tmp_path, name="n")
    row = snap.ids.index("empty")
    assert np.isnan(np.asarray(snap.vectors)[row]).all()
    assert snap.texts() is None


@needs_pg
def test_halfvec(pg, tmp_path):
    conn, make_table = pg
    if conn.execute("SELECT to_regtype('halfvec')").fetchone()[0] is None:
        pytest.skip("this pgvector has no halfvec (needs >= 0.7)")
    index = _index()
    table = make_table(index, opclass="halfvec_cosine_ops", vtype="halfvec")
    snap = take_snapshot(_adapter(table), root=tmp_path, name="h")
    order, got = np.argsort(index.ids), np.argsort(snap.ids)
    assert np.allclose(np.asarray(snap.vectors)[got], index.vectors[order], atol=2e-3)
    assert snap.meta.metric == "cosine"


@needs_pg
def test_missing_table_and_columns(pg):
    _, make_table = pg
    with pytest.raises(SourceError, match="not found"):
        _adapter("no_such_table")
    table = make_table(_index(), opclass="vector_cosine_ops")
    with pytest.raises(ConfigError, match="vector_field"):
        _adapter(table, vector_field="nope")
    with pytest.raises(ConfigError, match="id_field"):
        _adapter(table, id_field="nope")


def test_missing_database_url(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(ConfigError, match="DATABASE_URL"):
        PgvectorAdapter("docs")
