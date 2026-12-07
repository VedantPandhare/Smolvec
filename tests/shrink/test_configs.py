import json
import os
import uuid

import numpy as np
import pytest

from smolvec.shrink.configs import (
    Target,
    faiss_snippet,
    pgvector_sql,
    pinecone_note,
    qdrant_config,
    write_configs,
)
from smolvec.shrink.grid import Cell
from smolvec.shrink.overlap import CellResult
from smolvec.shrink.recommend import make_rows

FULL = 32


def _row(dims, precision, oversample=1, tolerant=0.97):
    (r,) = make_rows([CellResult(Cell(dims, precision), oversample, tolerant, tolerant)], 100, FULL)
    return r


def _data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, FULL)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


SETTINGS = [
    (FULL, "float32", 1),
    (FULL, "float16", 1),
    (FULL, "int8", 4),
    (FULL, "binary", 8),
    (16, "float32", 1),
    (16, "float16", 1),
    (16, "int8", 2),
    (16, "binary", 4),
]


# --- FAISS -------------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["cosine", "dot", "l2", "l1"])
@pytest.mark.parametrize(("dims", "precision", "oversample"), SETTINGS)
def test_faiss_snippet_runs(metric, dims, precision, oversample):
    pytest.importorskip("faiss")
    code = faiss_snippet(_row(dims, precision, oversample), Target(metric, FULL, True))
    ns: dict = {}
    exec(compile(code, "compression_config.faiss.py", "exec"), ns)
    x = _data()
    ids = ns["search"](ns["build_index"](x), x[:5], k=10)
    assert ids.shape == (5, 10)
    assert (ids >= 0).all()
    if precision == "float32" and dims == FULL:
        assert (ids[:, 0] == np.arange(5)).all()  # each query finds itself first


# --- Qdrant ------------------------------------------------------------------------------

qdrant_client = pytest.importorskip("qdrant_client")
models = qdrant_client.models


def _apply_qdrant(client, cfg, named=""):
    name = f"c_{uuid.uuid4().hex[:8]}"
    x = _data()
    if cfg["create_collection"]:
        body = cfg["create_collection"]["vectors"]
        params = models.VectorParams.model_validate(body[named] if named else body)
        client.create_collection(name, vectors_config={named: params} if named else params)
        dims = params.size
    else:
        params = models.VectorParams(size=FULL, distance=models.Distance.COSINE)
        client.create_collection(name, vectors_config={named: params} if named else params)
        dims = FULL
        upd = cfg["update_collection"]
        if named:
            q = upd["vectors"][named]["quantization_config"]
            client.update_collection(
                name,
                vectors_config={named: models.VectorParamsDiff(quantization_config=_quant(q))},
            )
        else:
            client.update_collection(name, quantization_config=_quant(upd["quantization_config"]))
    vecs = x[:, :dims] / np.linalg.norm(x[:, :dims], axis=1, keepdims=True)
    client.upsert(
        name,
        [
            models.PointStruct(id=i, vector={named: v.tolist()} if named else v.tolist())
            for i, v in enumerate(vecs)
        ],
        wait=True,
    )
    sp = cfg["search_params"]
    params = models.SearchParams.model_validate(sp) if sp else None
    res = client.query_points(
        name, query=vecs[0].tolist(), using=named or None, limit=10, search_params=params
    )
    client.delete_collection(name)
    return res.points


def _quant(q):
    if "scalar" in q:
        return models.ScalarQuantization.model_validate(q)
    return models.BinaryQuantization.model_validate(q)


@pytest.fixture(params=["memory", "server"])
def qdrant(request):
    if request.param == "memory":
        return qdrant_client.QdrantClient(":memory:")
    url = os.environ.get("SMOLVEC_TEST_QDRANT_URL")
    if not url:
        pytest.skip("set SMOLVEC_TEST_QDRANT_URL to test against a Qdrant server")
    return qdrant_client.QdrantClient(url=url)


@pytest.mark.filterwarnings("ignore:Local mode performs exact")
@pytest.mark.parametrize("named", ["", "dense"])
@pytest.mark.parametrize(("dims", "precision", "oversample"), SETTINGS[1:])
def test_qdrant_config_applies(qdrant, named, dims, precision, oversample):
    cfg = qdrant_config(
        _row(dims, precision, oversample),
        Target("cosine", FULL, True, "qdrant", "docs", vector_name=named),
    )
    cfg = json.loads(json.dumps(cfg))  # what the user gets is JSON
    assert cfg["rebuild_required"] == (dims < FULL or precision == "float16")
    points = _apply_qdrant(qdrant, cfg, named)
    assert len(points) == 10
    assert points[0].id == 0


def test_qdrant_search_params():
    cfg = qdrant_config(_row(FULL, "int8", 4), Target("cosine", FULL, True, "qdrant", "docs"))
    assert cfg["update_collection"] == {
        "quantization_config": {"scalar": {"type": "int8", "always_ram": True}}
    }
    assert cfg["search_params"] == {"quantization": {"rescore": True, "oversampling": 4.0}}


def test_qdrant_original_needs_nothing():
    cfg = qdrant_config(_row(FULL, "float32"), Target("cosine", FULL, True, "qdrant", "docs"))
    assert cfg["update_collection"] is None and cfg["create_collection"] is None


# --- pgvector ----------------------------------------------------------------------------

DSN = os.environ.get("SMOLVEC_TEST_PG_DSN")


@pytest.fixture
def pg():
    psycopg = pytest.importorskip("psycopg")
    if not DSN:
        pytest.skip("set SMOLVEC_TEST_PG_DSN to run pgvector tests")
    # client-side binding, like psql: the generated SQL has its own $1 (PREPARE), and
    # EXECUTE takes no server-side parameters
    with psycopg.connect(DSN, autocommit=True, cursor_factory=psycopg.ClientCursor) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        (version,) = conn.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()
        if tuple(int(p) for p in version.split(".")[:2]) < (0, 7):
            pytest.skip(f"pgvector {version} < 0.7 (no halfvec / bit); CI runs this")
        yield conn


@pytest.mark.parametrize("metric", ["cosine", "dot", "l2", "l1"])
@pytest.mark.parametrize(("dims", "precision", "oversample"), SETTINGS[1:])
def test_pgvector_sql_runs(pg, metric, dims, precision, oversample):
    table = f"t_{uuid.uuid4().hex[:10]}"
    pg.execute(f"CREATE TABLE {table} (id int PRIMARY KEY, embedding vector({FULL}))")
    try:
        x = _data()
        with pg.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {table} VALUES (%s, %s::vector)",
                [(i, str(v.tolist())) for i, v in enumerate(x)],
            )
        sql = pgvector_sql(
            _row(dims, precision, oversample), Target(metric, FULL, True, "pgvector", table)
        )
        pg.execute(sql)
        rows = pg.execute("EXECUTE smolvec_search(%s::vector)", (str(x[0].tolist()),)).fetchall()
        assert len(rows) == 10
        if metric != "dot" or precision != "binary":
            assert rows[0][0] == 0
    finally:
        pg.execute("DEALLOCATE ALL")
        pg.execute(f"DROP TABLE {table}")


def test_pgvector_int8_falls_back_to_halfvec_and_says_so():
    sql = pgvector_sql(_row(FULL, "int8", 4), Target("cosine", FULL, True, "pgvector", "docs"))
    assert "no int8" in sql and "halfvec" in sql


def test_pgvector_sql_quotes_identifiers():
    sql = pgvector_sql(
        _row(16, "binary", 4),
        Target("cosine", FULL, True, "pgvector", "public.docs", vector_field="emb"),
    )
    assert '"public"."docs"' in sql and '"emb"' in sql


# --- Pinecone and files ------------------------------------------------------------------


def test_pinecone_note_dims_only():
    note = pinecone_note(
        _row(16, "float32", tolerant=0.96), Target("cosine", FULL, True, "pinecone")
    )
    assert "new index" in note and "dimension = 16" in note and "96.0%" in note


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("qdrant", {"compression_config.faiss.py", "compression_config.qdrant.json"}),
        ("pgvector", {"compression_config.faiss.py", "compression_config.pgvector.sql"}),
        ("chroma", {"compression_config.faiss.py"}),
        ("pinecone", {"compression_config.pinecone.md"}),
    ],
)
def test_write_configs_per_source(tmp_path, source, expected):
    paths = write_configs(tmp_path, _row(16, "int8", 2), Target("cosine", FULL, True, source))
    assert {p.name for p in paths} == expected
    assert all("never changes your database" in p.read_text(encoding="utf-8") for p in paths)
