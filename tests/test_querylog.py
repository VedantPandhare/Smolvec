import json

import numpy as np
import pytest

from smolvec.errors import ConfigError
from smolvec.querylog import hit_counts, log_vectors, read_query_log
from tests.fixtures.stub_models import StubEmbedder, StubWriter
from tests.fixtures.synthetic import make_index


def _write(tmp_path, rows):
    p = tmp_path / "log.jsonl"
    p.write_text(
        "\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    return p


@pytest.mark.parametrize(
    ("row", "msg"),
    [
        ("{not json", "not valid JSON"),
        ("[1, 2]", "JSON object"),
        ({"query": 5}, "'query' must be a string"),
        ({"vector": [1.0, 2.0]}, "list of 4 numbers"),
        ({"vector": [1, 2, "x", 4]}, "non-numeric"),
        ({"retrieved_ids": "c1"}, "list of strings"),
        ({}, "needs 'query'"),
    ],
)
def test_validation_errors_name_the_line(tmp_path, row, msg):
    p = _write(tmp_path, [{"query": "fine"}, row])
    with pytest.raises(ConfigError, match=msg) as e:
        read_query_log(p, 4)
    assert ":2:" in str(e.value)


def test_empty_and_missing(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        read_query_log(tmp_path / "nope.jsonl", 4)
    with pytest.raises(ConfigError, match="empty"):
        read_query_log(_write(tmp_path, [""]), 4)


def test_vectors_text_and_hits(tmp_path):
    index = make_index(n=300, plant=False)
    d = index.vectors.shape[1]
    qtext = StubWriter().write(index.texts[:3])
    rows = [
        {"query": qtext[0]},  # embedded
        {"query": "x", "vector": index.questions[1].tolist()},  # given vector
        {"query": qtext[2], "retrieved_ids": [index.ids[5], index.ids[6], "gone"]},
    ]
    log = read_query_log(_write(tmp_path, rows), d)
    assert len(log) == 3
    qv = log_vectors(log, d, StubEmbedder(index))
    assert np.allclose(qv[0], index.questions[0]) and np.allclose(qv[1], index.questions[1])
    valid = np.ones(len(index.ids), bool)
    hits = hit_counts(log, index.ids, index.vectors, valid, "cosine", qv, k=10)
    assert hits[0] >= 1 and hits[1] >= 1  # own chunks found by their questions
    assert hits[5] >= 1 and hits[6] >= 1
    assert hits.sum() == 10 + 10 + 2
    assert any("not in this snapshot" in n for n in log.notes)


def test_no_embedder_leaves_text_queries_out(tmp_path):
    log = read_query_log(_write(tmp_path, [{"query": "hello"}]), 4)
    qv = log_vectors(log, 4, None)
    assert np.isnan(qv).all() and "left out" in log.notes[0]
