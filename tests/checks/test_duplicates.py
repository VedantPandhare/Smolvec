import numpy as np
import pytest

from smolvec.checks.duplicates import check_duplicates
from smolvec.engine.lsh import near_duplicate_pairs
from smolvec.engine.neighbours import exact_search
from tests.fixtures.synthetic import METRICS, make_index


def _valid(index):
    v = np.isfinite(index.vectors).all(1) & (np.linalg.norm(index.vectors, axis=1) > 0)
    return v


def _run(index, rows=None, full=False):
    valid = _valid(index)
    rows = np.flatnonzero(valid) if rows is None else rows
    ns = exact_search(
        index.vectors, index.vectors[rows], 10, "cosine", query_rows=rows, valid=valid
    )
    pairs = near_duplicate_pairs(index.vectors, valid, 0.98) if full else None
    return check_duplicates(
        index.ids, ns, int(valid.sum()), 0.98, texts=index.texts, full_pairs=pairs
    )


def _groups(result, kind="near_duplicate_group"):
    return sorted(sorted(f.chunk_ids) for f in result.findings if f.kind == kind)


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("full", [False, True])
def test_finds_every_planted_group_and_nothing_else(metric, full):
    index = make_index(metric=metric)
    result = _run(index, full=full)
    assert _groups(result) == sorted(sorted(g) for g in index.planted.duplicate_groups)
    assert _groups(result, "exact_text_duplicate") == _groups(result)
    f = result.findings[0]
    assert f.evidence["keeper"] == f.chunk_ids[0] and "delete" in f.fix


@pytest.mark.parametrize("full", [False, True])
def test_clean_index_has_no_duplicates(full):
    result = _run(make_index(plant=False), full=full)
    assert result.findings == []
    assert result.summary["duplicate_rate"] == 0.0


def test_rate_from_sampled_queries_has_ci_covering_truth():
    index = make_index(seed=5)
    valid = _valid(index)
    truth = sum(len(g) for g in index.planted.duplicate_groups) / valid.sum()
    rows = np.flatnonzero(valid)[::2]  # half the chunks as queries
    result = _run(index, rows=rows)
    lo, hi = result.summary["ci95"]
    assert lo <= truth <= hi
    assert result.summary["mode"] == "sampled"


def test_lsh_finds_large_identical_bucket():
    rng = np.random.default_rng(0)
    base = rng.standard_normal((500, 32)).astype(np.float32)
    base[100:130] = base[100]  # 30 identical vectors: one big bucket in every band
    pairs = near_duplicate_pairs(base, np.ones(500, bool), 0.98)
    rows = set(pairs.ravel().tolist())
    assert rows == set(range(100, 130))


def test_lsh_recall_at_threshold():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((400, 64)).astype(np.float32)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    noise = rng.standard_normal((400, 64)).astype(np.float32)
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    b = a + 0.17 * noise  # cosine ~0.985
    corpus = np.concatenate([a, b])
    pairs = near_duplicate_pairs(corpus, np.ones(800, bool), 0.98)
    found = {(int(i), int(j)) for i, j in pairs}
    truth = {
        (i, i + 400) for i in range(400) if float(a[i] @ (b[i] / np.linalg.norm(b[i]))) >= 0.98
    }
    assert len(truth & found) >= 0.95 * len(truth)
