import numpy as np
import pytest

from smolvec.checks.hubs import check_hubs, threshold_count
from smolvec.engine.neighbours import exact_search
from tests.fixtures.synthetic import METRICS, make_index


def _run(index):
    valid = np.isfinite(index.vectors).all(1) & (np.linalg.norm(index.vectors, axis=1) > 0)
    broken = set(index.planted.norm_outliers)
    valid &= np.array([cid not in broken for cid in index.ids])
    rows = np.flatnonzero(valid)
    ns = exact_search(
        index.vectors, index.vectors[rows], 10, index.metric, query_rows=rows, valid=valid
    )
    return check_hubs(index.ids, ns, index.vectors, valid, index.vectors[rows], texts=index.texts)


def _ids(result, kind):
    return {cid for f in result.findings if f.kind == kind for cid in f.chunk_ids}


@pytest.mark.parametrize("metric", METRICS)
def test_planted_hubs_are_found_as_bad_hubs(metric):
    index = make_index(metric=metric)
    result = _run(index)
    assert _ids(result, "bad_hub") == set(index.planted.hubs)
    f = next(f for f in result.findings if f.kind == "bad_hub")
    assert f.confidence == "high"
    assert "possible boilerplate text" in f.evidence["likely_causes"]
    assert "near the centre of the whole index" in f.evidence["likely_causes"]


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("seed", range(3))
def test_clean_index_has_at_most_1_percent_flagged(metric, seed):
    index = make_index(seed=seed, metric=metric, plant=False)
    result = _run(index)
    assert len(_ids(result, "bad_hub")) <= 0.01 * len(index.ids)
    assert len(result.findings) <= 0.01 * len(index.ids)


def test_popular_chunk_is_not_a_bad_hub():
    rng = np.random.default_rng(0)
    topics = rng.standard_normal((10, 32))
    corpus = np.concatenate([t + 0.6 * rng.standard_normal((200, 32)) for t in topics])
    corpus = np.concatenate([corpus, topics[:1] * 1.0]).astype(np.float32)  # centre of topic 0
    valid = np.ones(len(corpus), bool)
    rows = np.arange(len(corpus) - 1)
    ns = exact_search(corpus, corpus[rows], 10, "cosine", query_rows=rows, valid=valid)
    result = check_hubs([str(i) for i in range(len(corpus))], ns, corpus, valid, corpus[rows])
    assert "2000" in _ids(result, "popular_chunk")
    assert "2000" not in _ids(result, "bad_hub")


def test_threshold_uses_min_count_when_lambda_is_tiny():
    # 5,000 queries over 5M chunks: expected count 0.01, so min_count decides
    assert threshold_count(5000, 10, 5_000_000, 1e-4, 5, 10.0) == 5
    # dense case: 10x the average decides
    assert threshold_count(2000, 10, 2000, 1e-4, 5, 10.0) == 100
