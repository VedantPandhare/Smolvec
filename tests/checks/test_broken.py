import numpy as np
import pytest

from smolvec.checks.broken import check_broken
from tests.fixtures.synthetic import METRICS, make_index


def _found(result, kind):
    return {cid for f in result.findings if f.kind == kind for cid in f.chunk_ids}


@pytest.mark.parametrize("metric", METRICS)
def test_finds_exactly_the_planted_broken_vectors(metric):
    index = make_index(metric=metric)
    result, health = check_broken(index.vectors, index.ids)
    p = index.planted
    assert _found(result, "nan") == set(p.nan_vectors)
    assert _found(result, "inf") == set(p.inf_vectors)
    assert _found(result, "zero") == set(p.zero_vectors)
    assert _found(result, "norm_outlier") == set(p.norm_outliers)
    bad = set(p.nan_vectors + p.inf_vectors + p.zero_vectors)
    assert {index.ids[i] for i in np.flatnonzero(~health.valid)} == bad
    assert all(f.confidence == "high" and f.fix for f in result.findings)


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("seed", range(3))
def test_clean_index_has_no_findings(metric, seed):
    index = make_index(seed=seed, metric=metric, plant=False)
    result, health = check_broken(index.vectors, index.ids)
    assert result.findings == []
    assert health.valid.all()
    assert result.summary["unit_length"] == (metric == "cosine")


def test_near_zero_vector_is_zero():
    v = np.ones((50, 4), np.float32)
    v[7] = 1e-9
    result, health = check_broken(v, [str(i) for i in range(50)])
    assert _found(result, "zero") == {"7"}
    assert not health.valid[7]
