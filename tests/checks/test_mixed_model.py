import numpy as np
import pytest

from smolvec.checks.mixed_model import check_mixed_model
from tests.fixtures.synthetic import METRICS, make_index


def _valid(index):
    return np.isfinite(index.vectors).all(1) & (np.linalg.norm(index.vectors, axis=1) > 0)


@pytest.mark.parametrize("metric", METRICS)
def test_planted_mixed_block_is_found(metric):
    index = make_index(metric=metric)
    result = check_mixed_model(index.ids, index.vectors, _valid(index))
    found = [f for f in result.findings if f.kind == "possible_second_model"]
    assert len(found) == 1
    got, want = set(found[0].chunk_ids), set(index.planted.mixed_model)
    assert len(got & want) >= 0.95 * len(want)
    assert len(got - want) <= 0.05 * len(want)
    assert found[0].confidence == "medium"


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("seed", range(3))
def test_clean_index_is_not_flagged(metric, seed):
    index = make_index(seed=seed, metric=metric, plant=False)
    result = check_mixed_model(index.ids, index.vectors, _valid(index))
    assert result.findings == []
    assert result.summary["possible_mixed_model"] is False


def test_model_metadata_field_is_reported():
    index = make_index(n=200, dim=64, n_topics=10, plant=False)
    meta = [{"model": "bge-small" if i % 10 else "e5-base"} for i in range(200)]
    result = check_mixed_model(index.ids, index.vectors, _valid(index), meta)
    f = next(f for f in result.findings if f.kind == "model_field_differs")
    assert f.evidence["counts"] == {"e5-base": 20, "bge-small": 180}
    assert len(f.chunk_ids) == 20 and f.confidence == "high"
