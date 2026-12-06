import numpy as np
import pytest

from smolvec.sampling import CHUNK_SALT, QUERY_SALT, keep_mask, pick_queries

IDS = [f"chunk-{i}" for i in range(20_000)]


def test_keep_mask_is_deterministic_and_close_to_p():
    a = keep_mask(IDS, 0.1)
    assert np.array_equal(a, keep_mask(IDS, 0.1))
    assert 0.09 < a.mean() < 0.11


def test_keep_mask_full_keeps_everything():
    assert keep_mask(IDS, 1.0).all()


@pytest.mark.parametrize("p", [0.0, -0.1, 1.5])
def test_keep_mask_rejects_bad_fraction(p):
    with pytest.raises(ValueError):
        keep_mask(IDS, p)


def test_decision_depends_only_on_the_id():
    # A chunk's decision must not change when other chunks are added or reordered.
    small = IDS[:1000]
    shuffled = list(reversed(IDS))
    kept_small = {i for i, k in zip(small, keep_mask(small, 0.2), strict=True) if k}
    kept_all = {i for i, k in zip(shuffled, keep_mask(shuffled, 0.2), strict=True) if k}
    assert kept_small == kept_all & set(small)


def test_salts_give_independent_samples():
    a = keep_mask(IDS, 0.1, CHUNK_SALT)
    b = keep_mask(IDS, 0.1, QUERY_SALT)
    assert 0.005 < (a & b).mean() < 0.02  # ~ 0.1 * 0.1


def test_pick_queries_exact_count_and_stable():
    idx = pick_queries(IDS, 500)
    assert len(idx) == len(set(idx)) == 500
    assert np.array_equal(idx, pick_queries(IDS, 500))
    assert len(pick_queries(IDS[:10], 500)) == 10
    assert len(pick_queries(IDS, 0)) == 0
