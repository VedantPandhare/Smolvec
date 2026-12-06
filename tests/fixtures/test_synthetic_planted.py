import numpy as np
import pytest

from tests.fixtures.brute import scores, top_k
from tests.fixtures.synthetic import METRICS, make_index


def _healthy(index):
    """Row indices of the corpus without broken vectors (NaN/Inf/zero/outliers)."""
    broken = set(index.planted.broken)
    return np.array([i for i, cid in enumerate(index.ids) if cid not in broken])


@pytest.fixture(scope="module", params=METRICS)
def index(request):
    return make_index(seed=0, metric=request.param)


def test_counts():
    p = make_index().planted
    assert len(p.duplicate_groups) == 10
    assert all(len(g) in (2, 3) for g in p.duplicate_groups)
    assert len(p.hubs) == 5
    assert len(p.unreachable) == 10
    assert len(p.crowded_out) == 5
    assert all(len(c) == 12 for c in p.crowded_out.values())
    assert (len(p.nan_vectors), len(p.inf_vectors), len(p.zero_vectors)) == (2, 2, 2)
    assert len(p.norm_outliers) == 3
    assert len(p.mixed_model) == 100


def test_planted_roles_do_not_overlap():
    p = make_index().planted
    roles = [p.hubs, p.unreachable, p.mixed_model, p.broken, list(p.crowded_out)]
    roles += list(p.crowded_out.values())
    roles += p.duplicate_groups
    flat = [cid for role in roles for cid in role]
    assert len(flat) == len(set(flat))


def test_duplicate_groups_are_near_identical_with_equal_text(index):
    for group in index.planted.duplicate_groups:
        rows = index.rows(group)
        sims = scores(index.vectors[rows], index.vectors[rows], "cosine")
        assert sims.min() >= 0.98
        assert len({index.texts[r] for r in rows}) == 1


def test_broken_vectors(index):
    p = index.planted
    assert all(np.isnan(index.vectors[r]).all() for r in index.rows(p.nan_vectors))
    assert all(np.isinf(index.vectors[r]).any() for r in index.rows(p.inf_vectors))
    assert all(not np.isnan(index.vectors[r]).any() for r in index.rows(p.inf_vectors))
    assert all(np.linalg.norm(index.vectors[r]) == 0 for r in index.rows(p.zero_vectors))
    healthy_norms = np.linalg.norm(index.vectors[_healthy(index)], axis=1)
    for r in index.rows(p.norm_outliers):
        assert np.linalg.norm(index.vectors[r]) > 10 * np.median(healthy_norms)


def test_only_broken_rows_are_non_finite_or_zero(index):
    broken_rows = set(index.rows(index.planted.nan_vectors + index.planted.inf_vectors))
    broken_rows |= set(index.rows(index.planted.zero_vectors))
    for r in range(len(index.ids)):
        ok = np.isfinite(index.vectors[r]).all() and np.linalg.norm(index.vectors[r]) > 0
        assert ok != (r in broken_rows)


def test_hubs_are_in_most_top10_lists(index):
    keep = _healthy(index)
    corpus = index.vectors[keep]
    pos = {index.ids[row]: p for p, row in enumerate(keep)}
    special = index.planted.special_chunk_ids
    queries = np.array([p for p, row in enumerate(keep) if index.ids[row] not in special][:300])
    top = top_k(corpus, corpus[queries], 10, index.metric, exclude=queries)
    for hub in index.planted.hubs:
        assert np.mean((top == pos[hub]).any(axis=1)) >= 0.8


def test_unreachable_chunks_are_not_in_their_own_top50(index):
    keep = _healthy(index)
    pos = {index.ids[row]: p for p, row in enumerate(keep)}
    q = index.questions[index.rows(index.planted.unreachable)]
    top = top_k(index.vectors[keep], q, 50, index.metric)
    for i, cid in enumerate(index.planted.unreachable):
        assert pos[cid] not in top[i]


def test_crowded_out_targets_rank_between_11_and_50(index):
    keep = _healthy(index)
    pos = {index.ids[row]: p for p, row in enumerate(keep)}
    for target, crowders in index.planted.crowded_out.items():
        q = index.questions[index.rows([target])]
        top = top_k(index.vectors[keep], q, 50, index.metric)[0]
        assert pos[target] in top
        assert pos[target] not in top[:10]
        assert set(top[:10]) <= {pos[c] for c in crowders}


def test_normal_chunks_are_found_by_their_own_question(index):
    keep = _healthy(index)
    special = index.planted.special_chunk_ids
    normal = [p for p, row in enumerate(keep) if index.ids[row] not in special][:300]
    q = index.questions[keep[normal]]
    top = top_k(index.vectors[keep], q, 10, index.metric)
    assert np.mean([p in top[i] for i, p in enumerate(normal)]) >= 0.99


def test_mixed_model_block_is_separate_space(index):
    b_rows = index.rows(index.planted.mixed_model)
    special = index.planted.special_chunk_ids
    a_rows = np.array([i for i, cid in enumerate(index.ids) if cid not in special][:300])
    cross = scores(index.vectors[b_rows], index.vectors[a_rows], "cosine")
    within = scores(index.vectors[b_rows], index.vectors[b_rows], "cosine")
    np.fill_diagonal(within, np.nan)
    assert abs(cross.mean()) < 0.05
    assert np.nanmean(within) > 0.2
