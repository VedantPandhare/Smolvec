import tracemalloc

import numpy as np
import pytest

from smolvec.engine.neighbours import METRICS, exact_search
from tests.fixtures.brute import scores as brute_scores


def _brute(corpus, queries, k, metric, exclude=None, valid=None):
    with np.errstate(all="ignore"):
        if metric == "l1":
            s = -np.abs(queries[:, None, :] - corpus[None, :, :]).sum(-1)
        else:
            s = brute_scores(corpus, queries, metric)
    s = np.where(np.isfinite(s), s, -np.inf)
    if valid is not None:
        s[:, ~valid] = -np.inf
    if exclude is not None:
        s[np.arange(len(s)), exclude] = -np.inf
    return s


def _assert_matches(ns, s, k):
    """Same top-k as brute force, allowing swaps only between float near-ties."""
    for i in range(len(s)):
        want = np.argsort(-s[i], kind="stable")[:k]
        got = ns.indices[i]
        if set(got) != set(want):
            kth = s[i, want[-1]]
            diff = set(got) ^ set(want)
            assert all(abs(s[i, j] - kth) < 1e-4 * max(1, abs(kth)) for j in diff), i
        assert np.all(np.diff(ns.scores[i]) <= 1e-6)


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("max_block_mb", [1, 256])
def test_matches_brute_force(metric, max_block_mb):
    rng = np.random.default_rng(0)
    corpus = rng.standard_normal((3000, 24)).astype(np.float32)
    corpus *= rng.lognormal(0, 0.3, (3000, 1)).astype(np.float32)
    queries = rng.standard_normal((300, 24)).astype(np.float32)
    ns = exact_search(corpus, queries, 10, metric, max_block_mb=max_block_mb)
    _assert_matches(ns, _brute(corpus, queries, 10, metric), 10)


@pytest.mark.parametrize("metric", METRICS)
def test_self_exclusion_and_invalid_rows(metric):
    rng = np.random.default_rng(1)
    corpus = rng.standard_normal((500, 8)).astype(np.float32)
    corpus[3] = np.nan
    corpus[4, 0] = np.inf
    corpus[5] = 0.0
    valid = np.ones(500, bool)
    valid[[3, 4, 5, 6]] = False
    rows = np.arange(100, 150)
    ns = exact_search(corpus, corpus[rows], 5, metric, query_rows=rows, valid=valid, max_block_mb=1)
    assert not np.isin(ns.indices, [3, 4, 5, 6]).any()
    assert not (ns.indices == rows[:, None]).any()
    _assert_matches(ns, _brute(corpus, corpus[rows], 5, metric, exclude=rows, valid=valid), 5)


def test_nan_rows_never_returned_even_without_valid_mask():
    corpus = np.eye(4, dtype=np.float32)
    corpus[1] = np.nan
    ns = exact_search(corpus, corpus[[0]], 4, "dot")
    assert 1 not in ns.indices[0][ns.indices[0] >= 0]
    assert ns.indices[0, -1] == -1  # only 3 usable rows


def test_k_larger_than_corpus_pads():
    corpus = np.eye(3, dtype=np.float32)
    ns = exact_search(corpus, corpus, 5, "cosine")
    assert ns.indices.shape == (3, 5)
    assert (ns.indices[:, 3:] == -1).all()
    assert np.isneginf(ns.scores[:, 3:]).all()


def test_empty_inputs():
    ns = exact_search(np.zeros((0, 4), np.float32), np.ones((2, 4), np.float32), 3, "dot")
    assert (ns.indices == -1).all()
    ns = exact_search(np.ones((5, 4), np.float32), np.zeros((0, 4), np.float32), 3, "dot")
    assert ns.indices.shape == (0, 3)


def test_works_on_memmap(tmp_path):
    rng = np.random.default_rng(2)
    corpus = rng.standard_normal((2000, 16)).astype(np.float32)
    np.save(tmp_path / "v.npy", corpus)
    mm = np.load(tmp_path / "v.npy", mmap_mode="r")
    ns = exact_search(mm, corpus[:50], 10, "l2", max_block_mb=1)
    _assert_matches(ns, _brute(corpus, corpus[:50], 10, "l2"), 10)


def test_peak_memory_stays_under_budget():
    rng = np.random.default_rng(3)
    corpus = rng.standard_normal((60_000, 64)).astype(np.float32)
    queries = rng.standard_normal((2000, 64)).astype(np.float32)
    tracemalloc.start()
    exact_search(corpus, queries, 10, "cosine", max_block_mb=16)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    block = 16 * 2**20
    # score block + one corpus block copy + small per-query state
    assert peak < 2 * block, peak / 2**20


def test_unknown_metric():
    with pytest.raises(ValueError):
        exact_search(np.ones((2, 2)), np.ones((1, 2)), 1, "hamming")
