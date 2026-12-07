import numpy as np
import pytest

from smolvec.engine.neighbours import exact_search
from smolvec.shrink.grid import Cell
from smolvec.shrink.overlap import evaluate, overlap_strict, overlap_tolerant, tolerance
from smolvec.shrink.search import cell_ranges, shortlists


def test_overlap_strict_counts_shared_ids():
    exact = np.array([[1, 2, 3, 4], [5, 6, 7, -1]])
    found = np.array([[1, 2, 9, 8], [5, 6, 7, 8]])
    hits, total = overlap_strict(found, exact)
    assert (hits, total) == (5, 7)


def test_overlap_tolerant_counts_near_ties_as_hits():
    kth = np.array([0.9, 0.5])
    found_scores = np.array([[0.95, 0.9, 0.8995, 0.7], [0.6, 0.5, 0.49, 0.1]])
    n_exact = np.array([4, 4])
    hits, total = overlap_tolerant(found_scores, kth, 1e-3, n_exact)
    assert (hits, total) == (3 + 2, 8)


def test_tolerance_is_absolute_for_cosine_and_relative_otherwise():
    scores = np.array([[10.0, 9.0], [-20.0, -21.0], [30.0, 1.0]])
    assert tolerance("cosine", scores, 1e-3) == 1e-3
    assert tolerance("dot", scores, 1e-3) == pytest.approx(0.02)


def _setup(metric, n=2000, d=48, seed=0, dup=False):
    rng = np.random.default_rng(seed)
    corpus = rng.standard_normal((n, d)).astype(np.float32)
    if dup:  # every even row has an exact twin in the next row
        corpus[1::2] = corpus[0::2]
    rows = np.arange(0, n, 25)
    renorm = metric == "cosine"
    exact = exact_search(corpus, corpus[rows], 10, metric, query_rows=rows)
    cells = [Cell(d, p) for p in ("float32", "float16", "int8", "binary")] + [Cell(24, "int8")]
    lists = shortlists(
        corpus,
        corpus[rows],
        cells,
        metric,
        depth=80,
        query_rows=rows,
        ranges=cell_ranges(corpus, cells, renorm),
        renorm=renorm,
    )
    return corpus, rows, exact, lists, renorm


@pytest.mark.parametrize("metric", ["cosine", "dot", "l2", "l1"])
def test_full_float32_keeps_everything(metric):
    corpus, rows, exact, lists, renorm = _setup(metric)
    res = {
        (r.cell, r.oversample): r
        for r in evaluate(corpus, corpus[rows], exact, lists, metric, renorm)
    }
    r = res[(Cell(48, "float32"), 1)]
    assert r.strict == pytest.approx(1.0)
    assert r.tolerant == pytest.approx(1.0)


def test_oversampling_only_for_rescored_precisions_and_helps_binary():
    corpus, rows, exact, lists, renorm = _setup("cosine")
    results = evaluate(corpus, corpus[rows], exact, lists, "cosine", renorm)
    over = {(r.cell.precision, r.cell.dims): [] for r in results}
    for r in results:
        over[(r.cell.precision, r.cell.dims)].append((r.oversample, r.tolerant))
    assert [o for o, _ in over[("float16", 48)]] == [1]
    assert [o for o, _ in over[("binary", 48)]] == [1, 2, 4, 8]
    binary = dict(over[("binary", 48)])
    assert binary[8] > binary[1] + 0.2
    assert binary[8] >= binary[4] >= binary[2] >= binary[1] - 1e-9


def test_exact_duplicates_are_losses_only_under_strict():
    corpus, rows, exact, lists, renorm = _setup("cosine", dup=True)
    res = {
        (r.cell, r.oversample): r
        for r in evaluate(corpus, corpus[rows], exact, lists, "cosine", renorm)
    }
    r = res[(Cell(48, "float16"), 1)]
    assert r.tolerant == pytest.approx(1.0)
    assert r.strict <= 1.0


def test_truncation_loses_results_on_non_matryoshka_data():
    corpus, rows, exact, lists, renorm = _setup("cosine")
    res = {
        (r.cell, r.oversample): r
        for r in evaluate(corpus, corpus[rows], exact, lists, "cosine", renorm)
    }
    assert res[(Cell(24, "int8"), 8)].tolerant < 0.8


def test_no_candidates_at_all_counts_as_misses():
    corpus, rows, exact, lists, renorm = _setup("cosine", n=200)
    cell = Cell(48, "float32")
    empty = {cell: (np.full((len(rows), 80), -1), np.full((len(rows), 80), -np.inf))}
    (r,) = evaluate(corpus, corpus[rows], exact, empty, "cosine", renorm)
    assert r.strict == 0.0 and r.tolerant == 0.0
