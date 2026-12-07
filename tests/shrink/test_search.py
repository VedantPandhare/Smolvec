import numpy as np
import pytest
from scipy.spatial.distance import cdist

from smolvec.shrink.grid import Cell
from smolvec.shrink.quantize import decode, truncate
from smolvec.shrink.search import cell_ranges, shortlists

METRICS = ["cosine", "dot", "l2", "l1"]
CELLS = [Cell(d, p) for d in (32, 16) for p in ("float32", "float16", "int8", "binary")]


def _corpus(n=1500, d=32, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d)).astype(np.float32)


def _brute(corpus, queries, cell, metric, renorm, ranges, depth, rows):
    c = decode(truncate(corpus, cell.dims, renorm), cell.precision, ranges.get(cell.dims))
    q = truncate(queries, cell.dims, renorm)
    if cell.precision == "binary":
        s = decode(q, "binary") @ c.T
    elif metric in ("cosine", "dot"):
        s = q @ c.T
    elif metric == "l2":
        s = -cdist(q, c, "sqeuclidean")
    else:
        s = -cdist(q, c, "cityblock")
    s[np.arange(len(q)), rows] = -np.inf
    order = np.argsort(-s, axis=1, kind="stable")[:, :depth]
    return order, np.take_along_axis(s, order, axis=1)


@pytest.mark.parametrize("metric", METRICS)
def test_shortlists_match_brute_force_for_every_cell(metric):
    corpus = _corpus()
    rows = np.arange(0, 1500, 30)
    renorm = metric == "cosine"
    ranges = cell_ranges(corpus, CELLS, renorm)
    got = shortlists(
        corpus,
        corpus[rows],
        CELLS,
        metric,
        depth=20,
        query_rows=rows,
        ranges=ranges,
        renorm=renorm,
        max_block_mb=1,
    )
    for cell in CELLS:
        idx, sc = _brute(corpus, corpus[rows], cell, metric, renorm, ranges, 20, rows)
        g_idx, g_sc = got[cell]
        assert np.allclose(g_sc, sc, rtol=1e-4, atol=1e-3), cell
        if cell.precision != "binary":  # binary scores tie; only the scores must agree
            assert (g_idx == idx).mean() > 0.99, cell


def test_unusable_rows_never_appear():
    corpus = _corpus()
    corpus[5] = np.nan
    valid = np.ones(len(corpus), bool)
    valid[7] = False
    rows = np.arange(0, 1500, 50)
    cells = [Cell(32, "int8"), Cell(16, "binary")]
    got = shortlists(
        corpus,
        corpus[rows],
        cells,
        "cosine",
        depth=50,
        query_rows=rows,
        valid=valid,
        ranges=cell_ranges(corpus, cells, True),
        renorm=True,
    )
    for cell in cells:
        idx = got[cell][0]
        assert not np.isin(idx, [5, 7]).any()
        assert not (idx == rows[:, None]).any()


def test_memory_budget_is_respected():
    import tracemalloc

    corpus = _corpus(8_000, 64)
    rows = np.arange(0, 8_000, 32)
    cells = [Cell(64, p) for p in ("float32", "int8", "binary")]
    ranges = cell_ranges(corpus, cells, True)
    tracemalloc.start()
    shortlists(
        corpus,
        corpus[rows],
        cells,
        "cosine",
        depth=80,
        query_rows=rows,
        ranges=ranges,
        renorm=True,
        max_block_mb=4,
    )
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 4 * 2**20 * 2.5
