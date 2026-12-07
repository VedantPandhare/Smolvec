"""Shrink's overlap numbers match FAISS's own float16 / int8 / binary indexes."""

import numpy as np
import pytest

from smolvec.engine.neighbours import exact_search
from smolvec.shrink.grid import Cell
from smolvec.shrink.overlap import _pair_scores, evaluate, overlap_strict, overlap_tolerant
from smolvec.shrink.quantize import encode_binary
from smolvec.shrink.search import cell_ranges, shortlists

faiss = pytest.importorskip("faiss")

N, D, K = 6000, 64, 10


def _corpus(seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((40, D))
    topics = rng.integers(0, 40, N)
    x = 0.8 * centers[topics] + rng.standard_normal((N, D))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def _drop_self(idx, rows):
    out = np.empty((len(rows), K), np.int64)
    for i, (r, own) in enumerate(zip(idx, rows, strict=True)):
        out[i] = r[r != own][:K]
    return out


def _faiss_overlap(index, corpus, queries, rows, exact, query_codes=None, k_factor=1):
    if k_factor > 1:
        index = faiss.IndexRefineFlat(index, faiss.swig_ptr(corpus))
        index.k_factor = k_factor
    _, idx = index.search(queries if query_codes is None else query_codes, K + 1)
    idx = _drop_self(idx, rows)
    full = _pair_scores(queries, corpus[idx], "cosine")
    n_exact = np.isfinite(exact.scores).sum(axis=1)
    kth = exact.scores[:, K - 1]
    s = overlap_strict(idx, exact.indices)
    t = overlap_tolerant(full, kth, 1e-3, n_exact)
    return s[0] / s[1], t[0] / t[1]


@pytest.fixture(scope="module")
def ours():
    corpus = _corpus()
    rows = np.arange(0, N, 12)
    queries = corpus[rows]
    exact = exact_search(corpus, queries, K, "cosine", query_rows=rows)
    cells = [Cell(D, p) for p in ("float16", "int8", "binary")]
    lists = shortlists(
        corpus,
        queries,
        cells,
        "cosine",
        depth=8 * K,
        query_rows=rows,
        ranges=cell_ranges(corpus, cells, True),
        renorm=True,
    )
    res = {
        (r.cell.precision, r.oversample): r
        for r in evaluate(corpus, queries, exact, lists, "cosine", True)
    }
    return corpus, rows, queries, exact, res


def _close(mine, theirs):
    assert mine.strict == pytest.approx(theirs[0], abs=0.005)
    assert mine.tolerant == pytest.approx(theirs[1], abs=0.005)


def test_float16_matches_faiss(ours):
    corpus, rows, queries, exact, res = ours
    index = faiss.IndexScalarQuantizer(D, faiss.ScalarQuantizer.QT_fp16, faiss.METRIC_INNER_PRODUCT)
    index.train(corpus)
    index.add(corpus)
    _close(res[("float16", 1)], _faiss_overlap(index, corpus, queries, rows, exact))


@pytest.mark.parametrize("oversample", [1, 4])
def test_int8_matches_faiss(ours, oversample):
    corpus, rows, queries, exact, res = ours
    index = faiss.IndexScalarQuantizer(D, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
    index.train(corpus)
    index.add(corpus)
    theirs = _faiss_overlap(index, corpus, queries, rows, exact, k_factor=oversample)
    _close(res[("int8", oversample)], theirs)


def test_binary_matches_faiss(ours):
    corpus, rows, queries, exact, res = ours
    index = faiss.IndexBinaryFlat(D)
    index.add(encode_binary(corpus))
    theirs = _faiss_overlap(index, corpus, queries, rows, exact, query_codes=encode_binary(queries))
    # Hamming distances tie often; FAISS and we may break ties differently.
    assert res[("binary", 1)].tolerant == pytest.approx(theirs[1], abs=0.02)
