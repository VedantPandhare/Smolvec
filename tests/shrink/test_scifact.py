"""Phase 3 acceptance on real embeddings (SciFact). Needs `scripts/scifact.py` run first;
skipped otherwise (CI does not download models)."""

import json
from pathlib import Path

import numpy as np
import pytest

from smolvec.engine.neighbours import exact_search
from smolvec.sampling import keep_mask, pick_queries
from smolvec.shrink.grid import Cell, default_grid
from smolvec.shrink.overlap import _pair_scores, overlap_strict, overlap_tolerant
from smolvec.shrink.quantize import encode_binary
from smolvec.shrink.run import ShrinkOptions, measure

ROOT = Path(".smolvec") / "datasets" / "scifact"
MODELS = ["bge-small", "nomic"]
K = 10


def _load(model):
    path = ROOT / model / "corpus.npy"
    if not path.exists():
        pytest.skip(f"run scripts/scifact.py first ({path} missing)")
    info = json.loads((ROOT / model / "info.json").read_text(encoding="utf-8"))
    return np.load(path), info["corpus_ids"]


def _by_cell(results):
    return {(r.cell.precision, r.cell.dims, r.oversample): r for r in results}


@pytest.mark.parametrize("model", MODELS)
def test_overlap_matches_faiss_on_scifact(model):
    faiss = pytest.importorskip("faiss")
    corpus, ids = _load(model)
    d = corpus.shape[1]
    rows = pick_queries(ids, 1000)
    queries = corpus[rows]
    exact = exact_search(corpus, queries, K, "cosine", query_rows=rows)
    cells = [Cell(d, p) for p in ("float16", "int8", "binary")]
    ours = _by_cell(
        measure(
            corpus,
            queries,
            "cosine",
            cells,
            ShrinkOptions(),
            renorm=True,
            query_rows=rows,
            exact=exact,
        )
    )
    n_exact = np.isfinite(exact.scores).sum(axis=1)

    def theirs(index, codes=None, k_factor=1):
        if k_factor > 1:
            index = faiss.IndexRefineFlat(index, faiss.swig_ptr(corpus))
            index.k_factor = k_factor
        _, idx = index.search(queries if codes is None else codes, K + 1)
        idx = np.stack([r[r != own][:K] for r, own in zip(idx, rows, strict=True)])
        s = overlap_strict(idx, exact.indices)
        t = overlap_tolerant(
            _pair_scores(queries, corpus[idx], "cosine"), exact.scores[:, K - 1], 1e-3, n_exact
        )
        return s[0] / s[1], t[0] / t[1]

    ip = faiss.METRIC_INNER_PRODUCT
    fp16 = faiss.IndexScalarQuantizer(d, faiss.ScalarQuantizer.QT_fp16, ip)
    fp16.train(corpus)
    fp16.add(corpus)
    r = ours[("float16", d, 1)]
    assert (r.strict, r.tolerant) == pytest.approx(theirs(fp16), abs=0.005)
    for o in (1, 4):
        sq8 = faiss.IndexScalarQuantizer(d, faiss.ScalarQuantizer.QT_8bit, ip)
        sq8.train(corpus)
        sq8.add(corpus)
        r = ours[("int8", d, o)]
        assert (r.strict, r.tolerant) == pytest.approx(theirs(sq8, k_factor=o), abs=0.005)
    binary = faiss.IndexBinaryFlat(d)
    binary.add(encode_binary(corpus))
    r = ours[("binary", d, 1)]
    assert r.tolerant == pytest.approx(theirs(binary, encode_binary(queries))[1], abs=0.02)


@pytest.mark.parametrize("model", MODELS)
def test_within_mode_error_is_within_margin(model):
    """Averaged over 5 seeds, |full-mode - within-sample overlap| <= 0.04 per cell.

    Within mode is not one-sided: oversampled settings look better, dimension cuts worse
    (owner decision 2026-12-07; smolvec adds a 0.04 margin to the target in within mode)."""
    corpus, ids = _load(model)
    cells = default_grid(corpus.shape[1])
    opts = ShrinkOptions()
    full, within = [], []
    for seed in range(5):
        rows = pick_queries(ids, 1000, salt=f"query{seed}:")
        full.append(
            _by_cell(
                measure(corpus, corpus[rows], "cosine", cells, opts, renorm=True, query_rows=rows)
            )
        )
        keep = np.flatnonzero(keep_mask(ids, 0.2, salt=f"chunk{seed}:"))
        sub, sub_ids = corpus[keep], [ids[i] for i in keep]
        srows = pick_queries(sub_ids, 1000, salt=f"query{seed}:")
        within.append(
            _by_cell(measure(sub, sub[srows], "cosine", cells, opts, renorm=True, query_rows=srows))
        )
    for key in full[0]:
        f = np.mean([r[key].tolerant for r in full])
        w = np.mean([r[key].tolerant for r in within])
        assert abs(f - w) <= ShrinkOptions().within_margin, (key, f, w)
