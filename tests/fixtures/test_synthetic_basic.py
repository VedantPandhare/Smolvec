import numpy as np
import pytest

from tests.fixtures.brute import scores, top_k
from tests.fixtures.synthetic import METRICS, content_hash, make_index


def _same(a, b):
    assert a.ids == b.ids
    assert a.texts == b.texts
    assert a.sources == b.sources
    assert a.manifest == b.manifest
    assert a.planted == b.planted
    assert np.array_equal(a.vectors, b.vectors, equal_nan=True)
    assert np.array_equal(a.questions, b.questions)


@pytest.mark.parametrize("plant", [False, True])
def test_same_seed_gives_identical_index(plant):
    _same(make_index(seed=7, plant=plant), make_index(seed=7, plant=plant))


def test_different_seed_gives_different_vectors():
    a, b = make_index(seed=1, plant=False), make_index(seed=2, plant=False)
    assert not np.array_equal(a.vectors, b.vectors)


@pytest.mark.parametrize("metric", METRICS)
def test_shapes_dtypes_and_unique_ids(metric):
    index = make_index(n=200, dim=64, n_topics=10, metric=metric, plant=False)
    assert index.vectors.dtype == np.float32
    assert index.questions.dtype == np.float32
    assert index.vectors.shape == (200, 64)
    assert index.questions.shape == (200, 64)
    assert len(index.ids) == len(set(index.ids)) == 200
    assert len(index.texts) == len(index.sources) == 200
    assert index.metric == metric


def test_cosine_vectors_are_unit_length():
    index = make_index(n=200, dim=64, n_topics=10, plant=False)
    assert np.allclose(np.linalg.norm(index.vectors, axis=1), 1.0, atol=1e-5)


def test_dot_and_l2_vectors_are_not_all_unit_length():
    for metric in ("dot", "l2"):
        norms = np.linalg.norm(make_index(metric=metric, plant=False).vectors, axis=1)
        assert norms.std() > 0.005


def test_rejects_unknown_metric():
    with pytest.raises(ValueError, match="metric"):
        make_index(metric="hamming")


def test_rejects_too_small_dim():
    with pytest.raises(ValueError, match="dim"):
        make_index(dim=10, n_topics=20)


def test_clean_index_plants_nothing():
    planted = make_index(plant=False).planted
    assert planted.special_chunk_ids == set()
    assert planted.broken == []
    assert planted.stale_sources == planted.orphan_sources == planted.missing_sources == []


def test_clean_index_has_no_near_duplicates_and_all_finite():
    index = make_index(plant=False)
    assert np.isfinite(index.vectors).all()
    sims = scores(index.vectors, index.vectors, "cosine")
    np.fill_diagonal(sims, -1.0)
    assert sims.max() < 0.98


def test_clean_index_texts_are_unique():
    texts = make_index(plant=False).texts
    assert len(set(texts)) == len(texts)


def test_clean_manifest_matches_chunks():
    index = make_index(plant=False)
    by_source: dict[str, list[str]] = {}
    for _, text, source in sorted(zip(index.ids, index.texts, index.sources, strict=True)):
        by_source.setdefault(source, []).append(text)
    assert index.manifest == {s: content_hash(t) for s, t in by_source.items()}


@pytest.mark.parametrize("metric", METRICS)
def test_own_question_finds_its_chunk(metric):
    index = make_index(metric=metric, plant=False)
    rows = np.arange(300)
    top = top_k(index.vectors, index.questions[rows], 10, metric)
    hit_rate = np.mean([row in top[i] for i, row in enumerate(rows)])
    assert hit_rate >= 0.99


def test_top_k_matches_explicit_ranking_per_metric():
    rng = np.random.default_rng(0)
    corpus = rng.standard_normal((50, 8))
    queries = rng.standard_normal((5, 8))
    unit = corpus / np.linalg.norm(corpus, axis=1, keepdims=True)
    distances = np.linalg.norm(queries[:, None, :] - corpus[None, :, :], axis=2)
    expected = {
        "cosine": np.argsort(-(queries @ unit.T), axis=1)[:, :3],
        "dot": np.argsort(-(queries @ corpus.T), axis=1)[:, :3],
        "l2": np.argsort(distances, axis=1)[:, :3],
    }
    for metric, want in expected.items():
        assert np.array_equal(top_k(corpus, queries, 3, metric), want)


def test_top_k_exclude_removes_given_column():
    corpus = np.eye(4)
    top = top_k(corpus, corpus, 1, "dot", exclude=np.arange(4))
    assert not np.any(top[:, 0] == np.arange(4))
