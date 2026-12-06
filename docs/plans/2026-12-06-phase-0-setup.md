# Phase 0: Project Setup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A uv-managed `smolvec` Python package with lint, tests and GitHub Actions CI, plus a deterministic synthetic-index generator with planted problems that every later check is tested against.

**Architecture:** `src/` layout package built with hatchling. Phase 0 ships no product features: only the package skeleton, tooling, CI and `tests/fixtures/synthetic.py`. The generator builds vectors from orthonormal directions (a shared "common" direction + topic centers + noise), so each planted problem (hub, duplicate, unreachable, crowded-out, broken, mixed-model, stale/orphan/missing) has a large, measured margin. A small brute-force top-k helper in `tests/fixtures/brute.py` proves the planted geometry for each metric.

**Tech Stack:** Python ≥ 3.10, uv, hatchling, numpy, pytest, ruff, GitHub Actions (`actions/checkout@v7`, `astral-sh/setup-uv@v7`).

## Global Constraints

- Python ≥ 3.10; CI tests on 3.10, 3.11, 3.12.
- `uv` for everything: `uv run pytest`, `uv run ruff check`, `uv run ruff format --check`.
- License: Apache-2.0 (`LICENSE` already in repo; add `NOTICE`).
- `.smolvec/` is always gitignored.
- Core stays free of DB client imports (none are added in Phase 0).
- Commits: small, one logical change each. **No `Co-Authored-By: Claude` lines and no "Generated with Claude Code" footers.**
- Fixture generator is deterministic for a given seed (SPEC §9 Phase 0 acceptance).
- Metrics supported by fixtures: `cosine`, `dot`, `l2` (SPEC §5.2; `l1` is added with the engine in Phase 2 only if needed).

## File structure

| File | Responsibility |
|---|---|
| `pyproject.toml` | package metadata, dependencies, ruff + pytest config |
| `uv.lock` | locked dependencies (generated) |
| `.python-version` | local default interpreter (3.12) |
| `.gitignore` | Python artifacts, `.venv/`, `.smolvec/` |
| `NOTICE` | Apache-2.0 notice |
| `README.md` | stub: what it is, status, dev commands |
| `src/smolvec/__init__.py` | `__version__` |
| `.github/workflows/ci.yml` | lint job + test matrix |
| `tests/__init__.py`, `tests/fixtures/__init__.py` | make `tests.fixtures` importable |
| `tests/fixtures/synthetic.py` | `make_index()`, `SyntheticIndex`, `Planted`, `content_hash()` |
| `tests/fixtures/brute.py` | `scores()`, `top_k()`: exact brute-force reference |
| `tests/test_package.py` | package imports, version matches metadata |
| `tests/fixtures/test_synthetic_basic.py` | determinism, shapes, clean index |
| `tests/fixtures/test_synthetic_planted.py` | planted vector problems hold, per metric |
| `tests/fixtures/test_synthetic_sources.py` | stale / orphan / missing sources |

---

### Task 1: Package skeleton and tooling

**Files:**
- Create: `pyproject.toml`, `.python-version`, `.gitignore`, `NOTICE`, `README.md`, `src/smolvec/__init__.py`, `tests/__init__.py`, `tests/test_package.py`
- Generated: `uv.lock`

**Interfaces:**
- Produces: importable package `smolvec` with `smolvec.__version__: str`; `tests` is a package so later tests can `from tests.fixtures.synthetic import ...`.

- [ ] **Step 1: Write `pyproject.toml`**

```toml
[project]
name = "smolvec"
version = "0.0.1"
description = "A read-only checkup for RAG vector databases: shrink your index and find broken, duplicate, stale and unreachable chunks."
readme = "README.md"
license = "Apache-2.0"
license-files = ["LICENSE", "NOTICE"]
requires-python = ">=3.10"
authors = [{ name = "Vedant Pandhare" }]
dependencies = ["numpy>=1.26"]

[dependency-groups]
dev = ["pytest>=8", "ruff>=0.6"]

[build-system]
requires = ["hatchling>=1.27"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/smolvec"]

[tool.ruff]
line-length = 100
target-version = "py310"

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B", "NPY"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra"
```

- [ ] **Step 2: Write `.python-version`, `.gitignore`, `NOTICE`, `README.md`**

`.python-version`:
```
3.12
```

`.gitignore`:
```
# Python
__pycache__/
*.py[cod]
*.egg-info/
build/
dist/
.venv/
.pytest_cache/
.ruff_cache/
.mypy_cache/
.coverage
htmlcov/

# smolvec snapshots contain users' data: never commit them
.smolvec/

# Editors / OS
.vscode/
.idea/
.DS_Store
Thumbs.db
```

`NOTICE`:
```
SmolVec
Copyright 2026 Vedant Pandhare

This product is licensed under the Apache License, Version 2.0 (see LICENSE).
```

`README.md`:
````markdown
# SmolVec

A read-only checkup for vector databases used in RAG. It shows how far you can **shrink** your index without losing retrieval quality, and finds the chunks that are broken, duplicated, stale, crowded out or impossible to retrieve.

> **Status:** early development (Phase 0). Not usable yet. See [SPEC.md](SPEC.md) for the design.

## Development

```bash
uv sync
uv run pytest
uv run ruff check
uv run ruff format --check
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
````

- [ ] **Step 3: Write the failing test `tests/test_package.py`** (and an empty `tests/__init__.py`)

```python
from importlib.metadata import version

import smolvec


def test_version_matches_package_metadata():
    assert smolvec.__version__ == version("smolvec")
```

- [ ] **Step 4: Run it to verify it fails**

Run: `uv run pytest tests/test_package.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'smolvec'` (or an import error: the package has no source yet).

- [ ] **Step 5: Write `src/smolvec/__init__.py`**

```python
"""SmolVec: a read-only checkup for RAG vector databases."""

__version__ = "0.0.1"
```

- [ ] **Step 6: Run tests and lint**

Run: `uv run pytest -v` → Expected: 1 passed.
Run: `uv run ruff check && uv run ruff format --check` → Expected: no errors.
`uv.lock` is created by `uv run`.

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml uv.lock .python-version .gitignore NOTICE README.md src tests
git commit -m "Set up uv package skeleton with pytest and ruff"
```

---

### Task 2: GitHub Actions CI

**Files:**
- Create: `.github/workflows/ci.yml`

**Interfaces:**
- Consumes: `uv run ruff check`, `uv run ruff format --check`, `uv run pytest` from Task 1.

- [ ] **Step 1: Write `.github/workflows/ci.yml`**

```yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:

jobs:
  lint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: astral-sh/setup-uv@v7
      - run: uv run --locked ruff check
      - run: uv run --locked ruff format --check

  test:
    runs-on: ubuntu-latest
    strategy:
      fail-fast: false
      matrix:
        python-version: ["3.10", "3.11", "3.12"]
    steps:
      - uses: actions/checkout@v7
      - uses: astral-sh/setup-uv@v7
        with:
          python-version: ${{ matrix.python-version }}
      - run: uv run --locked pytest
```

- [ ] **Step 2: Verify the same commands pass locally on every CI Python**

Run:
```bash
uv run --locked ruff check && uv run --locked ruff format --check
for v in 3.10 3.11 3.12; do uv run --locked --python $v pytest -q || break; done
```
Expected: lint clean; `1 passed` three times. (uv downloads missing interpreters.)

- [ ] **Step 3: Commit**

```bash
git add .github/workflows/ci.yml
git commit -m "Add CI: ruff lint and pytest on Python 3.10-3.12"
```

CI goes green on GitHub once the branch is pushed and a PR is opened (needs the owner's OK to push).

---

### Task 3: Synthetic index generator: clean base, determinism, brute-force helper

**Files:**
- Create: `tests/fixtures/__init__.py` (empty), `tests/fixtures/synthetic.py`, `tests/fixtures/brute.py`
- Test: `tests/fixtures/test_synthetic_basic.py`

**Interfaces:**
- Produces (used by Tasks 4–5 and every later phase):
  - `make_index(seed: int = 0, *, n: int = 2000, dim: int = 384, n_topics: int = 20, metric: str = "cosine", plant: bool = True) -> SyntheticIndex`
  - `SyntheticIndex` (frozen dataclass): `ids: list[str]`, `vectors: np.ndarray` (float32 `[N, D]`, raw), `questions: np.ndarray` (float32 `[N, D]`, unit-norm own-question vector per chunk), `texts: list[str]`, `sources: list[str]`, `manifest: dict[str, str]`, `metric: str`, `planted: Planted`; method `rows(chunk_ids: list[str]) -> np.ndarray` (int64 row indices).
  - `Planted` (frozen dataclass): `duplicate_groups: list[list[str]]`, `hubs`, `unreachable: list[str]`, `crowded_out: dict[str, list[str]]` (target → crowders), `nan_vectors`, `inf_vectors`, `zero_vectors`, `norm_outliers`, `mixed_model`, `stale_sources`, `orphan_sources`, `missing_sources: list[str]`; properties `broken -> list[str]`, `special_chunk_ids -> set[str]`.
  - `content_hash(texts: list[str]) -> str`, `METRICS = ("cosine", "dot", "l2")`.
  - `brute.scores(corpus, queries, metric) -> np.ndarray` (higher = closer), `brute.top_k(corpus, queries, k, metric, exclude=None) -> np.ndarray` (int `[Q, k]`, best first).

In this task, `plant=True` and `plant=False` produce the same clean index; Tasks 4–5 add planting. Tests in this task use `plant=False` except where noted.

- [ ] **Step 1: Write the failing tests `tests/fixtures/test_synthetic_basic.py`**

```python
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
    for _, text, source in sorted(zip(index.ids, index.texts, index.sources)):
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
    expected = {
        "cosine": np.argsort(-(queries @ unit.T), axis=1)[:, :3],
        "dot": np.argsort(-(queries @ corpus.T), axis=1)[:, :3],
        "l2": np.argsort(
            np.linalg.norm(queries[:, None, :] - corpus[None, :, :], axis=2), axis=1
        )[:, :3],
    }
    for metric, want in expected.items():
        assert np.array_equal(top_k(corpus, queries, 3, metric), want)


def test_top_k_exclude_removes_given_column():
    corpus = np.eye(4)
    top = top_k(corpus, corpus, 1, "dot", exclude=np.arange(4))
    assert not np.any(top[:, 0] == np.arange(4))
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/fixtures/test_synthetic_basic.py -v`
Expected: FAIL at collection, `ModuleNotFoundError: No module named 'tests.fixtures.brute'`.

- [ ] **Step 3: Write `tests/fixtures/brute.py`**

```python
"""Exact brute-force nearest neighbours: the reference every engine is tested against."""

from __future__ import annotations

import numpy as np


def scores(corpus: np.ndarray, queries: np.ndarray, metric: str) -> np.ndarray:
    """Similarity of every query to every corpus row, shape [Q, N]. Higher means closer."""
    corpus = np.asarray(corpus, dtype=np.float64)
    queries = np.asarray(queries, dtype=np.float64)
    if metric == "cosine":
        corpus = corpus / np.linalg.norm(corpus, axis=1, keepdims=True)
        queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)
        return queries @ corpus.T
    if metric == "dot":
        return queries @ corpus.T
    if metric == "l2":
        sq = (queries**2).sum(1)[:, None] + (corpus**2).sum(1)[None, :] - 2 * queries @ corpus.T
        return -sq
    raise ValueError(f"unknown metric {metric!r}")


def top_k(
    corpus: np.ndarray,
    queries: np.ndarray,
    k: int,
    metric: str,
    exclude: np.ndarray | None = None,
) -> np.ndarray:
    """Row indices of the k closest corpus rows per query, best first.

    `exclude[i]` is a corpus row that query i must not return (e.g. the query itself).
    """
    s = scores(corpus, queries, metric)
    if exclude is not None:
        s[np.arange(len(s)), exclude] = -np.inf
    return np.argsort(-s, axis=1, kind="stable")[:, :k]
```

- [ ] **Step 4: Write `tests/fixtures/synthetic.py` (clean base only; planting comes in Tasks 4–5)**

```python
"""Deterministic synthetic vector indexes with planted problems.

Every smolvec check is tested against these indexes. Each planted problem is listed
in `SyntheticIndex.planted`, so a test can assert that a check finds exactly what was
planted, and that a clean index (`plant=False`) produces no findings.

Geometry (all base directions are orthonormal):

    chunk = unit(common + 0.6 * topic_center + 1.6 * noise)     noise: random unit vector

`common` is shared by every chunk, like the anisotropy of real embedding models.
Measured cosines: same topic ~0.35, other topic ~0.26, highest clean pair ~0.52.
A vector close to `common` is nearer to almost every chunk than the chunk's own
topic is: that is how hubs are planted.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

METRICS = ("cosine", "dot", "l2")

CENTER_WEIGHT = 0.6
NOISE_WEIGHT = 1.6
QUESTION_NOISE = 0.6
NORM_SPREAD = 0.02  # log-normal sigma of vector norms for dot / l2 indexes
CHUNKS_PER_SOURCE = 4


def content_hash(texts: list[str]) -> str:
    """Hash of one source's chunk texts, given in chunk-id order."""
    return hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class Planted:
    """Ids of every planted problem (chunk ids, or source ids for the last three)."""

    duplicate_groups: list[list[str]] = field(default_factory=list)
    hubs: list[str] = field(default_factory=list)
    unreachable: list[str] = field(default_factory=list)
    crowded_out: dict[str, list[str]] = field(default_factory=dict)  # target -> crowders
    nan_vectors: list[str] = field(default_factory=list)
    inf_vectors: list[str] = field(default_factory=list)
    zero_vectors: list[str] = field(default_factory=list)
    norm_outliers: list[str] = field(default_factory=list)
    mixed_model: list[str] = field(default_factory=list)
    stale_sources: list[str] = field(default_factory=list)
    orphan_sources: list[str] = field(default_factory=list)
    missing_sources: list[str] = field(default_factory=list)

    @property
    def broken(self) -> list[str]:
        return self.nan_vectors + self.inf_vectors + self.zero_vectors + self.norm_outliers

    @property
    def special_chunk_ids(self) -> set[str]:
        """Every chunk that is part of a planted problem."""
        ids = set(self.hubs) | set(self.unreachable) | set(self.mixed_model) | set(self.broken)
        for group in self.duplicate_groups:
            ids |= set(group)
        for target, crowders in self.crowded_out.items():
            ids |= {target, *crowders}
        return ids


@dataclass(frozen=True)
class SyntheticIndex:
    ids: list[str]
    vectors: np.ndarray  # float32 [N, D], raw, as the DB would store them
    questions: np.ndarray  # float32 [N, D], unit-norm "own question" vector per chunk
    texts: list[str]
    sources: list[str]  # source id per chunk
    manifest: dict[str, str]  # source id -> content hash of the source documents today
    metric: str
    planted: Planted

    def rows(self, chunk_ids: list[str]) -> np.ndarray:
        position = {cid: i for i, cid in enumerate(self.ids)}
        return np.array([position[c] for c in chunk_ids], dtype=np.int64)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _chunk_id(i: int) -> str:
    return f"c{i:06d}"


class _Space:
    """Random orthonormal directions, and helpers to draw vectors and texts in them."""

    def __init__(self, rng: np.random.Generator, dim: int, n_topics: int) -> None:
        self.rng = rng
        self.dim = dim
        self.n_topics = n_topics
        basis, _ = np.linalg.qr(rng.standard_normal((dim, 2 + 2 * n_topics)))
        self.common = basis[:, 0]
        self.common_b = basis[:, 1]  # "model B" for mixed-model blocks
        self.centers = basis[:, 2 : 2 + n_topics].T
        self.centers_b = basis[:, 2 + n_topics :].T

    def noise(self) -> np.ndarray:
        return _unit(self.rng.standard_normal(self.dim))

    def chunk(self, topic: int, model_b: bool = False) -> np.ndarray:
        common = self.common_b if model_b else self.common
        centers = self.centers_b if model_b else self.centers
        t = topic % self.n_topics
        return _unit(common + CENTER_WEIGHT * centers[t] + NOISE_WEIGHT * self.noise())

    def question(self, vector: np.ndarray) -> np.ndarray:
        return _unit(vector + QUESTION_NOISE * self.noise())

    def text(self, label: str, topic: int) -> str:
        t = topic % self.n_topics
        words = " ".join(f"t{t}w{j}" for j in self.rng.integers(0, 50, size=20))
        return f"{label}. Topic {t}: {words}"


class _Rows:
    """Rows in id order: the id of row i is `_chunk_id(i)`."""

    def __init__(self) -> None:
        self.vectors: list[np.ndarray] = []
        self.questions: list[np.ndarray] = []
        self.texts: list[str] = []

    def add(self, vector: np.ndarray, question: np.ndarray, text: str) -> str:
        self.vectors.append(vector)
        self.questions.append(question)
        self.texts.append(text)
        return _chunk_id(len(self.vectors) - 1)


def make_index(
    seed: int = 0,
    *,
    n: int = 2000,
    dim: int = 384,
    n_topics: int = 20,
    metric: str = "cosine",
    plant: bool = True,
) -> SyntheticIndex:
    """Build a synthetic index of `n` clean chunks, plus planted problems if `plant`."""
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
    if dim < 2 + 2 * n_topics:
        raise ValueError(f"dim must be at least 2 + 2 * n_topics = {2 + 2 * n_topics}")

    rng = np.random.default_rng(seed)
    space = _Space(rng, dim, n_topics)
    rows = _Rows()
    for i in range(n):
        v = space.chunk(i)
        rows.add(v, space.question(v), space.text(f"Passage {i}", i))

    planted = Planted()

    sources = [f"src-{i // CHUNKS_PER_SOURCE:05d}" for i in range(len(rows.vectors))]
    by_source: dict[str, list[str]] = {}
    for text, source in zip(rows.texts, sources):
        by_source.setdefault(source, []).append(text)
    manifest = {s: content_hash(t) for s, t in by_source.items()}

    vectors = np.stack(rows.vectors)
    if metric != "cosine":
        vectors = vectors * np.exp(rng.normal(0.0, NORM_SPREAD, size=(len(vectors), 1)))

    order = rng.permutation(len(rows.vectors))
    return SyntheticIndex(
        ids=[_chunk_id(int(i)) for i in order],
        vectors=vectors[order].astype(np.float32),
        questions=np.stack(rows.questions)[order].astype(np.float32),
        texts=[rows.texts[i] for i in order],
        sources=[sources[i] for i in order],
        manifest=manifest,
        metric=metric,
        planted=planted,
    )
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/fixtures/test_synthetic_basic.py -v`
Expected: all PASS. If `test_own_question_finds_its_chunk` or the near-duplicate test fails, re-check the constants against the module docstring before changing tests.

- [ ] **Step 6: Lint and commit**

```bash
uv run ruff check && uv run ruff format --check
git add tests/fixtures
git commit -m "Add deterministic synthetic index generator and brute-force top-k reference"
```

---

### Task 4: Plant vector problems (duplicates, hubs, unreachable, crowded-out, broken, mixed-model)

**Files:**
- Modify: `tests/fixtures/synthetic.py` (add constants, planting functions, call them in `make_index`)
- Test: `tests/fixtures/test_synthetic_planted.py`

**Interfaces:**
- Consumes: `make_index`, `Planted`, `_Space`, `_Rows`, `_unit`, `_chunk_id` (Task 3); `brute.top_k`, `brute.scores`.
- Produces: `make_index(plant=True)` fills `Planted` chunk fields. Counts (module constants): `N_DUPLICATE_GROUPS = 10` (groups of 2 or 3), `N_HUBS = 5`, `N_UNREACHABLE = 10`, `N_CROWDED_OUT = 5` with `CROWDERS_PER_TARGET = 12`, 2 NaN, 2 Inf, 2 zero, 3 norm outliers (`NORM_OUTLIER_SCALE = 50.0`), `N_MIXED_MODEL = 100`.

Geometry of each problem (margins measured in a prototype over 3 seeds: hubs in 100% of top-10 lists, unreachable never in top-50, crowded-out target at rank 13, own-question hit rate 100%):
- **Duplicate:** `unit(original + 0.05 * noise)` (cosine ≈ 0.999), same text and question as the original.
- **Hub:** `unit(common + 0.3 * center_s + 0.1 * noise)`: cosine ≈ 0.48 with every chunk, above same-topic ≈ 0.35. Hubs are ≈ 0.91 to each other, so they are not duplicates.
- **Unreachable:** a topic-t chunk whose own question is a topic-u question (`unit(common + 0.6 * center_u + 0.6 * noise)`), so ≥ 100 topic-u chunks outrank it.
- **Crowded-out:** question `q` = a normal chunk vector; 12 crowders `unit(q + 0.3 * noise)` (cosine ≈ 0.96 to q, ≈ 0.92 to each other); target `unit(q + 0.6 * noise)` (≈ 0.86) ranks 13th.
- **Broken:** all-NaN rows, rows with one `+inf`, all-zero rows, and normal chunks scaled ×50.
- **Mixed-model:** chunks built on `common_b` and `centers_b` (orthogonal to model A), cosine ≈ 0 with model-A chunks.

- [ ] **Step 1: Write the failing tests `tests/fixtures/test_synthetic_planted.py`**

```python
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
    roles += [c for c in p.crowded_out.values()]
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
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/fixtures/test_synthetic_planted.py -v`
Expected: FAIL, e.g. `test_counts` with `assert 0 == 10`.

- [ ] **Step 3: Add planting to `tests/fixtures/synthetic.py`**

Add constants after `CHUNKS_PER_SOURCE`:

```python
N_DUPLICATE_GROUPS = 10
N_HUBS = 5
N_UNREACHABLE = 10
N_CROWDED_OUT = 5
CROWDERS_PER_TARGET = 12
N_NAN = N_INF = N_ZERO = 2
N_NORM_OUTLIERS = 3
NORM_OUTLIER_SCALE = 50.0
N_MIXED_MODEL = 100
```

Add these functions before `make_index`:

```python
def _plant_duplicates(space: _Space, rows: _Rows, n_base: int) -> list[list[str]]:
    groups = []
    originals = space.rng.choice(n_base, size=N_DUPLICATE_GROUPS, replace=False)
    for k, original in enumerate(int(o) for o in originals):
        group = [_chunk_id(original)]
        for _ in range(1 + k % 2):  # groups of 2 and 3
            v = _unit(rows.vectors[original] + 0.05 * space.noise())
            group.append(rows.add(v, rows.questions[original], rows.texts[original]))
        groups.append(group)
    return groups


def _plant_hubs(space: _Space, rows: _Rows) -> list[str]:
    hubs = []
    for s in range(N_HUBS):
        center = space.centers[s % space.n_topics]
        v = _unit(space.common + 0.3 * center + 0.1 * space.noise())
        text = (
            f"Cookie notice {s}. We use cookies to improve your experience. "
            "All rights reserved. Contact support."
        )
        hubs.append(rows.add(v, space.question(v), text))
    return hubs


def _plant_unreachable(space: _Space, rows: _Rows) -> list[str]:
    ids = []
    for k in range(N_UNREACHABLE):
        other = space.centers[(k + 1) % space.n_topics]
        question = _unit(space.common + CENTER_WEIGHT * other + QUESTION_NOISE * space.noise())
        ids.append(rows.add(space.chunk(k), question, space.text(f"Unreachable {k}", k)))
    return ids


def _plant_crowded_out(space: _Space, rows: _Rows) -> dict[str, list[str]]:
    crowded = {}
    for k in range(N_CROWDED_OUT):
        question = space.chunk(k)
        crowders = []
        for j in range(CROWDERS_PER_TARGET):
            v = _unit(question + 0.3 * space.noise())
            crowders.append(rows.add(v, space.question(v), space.text(f"Crowder {k}.{j}", k)))
        target_vector = _unit(question + 0.6 * space.noise())
        target = rows.add(target_vector, question, space.text(f"Crowded target {k}", k))
        crowded[target] = crowders
    return crowded


def _plant_broken(space: _Space, rows: _Rows) -> dict[str, list[str]]:
    broken: dict[str, list[str]] = {"nan": [], "inf": [], "zero": [], "outlier": []}
    for k in range(N_NAN):
        question = space.question(space.chunk(k))
        broken["nan"].append(rows.add(np.full(space.dim, np.nan), question, f"NaN row {k}"))
    for k in range(N_INF):
        v = space.chunk(k).copy()
        v[0] = np.inf
        broken["inf"].append(rows.add(v, space.question(space.chunk(k)), f"Inf row {k}"))
    for k in range(N_ZERO):
        question = space.question(space.chunk(k))
        broken["zero"].append(rows.add(np.zeros(space.dim), question, f"Zero row {k}"))
    for k in range(N_NORM_OUTLIERS):
        v = space.chunk(k)
        text = space.text(f"Norm outlier {k}", k)
        broken["outlier"].append(rows.add(NORM_OUTLIER_SCALE * v, space.question(v), text))
    return broken


def _plant_mixed_model(space: _Space, rows: _Rows) -> list[str]:
    ids = []
    for k in range(N_MIXED_MODEL):
        v = space.chunk(k, model_b=True)
        ids.append(rows.add(v, space.question(v), space.text(f"Model B passage {k}", k)))
    return ids
```

In `make_index`, replace `planted = Planted()` with:

```python
    planted = Planted()
    if plant:
        duplicate_groups = _plant_duplicates(space, rows, n)
        hubs = _plant_hubs(space, rows)
        unreachable = _plant_unreachable(space, rows)
        crowded_out = _plant_crowded_out(space, rows)
        broken = _plant_broken(space, rows)
        mixed_model = _plant_mixed_model(space, rows)
        planted = Planted(
            duplicate_groups=duplicate_groups,
            hubs=hubs,
            unreachable=unreachable,
            crowded_out=crowded_out,
            nan_vectors=broken["nan"],
            inf_vectors=broken["inf"],
            zero_vectors=broken["zero"],
            norm_outliers=broken["outlier"],
            mixed_model=mixed_model,
        )
```

Also guard the norm scaling against warnings from NaN/Inf rows (numpy multiplies them silently, so no change is needed; confirm no `RuntimeWarning` appears in the test run).

- [ ] **Step 4: Run all fixture tests**

Run: `uv run pytest tests/fixtures -v`
Expected: all PASS, for all three metrics. Task 3 tests still pass (they use `plant=False`, or compare two identical planted builds).

- [ ] **Step 5: Lint and commit**

```bash
uv run ruff check && uv run ruff format --check
git add tests/fixtures
git commit -m "Plant duplicates, hubs, unreachable, crowded-out, broken and mixed-model chunks in fixtures"
```

---

### Task 5: Plant source problems (stale, orphan, missing)

**Files:**
- Modify: `tests/fixtures/synthetic.py` (manifest section of `make_index`)
- Test: `tests/fixtures/test_synthetic_sources.py`

**Interfaces:**
- Consumes: `make_index`, `content_hash`, `Planted` (Tasks 3–4).
- Produces: `Planted.stale_sources`, `orphan_sources`, `missing_sources` (5 each, `N_STALE = N_ORPHAN = N_MISSING = 5`). Stale: in the manifest with a different hash. Orphan: chunks exist, source absent from the manifest. Missing: in the manifest, no chunks (`src-missing-{k}`).

- [ ] **Step 1: Write the failing tests `tests/fixtures/test_synthetic_sources.py`**

```python
from tests.fixtures.synthetic import content_hash, make_index


def _actual_hashes(index):
    by_source: dict[str, list[str]] = {}
    for _, text, source in sorted(zip(index.ids, index.texts, index.sources)):
        by_source.setdefault(source, []).append(text)
    return {s: content_hash(t) for s, t in by_source.items()}


def test_planted_source_problems_are_exactly_as_listed():
    index = make_index(seed=3)
    actual = _actual_hashes(index)
    manifest = index.manifest
    p = index.planted

    stale = {s for s in actual if s in manifest and manifest[s] != actual[s]}
    orphan = {s for s in actual if s not in manifest}
    missing = {s for s in manifest if s not in actual}

    assert stale == set(p.stale_sources)
    assert orphan == set(p.orphan_sources)
    assert missing == set(p.missing_sources)
    assert len(stale) == len(orphan) == len(missing) == 5


def test_source_problem_sets_are_disjoint():
    p = make_index(seed=3).planted
    all_sources = p.stale_sources + p.orphan_sources + p.missing_sources
    assert len(all_sources) == len(set(all_sources))


def test_every_other_source_matches_manifest():
    index = make_index(seed=3)
    actual = _actual_hashes(index)
    p = index.planted
    planted = set(p.stale_sources) | set(p.orphan_sources)
    for source, digest in actual.items():
        if source not in planted:
            assert index.manifest[source] == digest
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/fixtures/test_synthetic_sources.py -v`
Expected: FAIL. With nothing planted, all three sets are empty, so `assert len(stale) == len(orphan) == len(missing) == 5` fails (`0 == 5`).

- [ ] **Step 3: Plant source problems in `make_index`**

Add constant after `N_MIXED_MODEL`:

```python
N_STALE = N_ORPHAN = N_MISSING = 5
```

Add `import dataclasses` at the top (with the other imports), and after `manifest = {...}` in `make_index` add:

```python
    if plant:
        picked = [str(s) for s in rng.permutation(sorted(manifest))]
        stale = picked[:N_STALE]
        orphan = picked[N_STALE : N_STALE + N_ORPHAN]
        missing = [f"src-missing-{k}" for k in range(N_MISSING)]
        for source in stale:
            manifest[source] = content_hash([f"Edited version of {source}"])
        for source in orphan:
            del manifest[source]
        for k, source in enumerate(missing):
            manifest[source] = content_hash([f"New document {k}"])
        planted = dataclasses.replace(
            planted, stale_sources=stale, orphan_sources=orphan, missing_sources=missing
        )
```

- [ ] **Step 4: Run the full suite**

Run: `uv run pytest -v`
Expected: all PASS.

- [ ] **Step 5: Lint and commit**

```bash
uv run ruff check && uv run ruff format --check
git add tests/fixtures
git commit -m "Plant stale, orphan and missing sources in fixtures"
```

---

### Task 6: Phase 0 acceptance check

**Files:** none changed unless a check fails.

- [ ] **Step 1: Full local CI equivalent on every Python version**

```bash
uv run --locked ruff check && uv run --locked ruff format --check
for v in 3.10 3.11 3.12; do uv run --locked --python $v pytest -q || break; done
```
Expected: lint clean; all tests pass on 3.10, 3.11 and 3.12.

- [ ] **Step 2: Determinism spot check across processes**

```bash
uv run python -c "from tests.fixtures.synthetic import make_index; import hashlib; i=make_index(seed=42); print(hashlib.sha256(i.vectors.tobytes()).hexdigest()[:16])"
```
Run twice. Expected: the same hash both times.

- [ ] **Step 3: Push and confirm CI is green** (only with the owner's OK)

```bash
git push -u origin phase-0
gh pr create --base main --title "Phase 0: project setup" --body "..."
gh pr checks --watch
```
Expected: `lint` and `test (3.10 / 3.11 / 3.12)` all pass. PR body has no "Generated with Claude Code" footer.

**Deferred from SPEC Phase 0, by design:**
- **SciFact sample dataset** (embed with `BAAI/bge-small-en-v1.5` on Kaggle/Colab, publish as a release asset). It is first needed in Phase 3 (Shrink reference numbers), needs a GPU notebook and a GitHub release, so it is scheduled as the first task of Phase 3's plan. Phase 0's acceptance criteria (CI green, deterministic generator) don't depend on it.
