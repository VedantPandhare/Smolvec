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

import dataclasses
import hashlib
from dataclasses import dataclass, field

import numpy as np

METRICS = ("cosine", "dot", "l2")

CENTER_WEIGHT = 0.6
NOISE_WEIGHT = 1.6
QUESTION_NOISE = 0.6
NORM_SPREAD = 0.02  # log-normal sigma of vector norms for dot / l2 indexes
CHUNKS_PER_SOURCE = 4

N_DUPLICATE_GROUPS = 10
N_HUBS = 5
N_UNREACHABLE = 10
N_CROWDED_OUT = 5
CROWDERS_PER_TARGET = 12
N_NAN = N_INF = N_ZERO = 2
N_NORM_OUTLIERS = 3
NORM_OUTLIER_SCALE = 50.0
N_MIXED_MODEL = 100
N_STALE = N_ORPHAN = N_MISSING = 5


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
    # per chunk: hash of its source's documents when it was indexed (stale ones differ from
    # `manifest` today)
    indexed_hashes: list[str] = field(default_factory=list)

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

    sources = [f"src-{i // CHUNKS_PER_SOURCE:05d}" for i in range(len(rows.vectors))]
    by_source: dict[str, list[str]] = {}
    for text, source in zip(rows.texts, sources, strict=True):
        by_source.setdefault(source, []).append(text)
    manifest = {s: content_hash(t) for s, t in by_source.items()}
    at_index = dict(manifest)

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
        indexed_hashes=[at_index[sources[i]] for i in order],
    )
