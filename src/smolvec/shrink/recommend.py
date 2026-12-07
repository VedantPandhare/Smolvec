"""Cost columns, the Pareto set and the recommended setting (SPEC §5.4 F1)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from smolvec.shrink.grid import Cell
from smolvec.shrink.overlap import CellResult
from smolvec.shrink.quantize import PRECISIONS, bytes_per_vector


@dataclass(frozen=True)
class ShrinkRow:
    cell: Cell
    oversample: int
    strict: float
    tolerant: float
    bytes_per_vector: int
    memory_bytes: int  # index vectors in RAM
    relative_size: float  # vs float32 at full dims; also the rough relative scan cost
    originals_on_disk_bytes: int  # float32 vectors kept for rescoring (0 if no rescoring)
    hit_rate: float | None = None  # own-question hit rate, when questions were used

    def to_dict(self) -> dict:
        return {
            "dims": self.cell.dims,
            "precision": self.cell.precision,
            "oversample": self.oversample,
            "overlap_at_10": round(self.tolerant, 4),
            "overlap_at_10_strict": round(self.strict, 4),
            "bytes_per_vector": self.bytes_per_vector,
            "memory_bytes": self.memory_bytes,
            "relative_size": round(self.relative_size, 4),
            "originals_on_disk_bytes": self.originals_on_disk_bytes,
            "own_question_hit_at_10": None if self.hit_rate is None else round(self.hit_rate, 4),
        }


@dataclass(frozen=True)
class Recommendation:
    row: ShrinkRow
    met: bool  # False: nothing reached the target, so the original setting is kept
    target: float


def make_rows(results: Sequence[CellResult], n_vectors: int, full_dims: int) -> list[ShrinkRow]:
    full = bytes_per_vector(full_dims, "float32")
    rows = []
    for r in results:
        bpv = bytes_per_vector(r.cell.dims, r.cell.precision)
        originals = n_vectors * r.cell.dims * 4 if r.oversample > 1 else 0
        rows.append(
            ShrinkRow(
                r.cell,
                r.oversample,
                r.strict,
                r.tolerant,
                bpv,
                bpv * n_vectors,
                bpv / full,
                originals,
                r.hit_rate,
            )
        )
    return rows


def _cost_key(r: ShrinkRow) -> tuple:
    # cheaper memory, then less rescoring work, then higher precision, then more dims
    return (r.memory_bytes, r.oversample, PRECISIONS.index(r.cell.precision), -r.cell.dims)


def pareto(rows: Sequence[ShrinkRow]) -> list[ShrinkRow]:
    """Rows not beaten by another row that is no bigger, rescores no more candidates, and
    keeps at least as much."""
    out = []
    for r in rows:
        dominated = any(
            o.memory_bytes <= r.memory_bytes
            and o.oversample <= r.oversample
            and o.tolerant >= r.tolerant
            and (
                o.memory_bytes < r.memory_bytes
                or o.oversample < r.oversample
                or o.tolerant > r.tolerant
            )
            for o in rows
        )
        if not dominated:
            out.append(r)
    return sorted(out, key=_cost_key)


def recommend(rows: Sequence[ShrinkRow], target: float) -> Recommendation:
    ok = [r for r in rows if r.tolerant >= target]
    if ok:
        # cheapest; at equal cost the one that keeps more (so it is always on the Pareto set)
        def key(r: ShrinkRow) -> tuple:
            return (r.memory_bytes, r.oversample, -r.tolerant, *_cost_key(r)[2:])

        return Recommendation(min(ok, key=key), True, target)
    full_dims = max(r.cell.dims for r in rows)
    original = next(r for r in rows if r.cell == Cell(full_dims, "float32") and r.oversample == 1)
    return Recommendation(original, False, target)
