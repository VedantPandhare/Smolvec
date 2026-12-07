"""The Shrink grid: dimensions x precision (SPEC §5.4 F1)."""

from __future__ import annotations

from dataclasses import dataclass

from smolvec.shrink.quantize import PRECISIONS

DIMS = (1536, 1024, 768, 512, 256, 128)
OVERSAMPLES = (1, 2, 4, 8)
RESCORED = ("int8", "binary")  # precisions that use float32 rescoring of a shortlist


@dataclass(frozen=True, order=True)
class Cell:
    dims: int
    precision: str

    @property
    def label(self) -> str:
        return f"{self.dims}d {self.precision}"


def default_grid(dim: int, source_type: str = "") -> list[Cell]:
    """Full dims plus each smaller standard size, at every precision.

    Pinecone stores float32 only, so only the dimension rows apply there.
    """
    dims = [dim] + [d for d in DIMS if d < dim]
    precisions = ("float32",) if source_type == "pinecone" else PRECISIONS
    return [Cell(d, p) for d in dims for p in precisions]
