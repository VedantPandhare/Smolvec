"""Shared types for check results."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Finding:
    check: str  # e.g. "duplicates"
    kind: str  # e.g. "near_duplicate_group"
    chunk_ids: list[str]
    confidence: str  # "high" | "medium" | "low"
    evidence: dict[str, Any]
    fix: str


@dataclass
class CheckResult:
    check: str
    summary: dict[str, Any]
    findings: list[Finding] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # labels: estimates, sample sizes, caveats

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion (95% for the default z)."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))
