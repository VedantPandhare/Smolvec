"""Size modes and the pre-flight check (SPEC §5.6).

Before anything heavy runs, estimate what it will use and compare with the machine.
Hard stops (not enough disk) always apply; everything else is a warning or a question.
"""

from __future__ import annotations

import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import psutil

from smolvec.errors import ConfigError

GB = 1024**3
SMALL_MAX_BYTES = 3 * GB  # <= ~1M chunks at 768-d
MEDIUM_MAX_BYTES = 30 * GB  # <= ~10M chunks at 768-d
ROW_OVERHEAD_BYTES = 256  # ids, metadata and text per row, rough
CONFIRM_SECONDS = 30 * 60
# Rough records-per-second read rates, refined by Phase 2 benchmarks.
READ_RATES = {
    "files": 200_000,
    "chroma": 20_000,
    "qdrant": 10_000,
    "pgvector": 20_000,
    "pinecone": 2_000,
}
DEFAULT_READ_RATE = 5_000


# Effective float32 matmul throughput of the exact search, calibrated by
# scripts/bench_neighbours.py (see docs/benchmarks.md). Conservative.
SEARCH_GFLOPS = 30.0


def estimate_check_seconds(n: int, dim: int, queries: int, passes: int) -> float:
    """Rough time for the vector checks: `passes` exact searches of queries x corpus."""
    return passes * 2.0 * n * dim * queries / (SEARCH_GFLOPS * 1e9) + n / 2e6


@dataclass(frozen=True)
class ModeDecision:
    mode: str  # "full" | "within"
    sample_p: float
    tier: str  # "small" | "medium" | "large"
    reason: str


def vector_bytes(count: int, dim: int) -> int:
    return count * dim * 4


def tier_of(count: int, dim: int) -> str:
    volume = vector_bytes(count, dim)
    if volume <= SMALL_MAX_BYTES:
        return "small"
    if volume <= MEDIUM_MAX_BYTES:
        return "medium"
    return "large"


def choose_mode(
    source_type: str,
    count: int,
    dim: int,
    requested: str = "auto",
    within_chunks: int = 200_000,
) -> ModeDecision:
    if requested not in ("auto", "full", "within"):
        raise ConfigError(f"mode must be auto, full or within, got {requested!r}")
    tier = tier_of(count, dim)
    if requested != "auto":
        mode, reason = requested, f"{requested} mode requested"
    elif source_type == "pinecone":
        mode, reason = "within", "Pinecone defaults to within mode (reads cost money)"
    elif tier == "large":
        mode, reason = "within", "large index (> 30 GB of vectors): within mode by default"
    else:
        mode, reason = "full", f"{tier} index: full mode"
    p = 1.0 if mode == "full" else min(1.0, within_chunks / max(count, 1))
    return ModeDecision(mode, p, tier, reason)


@dataclass(frozen=True)
class Estimate:
    rows_read: int
    rows_stored: int
    disk_bytes: int
    peak_ram_bytes: int
    seconds: float
    read_units: int = 0  # Pinecone only


# Pinecone costs (docs.pinecone.io, checked 2026-12-06): list = 1 RU per <= 100 ids;
# fetch = 1 RU per 10 records (min 1), <= 1,000 ids per call.
PINECONE_FETCH_PER_RU = 10
PINECONE_FETCH_MAX = 1000
PINECONE_LIST_PAGE = 100


def pinecone_read_units(count: int, sample_p: float) -> int:
    """Upper bound on RUs to list every id and fetch the sampled ones."""
    listed = math.ceil(count / PINECONE_LIST_PAGE) or 1
    # Hash sampling keeps ~count*p ids, not exactly: add a 4-sigma binomial margin.
    expected = count * sample_p
    fetched = min(count, math.ceil(expected + 4 * math.sqrt(expected * (1 - sample_p)) + 1))
    calls = math.ceil(fetched / PINECONE_FETCH_MAX)
    return listed + math.ceil(fetched / PINECONE_FETCH_PER_RU) + calls


def pinecone_fit(count: int, max_read_units: int) -> float | None:
    """Largest sampling fraction whose estimated RUs fit the cap; None if even listing won't."""
    if count <= 0:
        return 1.0
    lo, hi = 0.0, 1.0  # binary search: the estimate grows with p
    if pinecone_read_units(count, 1.0) <= max_read_units:
        return 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if pinecone_read_units(count, mid) <= max_read_units:
            lo = mid
        else:
            hi = mid
    return lo if lo * count >= 1 else None


def ram_per_batch(batch_size: int, dim: int) -> int:
    # vectors as returned by the client (python floats, ~4x) + float32 copy + row overhead
    return batch_size * (dim * 4 * 5 + 4 * ROW_OVERHEAD_BYTES)


def estimate_snapshot(
    source_type: str, count: int, dim: int, sample_p: float, batch_size: int
) -> Estimate:
    stored = math.ceil(count * sample_p)
    rate = READ_RATES.get(source_type, DEFAULT_READ_RATE)
    pinecone = source_type == "pinecone"
    return Estimate(
        rows_read=count,
        rows_stored=stored,
        disk_bytes=stored * (dim * 4 + ROW_OVERHEAD_BYTES),
        peak_ram_bytes=ram_per_batch(batch_size, dim),
        seconds=(stored if pinecone else count) / rate,
        read_units=pinecone_read_units(count, sample_p) if pinecone else 0,
    )


@dataclass(frozen=True)
class Preflight:
    estimate: Estimate
    free_disk: int
    available_ram: int
    batch_size: int
    warnings: list[str] = field(default_factory=list)
    stop: str | None = None
    needs_confirm: bool = False

    def lines(self) -> list[str]:
        e = self.estimate
        disk_share = e.disk_bytes / self.free_disk if self.free_disk else float("inf")
        return [
            f"Disk:  {human_bytes(e.disk_bytes)} needed, {human_bytes(self.free_disk)} free "
            f"({disk_share:.0%} of free space)",
            f"RAM:   ~{human_bytes(e.peak_ram_bytes)} peak, "
            f"{human_bytes(self.available_ram)} available",
            f"Time:  ~{human_seconds(e.seconds)}",
        ] + ([f"Reads: ~{e.read_units:,} Pinecone read units"] if e.read_units else [])


def check(
    estimate: Estimate,
    *,
    free_disk: int,
    available_ram: int,
    batch_size: int,
    dim: int,
    confirm_seconds: float = CONFIRM_SECONDS,
    max_read_units: int | None = None,
) -> Preflight:
    warnings: list[str] = []
    stop = None
    confirm = estimate.read_units > 0  # anything that costs money is confirmed
    if max_read_units is not None and estimate.read_units > max_read_units:
        stop = (
            f"needs ~{estimate.read_units:,} read units, over max_read_units = "
            f"{max_read_units:,}. Use within mode or raise the cap."
        )
    elif estimate.disk_bytes > free_disk:
        stop = (
            f"not enough disk: need {human_bytes(estimate.disk_bytes)}, "
            f"{human_bytes(free_disk)} free. Use --mode within or free some space."
        )
    elif estimate.disk_bytes > 0.5 * free_disk:
        warnings.append("snapshot uses more than half of the free disk space")
        confirm = True
    ram = estimate.peak_ram_bytes
    while ram > 0.5 * available_ram and batch_size > 64:
        batch_size //= 2
        ram = ram_per_batch(batch_size, dim)
    if ram != estimate.peak_ram_bytes:
        warnings.append(f"low memory: batch size reduced to {batch_size}")
        estimate = Estimate(
            estimate.rows_read,
            estimate.rows_stored,
            estimate.disk_bytes,
            ram,
            estimate.seconds,
            estimate.read_units,
        )
    if estimate.seconds > confirm_seconds:
        warnings.append(f"this will take about {human_seconds(estimate.seconds)}")
        confirm = True
    return Preflight(estimate, free_disk, available_ram, batch_size, warnings, stop, confirm)


def machine_resources(path: Path) -> tuple[int, int]:
    """(free disk bytes where `path` will be written, available RAM bytes)."""
    probe = Path(path).resolve()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free, psutil.virtual_memory().available


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    raise AssertionError("unreachable")


def human_seconds(s: float) -> str:
    if s < 60:
        return f"{max(s, 1):.0f} s"
    if s < 3600:
        return f"{s / 60:.0f} min"
    return f"{int(s // 3600)} h {int(s % 3600 // 60)} min"
