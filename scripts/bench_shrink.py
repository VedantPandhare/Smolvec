"""Benchmark Shrink (Phase 3): exact search + every grid cell + rescoring.

    uv run python scripts/bench_shrink.py --n 200000 --dim 768
    uv run python scripts/bench_shrink.py --n 1000000 --dim 768

Writes a synthetic index to a temp folder (memory-mapped, like a snapshot), runs the full
default grid with 1,000 queries, and prints time per stage, the pre-flight estimate and
peak memory.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smolvec.sampling import pick_queries  # noqa: E402
from smolvec.shrink.grid import default_grid  # noqa: E402
from smolvec.shrink.run import ShrinkOptions, estimate_shrink_seconds, measure  # noqa: E402
from tests.fixtures.large import write_large_index  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--max-block-mb", type=int, default=256)
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "v.npy"
        write_large_index(path, args.n, args.dim)
        corpus = np.load(path, mmap_mode="r")
        q_rows = pick_queries([str(i) for i in range(args.n)], args.queries)
        queries = np.asarray(corpus[q_rows])
        cells = default_grid(args.dim)
        opts = ShrinkOptions(queries=args.queries, max_block_mb=args.max_block_mb)

        proc = psutil.Process()
        base = proc.memory_info().rss
        peak = [base]
        done = threading.Event()

        def watch() -> None:
            while not done.is_set():
                peak[0] = max(peak[0], proc.memory_info().rss)
                time.sleep(0.05)

        stages: dict[str, float] = {}
        last = [time.perf_counter(), ""]

        def progress(stage: str, d: int, total: int) -> None:
            now = time.perf_counter()
            if stage != last[1]:
                last[0], last[1] = now, stage
            stages[stage] = now - last[0]

        threading.Thread(target=watch, daemon=True).start()
        t0 = time.perf_counter()
        measure(
            corpus,
            queries,
            "cosine",
            cells,
            opts,
            renorm=True,
            query_rows=q_rows,
            progress=progress,
        )
        total = time.perf_counter() - t0
        done.set()
        est = estimate_shrink_seconds(args.n, args.dim, args.queries, "files")
        print(f"n={args.n:,} dim={args.dim} queries={args.queries:,} cells={len(cells)}")
        for stage, secs in stages.items():
            print(f"  {stage}: {secs:.1f} s")
        print(f"  total: {total:.1f} s (pre-flight estimate {est:.0f} s)")
        print(f"  peak RSS above baseline: {(peak[0] - base) / 2**20:.0f} MB")
        del corpus, queries  # release the memory map so the temp folder can be removed


if __name__ == "__main__":
    main()
