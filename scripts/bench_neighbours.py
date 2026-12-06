"""Benchmark the exact search used by the vector checks (Phase 2 acceptance).

    uv run python scripts/bench_neighbours.py --n 200000 --dim 768 --queries 5000
    uv run python scripts/bench_neighbours.py --n 1000000 --dim 768 --queries 5000

Writes a synthetic index to a temp folder (memory-mapped, like a snapshot), runs one
cosine search with self-exclusion, and prints wall time, throughput and peak memory.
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

from smolvec.engine.neighbours import exact_search  # noqa: E402
from smolvec.sampling import pick_queries  # noqa: E402
from tests.fixtures.large import write_large_index  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--queries", type=int, default=5000)
    ap.add_argument("--max-block-mb", type=int, default=256)
    ap.add_argument("--metric", default="cosine")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "v.npy"
        t0 = time.perf_counter()
        write_large_index(path, args.n, args.dim)
        gen = time.perf_counter() - t0
        corpus = np.load(path, mmap_mode="r")
        q_rows = pick_queries([str(i) for i in range(args.n)], args.queries)
        queries = np.asarray(corpus[q_rows])

        proc = psutil.Process()
        base = proc.memory_info().rss
        peak = [base]
        done = threading.Event()

        def watch() -> None:
            while not done.is_set():
                peak[0] = max(peak[0], proc.memory_info().rss)
                time.sleep(0.05)

        threading.Thread(target=watch, daemon=True).start()
        t0 = time.perf_counter()
        exact_search(
            corpus, queries, 10, args.metric, query_rows=q_rows, max_block_mb=args.max_block_mb
        )
        elapsed = time.perf_counter() - t0
        done.set()
        del corpus, queries

    flops = 2.0 * args.n * args.dim * args.queries
    print(f"n={args.n:,} dim={args.dim} queries={args.queries:,} metric={args.metric}")
    print(f"  generate: {gen:.1f} s")
    print(f"  search:   {elapsed:.1f} s  ({flops / elapsed / 1e9:.0f} GFLOP/s effective)")
    print(
        f"  peak RSS above baseline: {(peak[0] - base) / 2**20:.0f} MB "
        "(includes OS page cache of the memory-mapped corpus)"
    )


if __name__ == "__main__":
    main()
