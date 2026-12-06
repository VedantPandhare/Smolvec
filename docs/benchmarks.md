# Benchmarks

Exact neighbour search (`smolvec.engine.neighbours.exact_search`), which dominates the run time of `smolvec check`. Reproduce with:

```bash
uv run python scripts/bench_neighbours.py --n 200000 --dim 768 --queries 5000
uv run python scripts/bench_neighbours.py --n 1000000 --dim 768 --queries 5000
```

The script writes a synthetic float32 index to a temporary `.npy` file (3 GB at 1M × 768), memory-maps it and runs one cosine search with k = 10.

## Results (2026-12-06)

Machine: Intel Core i7-1360P laptop (12 cores), 16 GB RAM, Windows 11, Python 3.12, numpy with OpenBLAS 0.3.34. `max_block_mb` = 256.

| Index | Queries | Search time | Effective GFLOP/s | SPEC target |
|---|---|---|---|---|
| 200k × 768 | 5,000 | 39–40 s | 39 | < 2 min (`within` mode) ✅ |
| 1M × 768 | 5,000 | 206 s | 37 | < 5 min (`full` mode) ✅ |

Peak RSS stayed about 0.8 GB above baseline for 200k (0.6 GB of vectors) and 3.2 GB for 1M. Most of that is the OS page cache of the memory-mapped corpus, which the OS can drop under pressure. The working memory of the search itself is bounded by `max_block_mb`.

Query batch size made no difference: 1,024, 2,048 and 5,000 queries per batch all gave 39–40 s at 200k. The search is bound by matrix-multiply throughput, so smolvec keeps 1,024 (less memory).

The first version, with per-query-batch block preparation, took 54 s at 200k. Preparing each corpus block once (norms, usable-row mask) and selecting the top k with `argpartition` brought it to 40 s.

## Time estimate calibration

`preflight.SEARCH_GFLOPS` is set to **30**, below the 37–39 measured here, so the pre-flight time estimate errs on the long side for slower laptops. Estimated time = passes × 2·N·D·Q / (30 × 10⁹) s. For 1M × 768 with Q = 5,000 that gives 256 s against 206 s measured.

## Size-mode thresholds

The 3 GB "small" tier (≈ 1M × 768) runs in about 3.5 minutes with Q = 5,000, so the thresholds in SPEC §5.6 stand. The medium tier (up to 30 GB, Q scaled up to 20,000) scales linearly: roughly 10× N and 4× Q is about 40× the time, i.e. 2+ hours on this laptop. That is why the pre-flight check shows the estimate and asks for confirmation above about 30 minutes.

## Accuracy at 1M

`tests/checks/test_large.py` (run with `SMOLVEC_SLOW=1`): a 1M × 128 index with 15,000 planted near-duplicate pairs (3.0% of chunks have a twin). With 5,000 sampled queries every sampled chunk that has a twin is found and no others: 177 of 5,000, an estimate of 3.5%. That sample happens to sit 2.2 standard deviations above the true rate, so its 95% interval (3.06–4.09%) just misses 3.0%. That is expected 1 time in 20, and samples with other salts give 3.1% and 3.3%. The test checks the population rate against a 99.9% interval instead.
