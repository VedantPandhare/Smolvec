# Phase 2: Neighbour engine + vector-only checks (plan record)

Owner approved going straight to implementation (2026-12-06). This file records the task breakdown, interfaces and the decisions made while building.

**Goal (SPEC §9 Phase 2):** `NeighbourSet` via block-streamed exact search for all metrics; F2 broken vectors, F3 duplicates (rate + CI, `--full-dedup` banded LSH), F4 hubs (Poisson test), F8 mixed-model heuristic; `smolvec check`; benchmarks to calibrate size modes and time estimates.

**Acceptance:**
- For each metric, exact top-10 matches brute-force numpy 100%.
- Recall of planted problems ≥ 0.95; false positives on clean fixtures ≤ 1%.
- Peak memory stays under `max_block_mb` + snapshot memmap overhead.
- Speed: `within` 200k × 768 < 2 min; `full` 1M × 768, Q = 5,000 < 5 min on a laptop CPU.
- Duplicate-rate estimate on a 1M fixture lies within its CI of the truth.

## Modules

| Module | Responsibility |
|---|---|
| `engine/neighbours.py` | `NeighbourSet`, `exact_search(corpus, queries, k, metric, *, query_rows, valid, max_block_mb, progress)`. Corpus blocks streamed from the memmap, query batches of 1,024, running top-k merge. cosine, dot, l2, l1. Excludes each query's own row and unusable rows |
| `engine/lsh.py` | `near_duplicate_pairs(corpus, valid, threshold)`: 32 bands × 24 random-hyperplane bits, exact cosine verification |
| `checks/base.py` | `Finding` (check, kind, chunk_ids, confidence, evidence, fix), `CheckResult`, `wilson_interval` |
| `checks/broken.py` | F2: NaN/Inf, zero, near-zero, norm outliers (robust z > 6), wrong dimension |
| `checks/duplicates.py` | F3: rate + Wilson CI from cosine neighbours, groups, keeper = smallest id, exact text duplicates, full-pair mode |
| `checks/hubs.py` | F4: Poisson + ratio threshold, topicality split into `bad_hub` / `popular_chunk`, likely causes |
| `checks/mixed_model.py` | F8: `model` metadata field, else two-group geometry test |
| `checks/run.py` | `VectorCheckOptions`, `Checkup`, `auto_queries`, `run_vector_checks` (one search per needed metric, within-mode / incomplete / pseudo-query labels) |
| `cli.py` | `smolvec check SNAPSHOT [--sample-queries N] [--full-dedup] [--max-block-mb] [--json] [--yes]` with pre-flight time estimate |

## Tasks

1. Engine: `exact_search` vs brute force for each metric, NaN rows, self-exclusion, block sizes (+ tests).
2. F2 broken vectors (+ planted NaN/zero/outlier tests, clean = no findings).
3. F3 duplicates and LSH (+ planted pairs per metric, CI coverage, full-dedup recall).
4. F4 hubs (+ planted bad hubs and popular chunks per metric, ≤ 1% flagged on clean fixtures).
5. F8 mixed-model (+ planted second-model block, metadata field, clean = nothing).
6. `run_vector_checks` + `smolvec check` CLI (+ JSON output, pre-flight confirm/decline).
7. Benchmarks (`scripts/bench_neighbours.py`, `docs/benchmarks.md`), `SEARCH_GFLOPS` calibration, slow 1M test.
8. SPEC/README updates, lint, full suite on 3.10–3.12, commit, push.

## Decisions made while building

- **Hub ratio rule.** The Poisson test alone flagged 2.5–5% of chunks on clean high-dimensional fixtures (natural hubness). A chunk must also appear ≥ 10× the average (`hub_ratio`). Added to config and SPEC.
- **Topicality instead of k-means.** k-means collapsed to one cluster on anisotropic cosine data, so bad hubs read as "popular". Topicality compares the retrieving queries' similarity with two baselines (random query pairs, query to own neighbours).
- **Duplicates always by cosine,** whatever the index metric (SPEC fix); a second search runs when the metric isn't cosine.
- **`--sample-queries`** names the query-count option, leaving `--queries` free for the query-log file in a later phase.
- **No faiss or scikit-learn.** numpy matmul + scipy were fast enough to meet the targets.
- **1M duplicate test.** Asserts exact detection on the sample plus a 99.9% interval; see `docs/benchmarks.md`.
