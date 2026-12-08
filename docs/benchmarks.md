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

# Shrink (Phase 3)

## Speed (2026-12-07)

Same laptop as above. Full default grid for 768 dims (16 cells: 768/512/256/128 dims × float32/float16/int8/binary, oversample 1/2/4/8 from one shortlist), 1,000 queries, `max_block_mb` = 256. Reproduce with `uv run python scripts/bench_shrink.py --n 1000000 --dim 768`.

| Index | Exact search | Compressed search | Rescoring | Total | Pre-flight estimate |
|---|---|---|---|---|---|
| 200k × 768 | 7 s | 112 s | 8 s | 136 s | 169 s |
| 1M × 768 | 42 s | 570 s | 9 s | 633 s | 802 s |

- Time grows linearly with the index. Rescoring stays flat (random reads of candidate rows from the memory-mapped file are cheap next to the scans).
- The compressed search runs at ~23.5 GFLOP/s, below the plain search's 37, because every corpus block is decoded once per cell. `smolvec.shrink.run.SHRINK_GFLOPS` is set to 18, so the estimate errs about 25% on the long side.
- Inside `smolvec check`, the exact search is shared with the checks, so Shrink adds only the compressed search and rescoring.
- Peak RSS: 1.5 GB above baseline at 200k, 3.8 GB at 1M. Most of it is the OS page cache of the memory-mapped corpus (0.6 GB / 3 GB) plus one decoded block per cell.
- The first version of rescoring took 15 s at 20k × 768. Gathering only each cell's own candidates and scaling dot products by precomputed norms cut it to 5 s.

## SciFact (real embeddings)

BEIR SciFact, 5,183 abstracts, 1,109 queries (300 with test relevance judgments). Embedded on the laptop CPU with `scripts/scifact.py`:

| Model | Dims | Max tokens | Embedding time |
|---|---|---|---|
| BAAI/bge-small-en-v1.5 | 384 | 512 | 19 min |
| nomic-ai/nomic-embed-text-v1.5 (Matryoshka) | 768 | 256 (owner decision, to halve the run time) | 82 min (laptop partly on battery) |

Recall@10 against SciFact's relevance judgments, exact float32: bge-small 0.836, nomic 0.831.

### Overlap@10 (tolerance-aware), selected rows

Full tables: `uv run python scripts/scifact_shrink.py`.

| Model | Setting | Size | Pseudo-queries | Real test queries |
|---|---|---|---|---|
| bge-small | 384d float16 | 50% | 1.000 | 1.000 |
| bge-small | 384d int8 | 25% | 1.000 | 1.000 |
| bge-small | 384d binary ×1 | 3.1% | 0.550 | 0.476 |
| bge-small | 384d binary ×8 | 3.1% | 0.937 | 0.878 |
| bge-small | 256d float32 | 67% | 0.806 | 0.760 |
| nomic | 768d float16 | 50% | 1.000 | 1.000 |
| nomic | 768d int8 | 25% | 1.000 | 1.000 |
| nomic | 768d binary ×1 | 3.1% | 0.605 | 0.529 |
| nomic | 768d binary ×8 | 3.1% | **0.959** | **0.925** |
| nomic | 512d float32 | 67% | 0.872 | 0.834 |
| nomic | 256d float32 | 33% | 0.760 | 0.686 |
| nomic | 128d float32 | 17% | 0.639 | 0.545 |

Recommended (cheapest setting meeting the target): **int8, 4× smaller, for both models and both query sources**. Without the pseudo-query margin, pseudo-queries would have recommended nomic binary ×8, which keeps only 92.5% with real queries. Hence the owner decision: with pseudo-queries (and in within mode) the recommendation needs target + 0.04.

Notes:
- Even on the Matryoshka-trained nomic, cutting to 512 dims changes ~13–17% of the top-10. Matryoshka training keeps *quality* high, but not the *same* results; overlap measures the latter.
- Pseudo-queries (documents used as queries) are easier than real questions for every lossy setting, by 4–9 points on dimension cuts and binary.

### Acceptance

- **Matches FAISS** (`tests/shrink/test_scifact.py`): float16, int8 (oversample 1 and 4, with `IndexRefineFlat`) within 0.005 strict and tolerance-aware; binary within 0.02 (Hamming ties break differently). Both models pass. The same comparison runs in CI on synthetic data.
- **Within mode** (20% sample, 5 seeds): not one-sided. Oversampled binary looks up to 3.5 points better than on the full index; dimension cuts and binary without oversampling look 2–4 points worse. Largest error: 0.029 (bge-small), 0.038 (nomic). Near the target (overlap ≥ 0.9) at most 0.019. Criterion |full − within| ≤ 0.04 per cell passes for both models.

## Question writers (Phase 4, 2026-12-07)

`scripts/bench_writers.py`: 200 SciFact chunks that have real test queries. Each writer writes one question per chunk; the question is embedded with bge-small (query prefix) and searched over all 5,183 chunks. hit@10: the chunk is in the top 10. Copied: first-try questions sharing an 8-token span with the chunk (rewritten once; still copied → dropped). Word overlap: share of the question's content words found in the chunk.

| Writer | hit@10 | Copied (1st try) | Dropped | Word overlap | s / question |
|---|---|---|---|---|---|
| Real SciFact test queries | 0.865 | 0.5% | – | 0.52 | – |
| sentence | 0.985 | 100% | – | 1.00 | 0.11 |
| local: Qwen2.5-0.5B-Instruct | 0.942 | 21% | 9 | 0.67 | 4.7 † |
| local: Qwen2.5-1.5B-Instruct (100 chunks) | 1.000 | 17% | 7 | 0.69 | 41.3 † |
| gemini: gemini-3.5-flash-lite | 1.000 | 5% | 7 | 0.74 | 0.77 ‡ |

† Laptop CPU, with the test suite running at the same time (both inflated). 0.5B: 10.8 s on the 200-chunk run, 4.7 s on a 20-chunk re-time; 1.5B: 3 min to load. SmolLM2-1.7B was not run (owner decision: too slow on this CPU at the 1.5B's speed).
‡ 10 chunks per request, 10 requests/min client limit; two 429s, each waited out using the server's retry delay.

- **Every writer is easier than real users.** Generated questions reuse the chunk's rare terms (gene names, drug names), so they find their chunk more often than the real queries do (0.94–1.00 vs 0.865). A chunk its own question misses is a strong signal; a pass does not prove users find it. The report says so.
- **Default local writer: Qwen2.5-0.5B-Instruct** (owner decision 2026-12-07). The 1.5B writes slightly easier questions (hit@10 1.000 vs 0.942) but is ~9x slower: ~6 h for a 500-chunk sample on this laptop. It copies more than Gemini on the first try (21% vs 5%), which the 8-token rule catches. At ~5 s per question a 500-chunk sample takes ~45 min, over `max_local_minutes` (30): smolvec then prefers Gemini when `--allow-remote` is given, otherwise it shows the time and asks.
- `gemini-2.5-flash-lite` is listed by the API but refuses new keys (404); the default is `gemini-3.5-flash-lite`.
- e5-small-v2 prefix check (acceptance): SciFact hit@10 with `query: ` / `passage: ` 0.827, without 0.800.

**Time budget.** With these timings, the local writer samples as many chunks as fit in 15 minutes, with a minimum of 200. On a CPU-only laptop with Qwen 0.5B (about 5 s per question) that is 200 chunks, or about 18 minutes. A GPU machine gets the full 500.

## Install to report (Phase 6)

2026-12-08, laptop CPU, Python 3.12, a fresh venv in a new folder with an empty uv cache:

| Step | Time |
|---|---|
| `uv venv` + `uv pip install smolvec` (from the repo) | 20 s |
| `smolvec demo --yes` (verify, unpack, snapshot 5,253 chunks, all checks with 5,000 queries, Shrink, report) | 23 s |

The demo asset was read from a local copy, because the GitHub release was not published yet. Its 10 MB download comes on top, a few seconds on a normal connection. With pip instead of uv, the install takes longer, roughly a minute. The total stays well under the 5-minute target.
