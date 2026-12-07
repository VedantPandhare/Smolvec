# Phase 3: Shrink (plan record)

Owner approved the plan on 2026-12-07.

**Goal (SPEC §9 Phase 3, §5.4 F1):** tell the user how far they can shrink their index (fewer dimensions × float32/float16/int8/binary × rescore oversample) and keep their search results, with a recommended setting and ready-made config files.

**Acceptance (SPEC):**
- Overlap numbers on SciFact match a reference implementation (FAISS, owner decision 2026-12-07).
- Config snippets are valid for each DB: the Qdrant config and pgvector SQL load into real test DBs (CI services; never a user DB).
- Averaged over 5 seeds, full-mode overlap ≤ within-sample overlap + 0.01.

**Owner decisions (2026-12-07):**
- SciFact is embedded with **bge-small-en-v1.5** (384-d) and **nomic-embed-text-v1.5** (768-d, Matryoshka). One-time download ≈ 1 GB (models + CPU torch) on the owner's machine, dev only.
- Reference implementation: **faiss-cpu**, dev dependency only.

## How Shrink works

1. **Queries.** 1,000 sampled chunks (`[sample] shrink_queries`), picked by id hash. They are the first 1,000 of the 5,000 check queries, so `smolvec check` reuses its exact search; `smolvec shrink` runs its own.
2. **Exact answer.** Full-dimension float32 top-10 for each query, with scores (the existing `exact_search`).
3. **Grid.** dims ∈ {full, 1536, 1024, 768, 512, 256, 128} ∩ ≤ full; precision ∈ {float32, float16, int8, binary}. Pinecone sources: float32 rows only, with the rebuild note.
4. **One corpus pass for all cells.** Each corpus block is truncated (and renormalised for cosine or unit-length data), then encoded in every precision. Each cell keeps a running top-80 shortlist (8 × k) by its compressed score.
   - float16, int8 are scored on their decoded float32 values; this ranks exactly like scoring the codes.
   - binary is scored by Hamming distance, computed as a ±1 matrix product (same ranking as popcount, but uses BLAS).
   - int8 is per-dimension scalar, with min/max learned from a 100k-row sample of the corpus (same as FAISS `QT_8bit`).
5. **Oversample from the shortlist.** For int8/binary, oversample o ∈ {1, 2, 4, 8}: take the first o × 10 shortlist entries, rescore with float32 at the same dims, keep top-10. float32/float16 rows have o = 1 only.
6. **Overlap@10** against the exact answer:
   - strict: share of exact top-10 ids recovered;
   - tolerance-aware (used for the recommendation): a returned chunk counts if its exact full-precision score is within ε of the exact 10th score. ε = `overlap_tolerance` (1e-3) for cosine; for dot/l2/l1, ε = 1e-3 × median |exact top-1 score| (a 0.1% relative tolerance).
7. **Cost columns:** bytes per vector, index memory (N × bytes), relative scan cost vs float32 full dims (labelled an estimate), and whether rescoring needs the float32 originals kept on disk.
8. **Pareto set and recommendation:** cheapest memory with tolerance-aware overlap@10 ≥ `target_overlap` (0.95); ties go to lower oversample, then higher precision. If nothing qualifies, recommend the original setting and say so.
9. **Caveats printed:** truncation is only meaningful for Matryoshka-trained models (flag when truncated rows drop sharply); binary on unnormalised l2/dot data may lose more; within mode makes Shrink look optimistic; query source label (pseudo until Phase 4 adds logs and questions).

Cost: about 9 full-dimension scans at Q = 1,000 (≈ 2 scans at Q = 5,000). At 1M × 768 that is about 6 min on this laptop. It goes through the pre-flight time estimate.

## Modules

| Module | Responsibility |
|---|---|
| `shrink/quantize.py` | `truncate(x, dims, renorm)`, `Int8Ranges.fit(sample)`, `encode_float16/int8/binary`, `decode_*` to float32, `bytes_per_vector(dims, precision)` |
| `shrink/grid.py` | `Cell(dims, precision)`, `default_grid(dim, source_type)` |
| `shrink/search.py` | `shortlists(corpus, queries, cells, metric, *, depth=80, valid, max_block_mb, ranges)` → per-cell top-`depth` indices; one pass over the corpus |
| `shrink/overlap.py` | `rescore(...)`, `overlap_strict(...)`, `overlap_tolerant(...)`, `tolerance(metric, exact_scores, tol)` |
| `shrink/recommend.py` | `ShrinkRow` dataclass, `pareto(rows)`, `recommend(rows, target)` |
| `shrink/configs.py` | writers: `qdrant_config(row)` (JSON for the collection's quantization config + search params), `faiss_snippet(row)` (Python), `pgvector_sql(row, table, column)` (`halfvec`/`bit` column, HNSW index, rerank query; int8 has no pgvector type, so it says so), `pinecone_note(row)` |
| `shrink/run.py` | `ShrinkOptions`, `run_shrink(snap, opts, *, exact=None, progress)` → `CheckResult("shrink", ...)` |
| `cli.py` | `smolvec shrink SNAPSHOT [--target-overlap] [--sample-queries N] [--out DIR] [--json] [--yes]`; `smolvec check` runs Shrink too (`--no-shrink` to skip) |

Config files go to `<out>/fixes/compression_config.{qdrant.json,faiss.py,pgvector.sql}` plus `pinecone.md` for Pinecone sources. They carry a header comment: review before running; smolvec never runs them.

## Tasks (test-first; each ends green and committed)

1. **Quantizers.** Tests: float16 round-trip error; int8 ranges from data, clipping outside range; binary ±1 product equals `dims − 2 × Hamming` on packed bits; truncation renormalises only for cosine/unit-length data; bytes per vector.
2. **Shortlist search.** Tests: each cell's shortlist equals brute force on decoded vectors for all four metrics; NaN rows excluded; the query's own row excluded; peak memory stays under `max_block_mb`.
3. **Rescoring and overlap.** Tests: the float32 full cell gives overlap 1.0; planted exact duplicates and ties don't count as losses under tolerance-aware overlap but do under strict; ε rule per metric.
4. **Grid, Pareto, recommendation.** Tests: grid for dims 384, 768 and 3072; Pinecone float32-only rows; Pareto removes dominated rows; target met → cheapest; target unmet → original.
5. **FAISS reference on synthetic data (runs in CI).** Same corpus/queries through `IndexFlat` on float16 data, `IndexScalarQuantizer(QT_8bit)` and `IndexBinaryFlat`. Overlap@10 with oversample 1 matches ours within 0.005 (ties may order differently).
6. **Config writers + validation.**
   - FAISS snippet: executed in a test on a small index.
   - Qdrant: parsed with `qdrant-client` models, then applied to a collection in a `qdrant/qdrant` CI service container (added to CI; skipped locally without it).
   - pgvector SQL: run inside a rolled-back transaction on the test Postgres (pgserver locally, `pgvector/pgvector:pg17` in CI; `halfvec`/`bit` parts CI-only, as now).
   - Before writing each: check current Qdrant quantization / pgvector `halfvec`, `binary_quantize`, FAISS API docs.
7. **`run_shrink` + CLI.** Within-mode and incomplete-snapshot labels; query-source label; pre-flight time estimate; JSON output; reuse of the check's exact search. CliRunner tests: happy path, decline at pre-flight, Pinecone dims-only, files written.
8. **SciFact (manual, local).**
   - `scripts/scifact.py`: downloads BEIR SciFact into `.smolvec/datasets/` (gitignored, CC BY-NC data never committed), embeds corpus and queries with both models (correct prefixes; nomic needs `trust_remote_code`, pinned to a fixed revision), caches `.npy` files.
   - The download goes through a pre-flight-style confirmation (size shown).
   - `sentence-transformers`, CPU `torch` and `einops` go in a separate `bench` dependency group, so CI stays fast; `faiss-cpu` goes in `dev`.
   - Tests (skipped unless the cache exists): overlap matches FAISS on both models; full-mode overlap ≤ within-mode + 0.01 averaged over 5 seeds (within p = 20%).
9. **Benchmarks and docs.** Shrink time at 200k × 768 and 1M × 768 in `docs/benchmarks.md`, plus the SciFact tables (both models, every cell). Update SPEC/README; lint; full suite on 3.10–3.12; commit; push.

## Risks and notes

- nomic's `trust_remote_code` runs code from its model repo on the owner's machine (test-only). Pinned to one revision.
- FAISS binary index ties and our Hamming ties can order differently; comparisons use a 0.005 tolerance and tolerance-aware overlap.
- No user DB is touched. Config validation uses CI/test databases only.

## Decisions made while building

- **Pareto set counts rescoring as a cost.** A setting with the same memory and overlap but more oversampling is dominated. At equal cost the recommendation prefers the setting that keeps more, so it is always on the Pareto set.
- **Faster rescoring.** Each cell gathers only its own candidates, and norms are computed once per batch: 3× faster at 20k × 768.
- **FAISS has no compressed L1 index.** The L1 snippet stores scalar-quantizer codes and decodes them to search.
- **Qdrant config uses `always_ram`** (deprecated in favour of `memory` in new clients, but understood by older servers). A Qdrant service was added to CI to apply the generated config.
- **Embedding time was underestimated.** bge-small took 19 min on the laptop CPU; nomic would take ~2 h at 512 tokens. Owner decision: **nomic at 256 tokens**. `transformers<5` in the `bench` group, because nomic's remote code fails on transformers 5.
- **Within mode is not one-sided** (SciFact, bge-small, 5 seeds): oversampled settings look up to 2 points better than on the full index; dimension cuts and binary without oversampling look 2–3 points worse. Owner decision: a two-sided label ("about 3 points either way"), a **0.03 margin** on the recommendation in within mode, and the acceptance criterion **|full − within| ≤ 0.03** per cell (was "full ≤ within + 0.01").
- **Margin widened to 0.04 after nomic.** On nomic (5 seeds) within mode was off by up to 0.038 (128d dimension cuts, 128d binary ×4), all in cells far below the target; near the target (overlap ≥ 0.9) at most 0.019 on both models. Owner decision: margin **0.04** (within mode recommends only settings keeping ≥ 99%), criterion **|full − within| ≤ 0.04** per cell, label "about 4 points either way".
- **Pseudo-query margin.** On SciFact/nomic, pseudo-queries said binary ×8 keeps 95.9% (recommended); the real SciFact test queries said 92.5%. Owner decision: with pseudo-queries the recommendation also needs target + **0.04**; margins don't stack with within mode. With the margin both models recommend int8 (4× smaller), matching what real queries recommend. Phase 4 drops the margin when real queries are used.
