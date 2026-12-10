# SmolVec — Design & Build Plan (Revision 2)

> A read-only checkup for vector databases used in RAG. It shows how far you can **shrink** your index without losing retrieval quality, and finds the chunks that are broken, duplicated, stale, crowded out or impossible to retrieve.

- **Owner:** Vedant Pandhare
- **Status:** Revision 2, approved 2026-12-06. Merges the original design, the review fixes (formerly `FIXES.md`) and the second review (size modes, Pinecone budget cap, pre-flight check, hub statistics). All earlier **[decision to confirm]** items are resolved (§13).
- **Name:** SmolVec (package and CLI: `smolvec`). Free on PyPI as of 2026-12-06. Recheck, and search GitHub, before the first release.
- **License:** Apache-2.0.

---

## 1. Why this exists

RAG teams put chunks into a vector DB (Pinecone, Qdrant, Chroma, pgvector, …) and then never look inside it again. Two problems build up without anyone noticing:

1. **They overpay for memory.** Most indexes keep full float32 vectors at full dimension. Matryoshka truncation, float16, int8 and binary quantization can cut memory 2–32×, often with little quality loss. Every guide says to "measure it on your own data with a labeled query set", and almost nobody has one, so people don't compress.
2. **The index quietly rots.** Duplicate chunks, stale chunks whose source changed, orphaned chunks whose source was deleted, "hub" chunks that turn up for every query, chunks that no question can ever retrieve, broken vectors, and vectors from two different embedding models mixed in one index.

### Prior art (checked 2026-12-06): why another tool

Small single-purpose tools exist: `raghealth` (health report + fix queue), `rag-staleness-check` (stale/orphan/duplicate/retrievability for pgvector/Qdrant/Chroma), `vecdiff` (diffs two index snapshots), `retrieval-fairness` (dark matter, hub capture), HubScan by Cisco (security-focused hub detection), `semantic-coverage` (topic gaps).

**What smolvec does that they don't:**
- **Shrink is the headline.** A label-free compression advisor that gives a recommended setting and the config to paste.
- **One pass, many checks.** Every check reads one shared nearest-neighbour computation (§5.1), so adding a check is cheap.
- **Reachability is done properly.** It separates *"nobody asked"* (not a bug) from *"can't be retrieved even when asked"* (a bug) and names the cause.
- **Pinecone is supported**, alongside Qdrant, Chroma and pgvector.
- **Agent-native.** It ships as a CLI, an MCP server and a Claude Code plugin.
- **It fixes as well as diagnoses.** It produces configs, delete/re-embed lists and a hub-dampening re-ranker. It never writes to the user's DB itself.

## 2. Goals, non-goals, anti-goals

**Goals**
- Anyone with a vector DB can run `smolvec check` and get a clear report, with no labels needed.
- The compression recommendation is trustworthy: measured on the user's own vectors, with the method and the query source stated.
- It runs entirely on the user's machine. **Nothing leaves your machine unless you turn on a remote model** (§5.3).
- It costs the project nothing to run or host, at any index size. GitHub, PyPI and the Vercel free tier are enough. All compute, storage and DB reads are the user's own, and the user is always told before anything costs them something (§5.6).

**Non-goals (v1)**
- Building or hosting a vector DB. Writing to the user's DB.
- Evaluating generated answers (RAGAS-style). We stop at retrieval.
- Chunking-strategy optimization that needs re-embedding the whole corpus.
- A hosted SaaS dashboard, paid tiers or usage limits (see §15).

**Anti-goals (failure even if it "works")**
- **False alarms.** For example, flagging rarely asked-about chunks as broken. Every finding states its evidence and how confident it is.
- Any write, delete or update against a production DB.
- Silently spending the user's resources: Pinecone read units, API calls, large disk use, long runs, model downloads. Show estimates and ask first (§5.6).
- Leaking API keys or data. Keys come from env vars only and are never logged or written into reports.

## 3. Users and how they use it

**Primary user:** anyone running RAG on a vector DB, from a solo developer with a local Chroma folder to a team with Pinecone, Qdrant or pgvector in production.

Ways to use it, in build order:
1. **CLI** (`pip install smolvec` / `uvx smolvec`). The real product.
2. **HTML + JSON report.** A self-contained file you can share, plus an optional README badge.
3. **CI gate.** A GitHub Action that fails a pull request if re-indexing drops recall or adds hubs or duplicates.
4. **MCP server** (`smolvec mcp`). Usable from Claude, Cursor or any other MCP client.
5. **Claude Code plugin.** Bundles the MCP server, a `/index-checkup` skill and instructions for reading the report and drafting fixes.
6. **Project website on Vercel** (changed from an HF Spaces demo by the owner, 2026-12-10). It covers what SmolVec is, the docs, the PyPI install, the MCP server and the Claude plugin. The demo itself is `smolvec demo`.

## 4. Feature list

| # | Feature | Needs | Version |
|---|---|---|---|
| F1 | **Shrink**: compression advisor (Matryoshka dims × float32/float16/int8/binary × rescore oversample) | vectors | v1 ⭐ headline |
| F2 | Broken vectors: NaN/Inf, zero-norm, wrong dimension, norm outliers | vectors | v1 |
| F3 | Near-duplicate chunks (cosine ≥ threshold) + exact text duplicates | vectors (+ text) | v1 |
| F4 | Hub chunks, split into good hubs (popular) and bad hubs (show up for unrelated queries) | vectors (+ query log) | v1 |
| F5 | Reachability: unreachable / crowded-out / unused / unknown | vectors (+ embedder, + query log) | v1 |
| F6 | Stale / orphaned / missing chunks against a source manifest | metadata + manifest | v1 |
| F7 | Snapshot diff + CI gate | two snapshots | v1 |
| F8 | Mixed-model detection (two embedding models in one index) | vectors | v1, heuristic, labelled as such |
| F9 | "Is your DB losing results?": the DB's own ANN search vs exact local search | DB query API | v1.1 (costs reads) |
| F10 | Hub-dampening re-ranker (CSLS / mutual-proximity style) the user can drop in | vectors | v1.1 |
| F11 | Cost calculator (monthly savings on Pinecone / Qdrant Cloud) | price table | v1.2 |
| F12 | Model-swap preview (re-embed a sample with a candidate model) | embedder | later |
| F13 | Metadata-filter health | metadata | later |
| F14 | Public "compressibility leaderboard" + research study (§11) | Kaggle T4 | research phase |

## 5. How it works

### 5.1 The core idea: compute once, check many things

Almost every check is a different reading of one structure: **for a set of queries, the exact top-K neighbours among the chunks, with scores.**

```
               ┌─ F1 Shrink: same neighbours after compression?
               ├─ F3 Duplicates: neighbours with cosine ≥ 0.98
 NeighbourSet ─├─ F4 Hubs: k-occurrence counts across queries
 (computed     ├─ F5 Reachability: does a chunk's own question find it?
  once)        ├─ F7 Diff: neighbour overlap between two snapshots
               └─ F9 ANN check: DB's answer vs this exact answer (v1.1)

 Source manifest ─► F6 Stale/orphan (hash comparison, no vectors needed)
 Raw vectors ────► F2 Broken vectors, F8 Mixed-model
```

**Where queries come from**, best first. Every result states which source it used (`query source: log / generated / pseudo`).
1. **Real query log** (`--queries log.jsonl`, with query text or vectors). The only way to measure actual usage.
2. **Generated questions.** For each sampled chunk, a question it should answer, embedded with the index's model **and its query prefix / task type** (§5.3).
3. **Pseudo-queries.** Other chunks' vectors used as queries, excluding the chunk itself. Always available, works from geometry alone. Labelled as an estimate; on asymmetric models (separate query/document modes) the label is `estimate: document vectors used as queries`.

**Sample the queries, search the full corpus.** Searching inside a sample of the corpus gives a fake top-K (duplicate pairs found at rate ≈ p², hubs and crowded-out chunks depend on the whole corpus, Shrink overlap looks too good). So:
- **`full` mode** (default for every source except Pinecone): all vectors are stored in a memory-mapped `vectors.npy`. Queries are sampled (default Q = 5,000).
- **`within` mode** (fallback): the corpus itself is sampled. Used for Pinecone by default, when the size mode says so (§5.6), or when the user declines the cost of a full load. Every affected number is labelled `within-sample estimate (p = X%)`, and the report states the bias direction for each check: duplicates undercounted (≈ p²), Shrink off by about ±4 points either way (measured on SciFact with two models; the recommendation then needs target + 0.04), hubs/crowded-out unreliable.

**Exact search:** stream the corpus in blocks and keep a running top-K per query (merge per block with `argpartition`). Both queries and corpus are batched, so the score matrix stays under `max_block_mb` (default 256 MB, e.g. 1,024 queries × 64k rows). Scoring follows the index's metric (§5.2): cosine → normalize then inner product; dot → raw inner product; l2 → Euclidean; l1 → Manhattan. FAISS (`IndexFlatIP` / `IndexFlatL2`) is used where it fits; numpy otherwise.

### 5.2 Snapshot (the internal data format)

Every adapter produces a **Snapshot**. All analysis runs on snapshots, never on the live DB, apart from F9.

```
.smolvec/snapshots/<name>/
  meta.json        # source type, collection, metric, dims, count, mode (full/within) + p, sampling salt,
                   # created_at, smolvec version, embedding model if known,
                   # complete (false if a read budget stopped it early) + note
  ids.parquet      # chunk id, row index
  vectors.npy      # float32 [N, D], RAW (never normalized on disk), memory-mapped
  metadata.parquet # payload / metadata: one JSON object per row (keys differ between records)
  text.parquet     # optional chunk text (if stored in DB or provided)
```

**Metric** (read at snapshot time, stored in `meta.json`):
- Qdrant: collection `distance` (Cosine / Dot / Euclid / Manhattan).
- Pinecone: index `metric`.
- Chroma: `configuration.hnsw.space` or legacy `hnsw:space` metadata; **default `l2`** when unset.
- pgvector: index opclass (`vector_l2_ops` / `vector_ip_ops` / `vector_cosine_ops` / `vector_l1_ops`, and `halfvec_*` equivalents); ask the user if there is no index.
- Files: required config field.
- Unsupported metrics stop with a clear error.

**Deterministic sampling by id hash.** A chunk is selected if `xxhash64(salt + id) mod 2^32 < p · 2^32`, with salt `"chunk:"` for corpus sampling and `"query:"` for query sampling. The same id always gives the same decision across snapshots and runs, so diffs compare like with like. When ids don't match between snapshots (re-chunked index), chunks are matched by `sha256(normalized_text)` if text is available. The report states which matching was used and the match rate.

Snapshots contain the user's data. `.smolvec/` goes in `.gitignore` by default, and the docs warn about this.

### 5.3 Embedders and question writers (pluggable)

The own-question test (F5) and query-log embedding only work with **the same model that built the index**, used the same way. A different model's vectors live in a different space.

`Embedder` interface: `embed_queries(texts) -> np.ndarray`, `embed_documents(texts) -> np.ndarray`
- `st:<model>`: sentence-transformers, local CPU. Default for open-model indexes.
- `gemini:gemini-embedding-001`: Gemini API with `GEMINI_API_KEY`. 3072-d, Matryoshka (`output_dimensionality`). Use only if the index was built with Gemini embeddings, at the same `output_dimensionality`.
- `openai:<model>`, `cohere:<model>`: optional extras, added later on demand.
- `none`: skip text-based checks. Reachability then reports "unchecked".

**Query/document prefixes and task types.** Config: `query_prefix`, `document_prefix`, `query_task_type`, `document_task_type`, `document_template`, plus presets (verify each against the model card when implemented):

| Model family | Query | Document |
|---|---|---|
| e5 (`intfloat/e5-*`) | `query: ` | `passage: ` |
| bge v1.5 (en) | `Represent this sentence for searching relevant passages: ` | (none) |
| nomic-embed-text | `search_query: ` | `search_document: ` |
| gemini-embedding-001 | `task_type=RETRIEVAL_QUERY` | `task_type=RETRIEVAL_DOCUMENT` |
| sentence-transformers models with `prompts` in config | the model's own `query` prompt | its `document` prompt |

Unknown models: no prefix, with a warning asking the user to set one.

**Embedder verification gate.** Before any text-based check, re-embed 20 stored chunks (chosen by id hash) with the document settings and compare with the stored vectors. **Pass:** median cosine ≥ 0.99.
- **On failure, only text-based checks are skipped** (F5 own-question, query-log embedding). They are marked `skipped: embedder failed verification` with the likely causes: wrong model; wrong dimension setting; the pipeline embedded a template (suggest `document_template = "{title}\n{text}"`); stored vectors already quantized. All vector-only checks still run. Exit code 2 only if the user asked for text-based checks alone.
- `--trust-embedder` overrides the gate for known-quantized stores; text-based numbers are then labelled `embedder unverified`.
- No stored text: text-based checks are labelled `unverified`.

`QuestionWriter` interface: `write(chunk_text) -> str`. Resolution order:
1. real query log;
2. `local:<small instruct model>`: default when installed. **The specific model is chosen in Phase 4** by benchmarking 2–3 candidates on SciFact for speed and question quality;
3. `gemini:<flash model>`: only with `--allow-remote`;
4. `sentence`: always-free fallback. Its reachability results are labelled **`optimistic lower bound`** everywhere, with a note naming the better writer.

Built in Phase 4 (2026-12-07): a query log is the query source for hubs and Shrink and gives the *unused* label; it does not replace own questions, so F5 still uses the writer chain local → Gemini → sentence. A writer that fails to load, or whose daily quota runs out part-way, hands the remaining chunks to the next one, and the report says how many questions each writer wrote. The local writer is skipped in favour of Gemini when its pre-flight estimate exceeds `[questions] max_local_minutes` (30) and `--allow-remote` is given. Gemini gets 10 chunks per request (JSON array out), a client-side limit of `requests_per_minute` (10), the server's `retryDelay` on 429, exponential backoff on 5xx, and stops at once on a daily-quota error. `[embedder] kind = "auto"` uses the model the snapshot recorded, else `none`, so nothing is downloaded unless asked for.

LLM writer instruction: "Write the question a user would type to find this information, without reusing distinctive phrases from the text." Reject a question that shares a ≥ 8-token span with the chunk and regenerate once. Cache by `(writer, model, chunk content hash)`.

**Remote models.** Any remote embedder or question writer needs `--allow-remote` or an interactive yes. A one-time warning before the first call says that text will be sent to the provider, and that on **free tiers** the provider may use it to improve its products and human reviewers may read it.

### 5.4 Check definitions

**F1 Shrink.** Grid:
- dims ∈ {full, 1536, 1024, 768, 512, 256, 128} ∩ ≤ full;
- precision ∈ {float32, float16, int8 (per-dim scalar, min/max ranges from up to 100k rows, same scheme as FAISS `QT_8bit`), binary (sign bit)};
- rescore oversample ∈ {1, 2, 4, 8}, for int8/binary, rescored with float32 on the shortlist.

After Matryoshka truncation, renormalize for `cosine` indexes (or when the originals are unit-length); for `dot`/`l2`, measure as-is. Binary codes approximate angle, so for `l2`/`dot` on unnormalized data the report notes that binary may lose more, and the grid still measures it.

Speed: Shrink uses its own query sample (default 1,000; the first 1,000 of the check's query sample, so `smolvec check` reuses its exact search). One pass over the corpus builds a top-(8k) shortlist for every (dims, precision) cell; oversample 1/2/4/8 are derived from it. Queries stay float32 for float16/int8 (asymmetric, as FAISS and Qdrant scalar quantization do) and are binarised for binary (score = ±1 product = dims − 2 × Hamming).

For each setting:
- **overlap@k vs exact full-precision results**, strict and **tolerance-aware**: a compressed result counts as a hit if its full-precision score is within ε of the exact k-th score (ε = `overlap_tolerance` = 1e-3 for cosine; for other metrics 1e-3 × the median |top-1 score|). This stops identical chunks and near-ties from counting as losses. The recommendation uses tolerance-aware overlap.
- **Own-question hit rate**, if questions are available.
- Memory (vectors only), relative size (also the rough relative scan cost), and the disk needed to keep float32 originals for rescoring.

Output: the Pareto set (memory, oversample and overlap; the chart comes with the report in Phase 6), a **recommended setting** (cheapest with tolerance-aware overlap@10 ≥ 0.95 by default, configurable; ties go to lower oversample, then more overlap; with pseudo-queries or in within mode the setting must reach target + 0.04, not stacked: on SciFact/nomic pseudo-queries overstated binary ×8 by ~3 points vs real queries) with its query source and a 95% interval, and config files for FAISS (always), Qdrant (`float16` datatype / quantization config + search params), pgvector (`halfvec` / `bit` expression indexes + a prepared search; pgvector has no int8 type, so int8 maps to `halfvec`) and Pinecone (a note). FAISS has no compressed L1 index, so the L1 snippet stores codes and decodes them to search.

**Pinecone honesty:** storage precision isn't user-configurable on Pinecone. The only saving is fewer dimensions, which needs a Matryoshka-capable model and a **rebuild** of the index. For Pinecone sources, show only the dimension rows and say this plainly.

**Caveat to print:** truncating dimensions is only meaningful for Matryoshka-trained models. The grid *measures* the loss either way, and the report says when truncation looks harmful.

**F2 Broken vectors.** On raw vectors: NaN/Inf, zero or near-zero norm, wrong dimension (hard error), norm z-score outliers using median/MAD.

**F3 Duplicates.** Always measured by **cosine**, whatever the index metric.
- `full` mode reports the **duplicate rate**: the share of sampled query chunks with a near-twin (cosine ≥ 0.98) anywhere in the corpus, with a binomial confidence interval. Plus the duplicate groups found for those chunks.
- The **full list** of duplicate groups is opt-in with `--full-dedup`: banded LSH on random-hyperplane sign codes (32 bands × 24 bits; a pair is a candidate if any band matches), then exact cosine verification, grouped as connected components.
- Exact text duplicates via normalized-text hash, when text is available.
- Output: duplicate groups, with a suggested keeper and a delete list.

**F4 Hubs.**
- k-occurrence `N_k(x)`: how many query top-k lists include chunk x.
- **Statistical test, not a z-score.** With Q queries over N chunks, a chunk's expected count by chance is λ = Q·k/N, often far below 1 on large indexes (median and MAD are then 0). Flag a chunk when its count is significant under Poisson(λ) (p < 1e-4 after Bonferroni correction over N) **and** N_k ≥ max(5, 10·λ). The ratio rule was added in Phase 2: high-dimensional data always has some natural hubness, and the Poisson test alone flagged 2.5–5% of clean fixtures. Report the skewness of the N_k distribution as context.
- Sensitivity: a hub appearing in a fraction f of top-k lists is expected Q·f times, so strong hubs are found at any N. For large N the default Q is raised (§5.6) to keep weak hubs detectable; the report states the smallest detectable f.
- **Good vs bad hub:** look at how spread out the queries are that retrieve a hub. Tight (one topic) → popular chunk (good). Spread across topics → bad hub. Measured as **topicality** = (mean pairwise cosine of the retrieving queries − mean cosine of random query pairs) / (mean cosine of a query and its own top-k − random). Below 0.5 → bad hub. (Phase 2 replaced the k-means variant: k-means collapsed to one cluster on anisotropic cosine data.)
- Name likely causes: boilerplate text, very short or very long chunk, near the global centroid.

**F5 Reachability.** Uses its own sample (default 500 chunks; configurable). With a local LLM question writer the sample is as many chunks as fit in `[questions] local_budget_minutes` (default 15), but at least `local_min_chunks` (default 200); the report says so. Each sampled chunk gets one label:

| Label | Rule | Bug? |
|---|---|---|
| Unreachable | own question doesn't return it within top-K_max (50) | yes |
| Crowded out | found in top-K_max but not top-k; record which chunk(s) beat it | yes, and name the culprit |
| Unused | passes own-question test, but zero hits in the real query log | no, it's a content insight |
| Unknown | no query log provided | "usage unknown" |

Without an embedder, fall back to geometry-only antihub signals, labelled **estimates**. In `full` mode when λ = Q·k/N < 1, antihubs can't be distinguished from chance; the report says "not measurable at this sample size" instead of guessing.

Likely-cause tags (v1): hub, duplicate, too long or mixed topic, boilerplate, language/model mismatch (script detection vs model), top-k or filter configuration. ("ANN miss" is added with F9 in v1.1.)

**F6 Stale / orphan / missing.** The user provides:
- a **manifest**: `source_id → content_hash`, built by `smolvec manifest ./docs`, or from JSON/CSV;
- a **field mapping** (in config): which metadata field holds the source id, and optionally the content hash.

Then: **Orphan:** the chunk's source isn't in the manifest. **Stale:** the hash differs. **Missing:** the source is in the manifest but has no chunks.

**F7 Diff + gate.** For snapshots A and B (matched by id, or by content hash when re-chunked; §5.2), report:
- added, removed and changed ids, and the match method + rate;
- the neighbour-overlap distribution for shared chunks (tolerance-aware);
- changes in hub/duplicate/unreachable counts;
- own-question hit-rate change, if available.

`--gate` exits non-zero on configured thresholds, for example `--max-hit-drop 0.02` or `--max-new-hubs 10`.

Built in Phase 5 (2026-12-07): `[gate]` limits `max_hit_drop` 0.02, `min_overlap` 0.90 (mean tolerance-aware top-10 overlap of shared chunks), `max_new_hubs` 10, `max_new_duplicates` 0.01, `max_new_broken` 0; flags override them. A limit that can't be measured (no embedder, model changed) shows `not measured` and passes unless `--strict`. Without `content_hash_field`, F6 reports stale as `unknown`. Source ids are matched exactly, then normalised, then by unique path suffix (medium confidence); below 50% matched, F6 stops and explains. In within mode F6 doesn't report missing sources.

When the embedding model changed between A and B, vector-to-vector comparison is meaningless. Compare neighbour sets and own-question hit rates instead.

**F8 Mixed-model (heuristic).** Reported as "possible", with the evidence. Signals, strongest first:
- a `model` metadata field with more than one value (reported directly);
- two groups (2-means on mean-centered vectors with restarts, plus a split by similarity to the mean direction) whose cross-group similarity is below 0.3 × within-group similarity, while within-group similarity is above 0.05;
- bimodal norm distribution (weak: most models output unit-length vectors).

**F9 ANN check (v1.1).**
- Send Q sample queries to the DB's search API and compare with exact top-k: recall@k of the DB.
- Goes through the pre-flight check and the Pinecone budget cap (§5.6).

### 5.5 The report

- `report.html`: self-contained (inline CSS/JS, no CDN needed). Sections:
  - summary score card, including mode (full/within), sample sizes and query source;
  - Shrink chart and recommended setting;
  - one tab per check;
  - for each finding: evidence, confidence, suggested fix, affected chunk ids (with text preview if available).
- `report.json`: the same content, machine-readable, with a stable versioned schema. This is what the MCP tools and CI read.
- `fixes/`: `delete_ids.txt`, `reembed_ids.txt`, `compression_config.{qdrant.json,faiss.py,pgvector.sql}`. Scripts and plans the user runs themselves. smolvec never runs them. The id lists hold high-confidence findings only (owner decision 2026-12-08): delete = orphan chunks + extra copies of exact-text duplicates (one kept); re-embed = NaN/Inf/zero vectors + stale chunks. Near-duplicates, hubs, norm outliers and mixed-model findings stay advice in the report. Files from an earlier run in the same folder are removed first.
- Each check gets a status: *ok*, *needs attention* (a non-informational finding, or a geometry reachability estimate with far more never-retrieved chunks than chance), or *not measured* (skipped/stopped/not measurable). No overall score (owner decision 2026-12-08).
- Chunk text: findings carry previews (first 200 characters, up to 5 chunks each) unless `--no-text`; the page says when it contains text (owner decision 2026-12-08).

**Report labels**

| Label | When |
|---|---|
| `within-sample estimate (p = X%)` | `within` mode |
| `optimistic lower bound` | sentence question writer |
| `embedder unverified` | `--trust-embedder` or no stored text |
| `skipped: embedder failed verification` | verification gate failed |
| `estimate: document vectors used as queries` | pseudo-queries on asymmetric models |
| `query source: log / generated / pseudo` | every Shrink and hub result |
| `not measurable at this sample size` | antihubs when λ < 1 |

### 5.6 Size modes, pre-flight check and budget cap

**Size modes.** At snapshot time smolvec measures the index (N chunks × D dims → vector volume = N·D·4 bytes) and picks a mode. Thresholds are in vector volume, so larger vectors move up a tier sooner. Initial values (calibrated in Phase 2 benchmarks):

| Tier | Vector volume (≈ chunks at 768-d) | Default | Notes |
|---|---|---|---|
| Small | ≤ 3 GB (≤ ~1M) | `full`, Q = 5,000 | minutes |
| Medium | 3–30 GB (~1M–10M) | `full`, Q scaled up to 20,000 | ~10–60 min; estimate shown, confirm |
| Large | > 30 GB (> ~10M) | `within` | `full` only with `--mode full`, after the pre-flight check |
| Pinecone (any size) | — | `within` | `full` allowed if within the budget cap |

**Pre-flight check.** Before every snapshot and checkup, estimate and compare with the machine:

| Resource | Check | Action |
|---|---|---|
| Disk | snapshot size vs free disk | warn above 50% of free space; **stop** if it won't fit |
| RAM | peak memory vs available | warn, and shrink batch sizes automatically |
| Time | estimated run time | show; confirm above ~30 min |
| Pinecone reads | read units (`list` + `fetch`) vs `max_read_units` | confirm; switch to `within` mode or stop if over the cap |
| Remote API calls | number of calls, rough cost, free-tier limits | confirm (`--allow-remote`) |
| Downloads | model size | confirm |

`--yes` skips the questions (CI, scripts). Hard stops (not enough disk, over the Pinecone cap) still apply.

**Pinecone budget cap.** `max_read_units` in config (default 200,000). Estimates include `list` and `fetch` calls. If the estimate exceeds the cap, smolvec offers `within` mode at a `p` that fits, or stops. It never exceeds the cap mid-run: reads are counted, and the run stops cleanly at the cap with partial results labelled. Verify current Pinecone read-unit pricing and limits when building the estimator.

## 6. Architecture & tech stack

### Approaches considered
| Approach | Pros | Cons |
|---|---|---|
| **A. Python + numpy/FAISS core** (chosen) | Every DB has a Python client; FAISS is fast on CPU; fastest to build; easy MCP (Python SDK) | Slower than native for huge indexes (handled by size modes, sampling and memmap) |
| B. Rust core + Python bindings | Fastest; single binary | Weeks slower to build; DB clients are weaker in Rust |
| C. Browser-first (JS/WASM) | Total privacy, zero install | ~100–200k vector ceiling; can't reach DBs directly; duplicates the work |

**Choice:** A. Revisit Rust only if profiling shows a real bottleneck. The HF demo uses the same Python core inside a Gradio app.

### Stack
- Python ≥ 3.10, managed with **uv**.
- Core: `numpy` (exact block search; `faiss-cpu` only if profiling demands it), `pyarrow`, `scipy` (stats, k-means, sparse graphs), `xxhash`, `psutil` (pre-flight).
- CLI: `typer` + `rich`. Config: `smolvec.toml`, read with `tomllib` (`tomli` on 3.10), validated by `pydantic`.
- Report: `jinja2` template plus a small inline chart lib (Plotly bundled inline, or hand-rolled SVG). Must work offline.
- Adapters (optional extras): `qdrant-client`, `chromadb`, `psycopg[binary]` + `pgvector`, `pinecone`, later `weaviate-client`.
- Embedders (extras): `sentence-transformers`, `google-genai`.
- MCP: the official `mcp` Python SDK (FastMCP), stdio transport.
- Tests: `pytest`, `hypothesis` for metric invariants. Lint and format: `ruff`. Types: `mypy` (lenient at first).
- Extras layout: `pip install smolvec[qdrant,pinecone,gemini]`, `smolvec[all]`.

### Package layout
```
smolvec/
  pyproject.toml
  src/smolvec/
    cli.py                # typer app
    config.py             # pydantic config + toml loading
    snapshot.py           # Snapshot read/write, id-hash sampling
    preflight.py          # size modes, resource estimates, confirmations, budget cap
    adapters/
      base.py             # SourceAdapter protocol: metric(), count(), iter_records(batch) -> (ids, vectors, metadata, text?)
      files.py            # .npy/.parquet/.jsonl import
      chroma.py qdrant.py pgvector.py pinecone.py   # weaviate.py later
    embedders/  base.py presets.py st.py gemini.py verify.py
    questions/  base.py sentence.py local.py gemini.py
    engine/
      neighbours.py       # NeighbourSet: exact top-K, block-streamed, metric-aware, memmap
      compress.py         # quantizers + Matryoshka truncation + rescoring
      lsh.py              # banded LSH for --full-dedup
    checks/
      broken.py duplicates.py hubs.py reachability.py staleness.py
      shrink.py diff.py mixed_model.py ann_check.py
    report/  build.py  templates/report.html.j2  schema.py
    fixes/   writers.py
    mcp_server.py
  tests/
    fixtures/  synthetic.py   # generators with KNOWN planted problems
  plugin/                     # Claude Code plugin (see §8)
  action/                     # GitHub Action (composite)
  action/                     # GitHub Action: smolvec diff --gate
  docs/
```

### Adapter notes (read-only, all of them)
| DB | How to read every record | Notes |
|---|---|---|
| Chroma | `collection.get(include=["embeddings","metadatas","documents"], limit, offset)` | local or server; metric from configuration (default l2) |
| Qdrant | `scroll(with_vectors=True, with_payload=True)` | named vectors: user picks one; metric from collection |
| pgvector | `SELECT` in a **read-only transaction** (psycopg `read_only`), server-side cursor | connection string only from `DATABASE_URL`; user gives table, id, vector and text columns; metric from index opclass; NULL vectors become NaN rows (reported by F2) |
| Pinecone | `list_paginated` IDs per namespace (1 RU / 100 ids), apply id-hash rule, then `fetch` selected IDs in batches of ≤ 1,000 (1 RU / 10 records) | `list` works on **serverless indexes only**; pod-based users export via file. Both `list` and `fetch` cost read units: pre-flight + budget cap. Default `within` mode |
| Weaviate (v1.1) | `collection.iterator(include_vector=True)` | named vectors supported |
| Files | `.npy` + `.parquet`/`.jsonl` | the escape hatch for any other DB; metric required |

Credentials come only from env vars or the user's existing client config. Never accept keys as CLI flags (they'd end up in shell history), never print them, never put them in reports or snapshots.

## 7. CLI design

```
smolvec init                           # writes smolvec.toml template + .gitignore entry
smolvec snapshot --source qdrant --collection docs [--mode auto|full|within] [--name prod-2026-12] [--yes]
smolvec manifest ./docs --out manifest.json
smolvec check <snapshot> [--sample-queries N] [--queries log.jsonl] [--embedder st:BAAI/bge-small-en-v1.5|gemini:gemini-embedding-001|none]
                           [--questions auto|local:<model>|gemini:<model>|sentence] [--allow-remote]
                           [--trust-embedder] [--text-only] [--full-dedup] [--no-shrink] [--manifest manifest.json] [--out report/]
                           [--no-text] [--open] [--json FILE] [--yes]
smolvec shrink <snapshot> [--target-overlap 0.95] [--sample-queries N] [--out DIR] [--json FILE] [--open]   # F1 only
smolvec report <report.json> [--no-text] [--out DIR] [--open]   # re-render, e.g. a copy without chunk text
smolvec demo [--yes] [--no-open]       # download the demo dataset (10 MB, sha256-checked), check it, open the report
smolvec diff <snapA> <snapB> [--gate --strict --max-hit-drop 0.02 --max-new-hubs 10 --markdown pr.md --embedder ...]
smolvec ann-check --source ... (v1.1)  # asks before spending reads
smolvec mcp                            # start MCP server (stdio)
```

Exit codes: 0 = ok, 1 = findings above gate threshold, 2 = usage/config error (or text-only checks requested and embedder verification failed), 3 = source connection error, 4 = pre-flight hard stop (disk, budget cap).

**Example `smolvec.toml`:**
```toml
[source]
type = "qdrant"                 # chroma | qdrant | pgvector | pinecone | files
url = "http://localhost:6333"   # secrets come from env: QDRANT_API_KEY, PINECONE_API_KEY, DATABASE_URL, GEMINI_API_KEY
collection = "docs"
vector_name = ""                # for named vectors
vector_field = "embedding"      # pgvector vector column; collection = table name
namespace = ""                  # Pinecone namespace; collection = index name
id_field = ""                   # payload field / column holding the chunk id (default: DB id)
metric = ""                     # auto-detected; required for type = "files": cosine | dot | l2 | l1
text_field = "text"             # where chunk text lives, if stored
source_id_field = "source"      # for staleness checks
content_hash_field = ""         # optional

[sample]
mode = "auto"                   # auto (size modes, §5.6) | full | within
queries = 5000                  # auto-scaled for medium indexes
shrink_queries = 1000
reachability_chunks = 500
chunks = 200000                 # within mode only
max_block_mb = 256

[pinecone]
max_read_units = 200000

[embedder]
kind = "st:BAAI/bge-small-en-v1.5"   # or "gemini:gemini-embedding-001" or "none"
preset = "auto"                      # auto | e5 | bge | nomic | gemini | none
query_prefix = ""
document_prefix = ""
document_template = "{text}"
output_dimensionality = 0            # Gemini only; must match the index
verify = true

[questions]
kind = "auto"                        # auto | local:<model> | gemini:<model> | sentence
allow_remote = false

[thresholds]
duplicate_cosine = 0.98
hub_p_value = 1e-4
hub_min_count = 5
hub_ratio = 10.0                     # N_k must also be ≥ ratio × expected
target_overlap = 0.95
overlap_tolerance = 0.001
embedder_verify_cosine = 0.99
```

**Query log format (`--queries`)**, one JSON per line:
`{"query": "how do I reset my password", "vector": [optional floats], "retrieved_ids": [optional]}`

## 8. MCP server & Claude Code plugin

**MCP tools** (all read-only; long operations report progress; anything costly returns the pre-flight estimate first and needs `confirm=true`):
- `list_snapshots()`
- `take_snapshot(source, collection, mode)`
- `run_checkup(snapshot, options)` → summary + path to the report.
- `recommend_compression(snapshot, target_overlap)`
- `diff_snapshots(a, b)`
- `explain_chunk(snapshot, chunk_id)`: every finding about one chunk, its neighbours and the likely causes.
- `get_findings(snapshot, check, limit)`

**Claude Code plugin** (in `plugin/`, current documented layout):
```
plugin/
  .claude-plugin/plugin.json   # manifest — only this file goes in .claude-plugin/
  .mcp.json                    # runs: uvx smolvec mcp
  skills/
    index-checkup/SKILL.md     # /index-checkup: run snapshot+check, read report.json, explain top issues, draft fixes
    shrink/SKILL.md            # /shrink: compression recommendation + config for the user's DB
```
The repo can also serve as a plugin marketplace. Follow the current Claude Code plugin docs when building, and validate with `claude plugin validate`.

Skill rules: never run a write or delete against the DB. Present fix scripts for the user to run. Always state the mode, sample sizes and confidence.

## 9. Build plan (phases with acceptance criteria)

Each phase ends with tests passing and a commit. Build test fixtures *with planted problems* first, so each check is proven to find what it should. Timings below are part-time estimates.

**Phase 0: Setup (½–1 day)**
- uv project, ruff, pytest, GitHub Actions CI (lint + tests on 3.10–3.12), Apache-2.0 license, README stub, `.gitignore` with `.smolvec/`.
- `tests/fixtures/synthetic.py`: deterministic generators for indexes with known duplicates, hubs, unreachable chunks, NaN/zero vectors, a mixed-model block, and stale/orphan cases, for each metric.
- Real sample dataset: BEIR **SciFact** corpus embedded with `BAAI/bge-small-en-v1.5`. Made on Kaggle/Colab, stored as a release asset (not in git).
- ✅ CI green; the fixture generator is deterministic for a given seed.

**Phase 1a: Snapshot + first adapters (2 days)**
- Snapshot format (raw vectors, metric, mode), id-hash sampling, memmap. Adapters: files, Chroma, Qdrant. Size-mode detection and pre-flight check (disk, RAM, time).
- ✅ The same fixture loaded via each adapter gives an identical snapshot, including metric. Snapshotting twice gives identical sampled id sets. Chroma default collections read as `l2`. Pre-flight stops when disk is insufficient.

**Phase 1b: pgvector + Pinecone adapters (2 days; may run in parallel with Phases 2–4, must finish before Phase 5)**
- pgvector (read-only, opclass metric detection); Pinecone (list → hash → fetch, read-unit estimate, budget cap).
- Integration tests: Qdrant and pgvector via docker-compose in CI; Pinecone mocked in CI plus one manual test on the free Starter plan.
- ✅ pgvector runs read-only (a test proves writes fail). Pinecone never exceeds `max_read_units` (mock counts calls).
- Manual Pinecone test, 2026-12-09 (Starter plan, serverless AWS us-east-1, SDK 10.3, legacy vector index, 2,198 synthetic vectors at 384 dims):
  - Snapshots in auto (within, p = 100%) and full mode matched the uploaded vectors and texts exactly. The estimate was ~245 read units.
  - `check` found the planted duplicates, hubs and second-model block.
  - With `max_read_units = 100` the sample was lowered to fit (p = 31%, 677 chunks), in both full and auto mode.
- Pinecone now also has document indexes: indexes created with a schema, the console default. They accept only the documents API, so smolvec refuses them at open with a clear message. Vector indexes report only the reserved schema fields `_values` and `_sparse_values`. Document index support is deferred to v3 (owner, 2026-12-09).

**Phase 2: Neighbour engine + vector-only checks (4 days)**
- `NeighbourSet`: block-streamed exact search, query × corpus batching under `max_block_mb`, all metrics. F2 broken, F3 duplicates (rate + CI; `--full-dedup` banded LSH), F4 hubs (Poisson test), F8 mixed-model.
- Benchmarks to calibrate size-mode thresholds and time estimates.
- ✅ For each metric, exact top-10 matches brute-force numpy 100%. Recall of planted problems ≥ 0.95, false positives on clean fixtures ≤ 1%. Peak memory stays under `max_block_mb` + snapshot memmap overhead. Speed targets: `within` mode 200k × 768 in < 2 min; `full` mode 1M × 768 with Q = 5,000 in < 5 min on a laptop CPU. Duplicate-rate estimate on a 1M fixture lies within its CI of the truth. Results: `docs/benchmarks.md` (200k × 768 in 40 s, 1M × 768 in 206 s).

**Phase 3: Shrink (3 days)**
- Quantizers (float16, int8 per-dim, binary sign + Hamming), Matryoshka truncation + renormalization, shortlist reuse for oversampling, tolerance-aware overlap, Pareto chart, recommended setting, config writers, Pinecone dimension-only view.
- ✅ Overlap numbers on SciFact match a reference implementation. Config snippets are valid for each DB (load the Qdrant config and pgvector SQL in the CI service DBs). Averaged over 5 seeds, |full-mode − within-sample overlap| ≤ 0.04 per cell (revised 2026-12-07: the original "full ≤ within + 0.01" assumed within mode is always optimistic; on SciFact, dimension cuts and un-oversampled binary are 2–4 points pessimistic in within mode, oversampled binary up to 3.5 points optimistic).

**Phase 4: Text-aware checks (4 days)**
- Embedders with presets and verification gate; question writers (sentence, local — model chosen here by benchmark, Gemini with `--allow-remote`); F5 reachability with four labels and cause tags; query-log input.
- ✅ Planted unreachable and crowded-out chunks labelled correctly (CI uses a stub writer with fixed questions; real LLM comparison runs nightly/manually). Correct model passes verification; wrong model and template mismatch are caught, and vector-only checks still run. For e5 on SciFact, hit rate with prefix > without. Everything works offline with `--embedder none`.

**Phase 5: Staleness + diff + gate (2 days)**
- `smolvec manifest`, F6, F7 (id and content-hash matching), `--gate` exit codes.
- ✅ Planted stale/orphan/missing cases found. Diff of identical snapshots shows zero changes. Content-hash matching recovers ≥ 99% of re-chunked pairs. The gate fails on a planted regression.

**Phase 6: Report (3 days)**
- HTML (offline, self-contained) + JSON schema v1 + `fixes/` outputs + all report labels (§5.5). README with screenshots and a 60-second quickstart.
- ✅ Report opens offline. The JSON validates against its schema. A new user can go from install to report in under 5 minutes on the sample dataset.
- Built 2026-12-08: Jinja2 template, inline CSS, CSS-only tabs (no JavaScript), Shrink chart as inline SVG; `report.json` schema v1 in `src/smolvec/report/schema_v1.json`. Sample dataset: SciFact + bge-small with planted problems, published as the release asset `demo-data-v1` (docs/demo-data.md); `smolvec demo` runs it. Fresh venv on the laptop CPU, cold cache: install 20 s + demo 23 s (with a local copy of the asset; the 10 MB download comes on top).

**Phase 7: MCP + Claude Code plugin (2 days)**
- FastMCP server exposing the §8 tools. Plugin folder plus marketplace entry.
- ✅ Works from Claude Code: "check my Chroma collection X" produces a summary and fixes. `claude plugin validate` passes.
- Built 2026-12-08 on the `mcp` Python SDK 2.3 (`MCPServer`; the SDK renamed FastMCP). Owner decisions:
  - remote models only via the user's `allow_remote` config, with no tool argument for it;
  - findings carry 200-character previews, which `include_text=false` removes;
  - the plugin installs all DB adapters through `uvx`, from GitHub until the PyPI release.
- Costly tools return the estimate unless called with `confirm=true`. The CLI and the MCP server share `smolvec.service`, so both go through the same pre-flight check. Errors are scrubbed of URL passwords and secret env values.
- Headless end-to-end run against a Chroma collection: see docs/mcp.md. `claude plugin validate` passes for the plugin and the marketplace.

**Phase 8: Release & deploy (2 days)** — see §10.
- ✅ `pip install smolvec` works on a fresh machine. The Action runs in a demo repo. The HF Space is live.
- Revised 2026-12-10 (owner):
  - The repo stays private until launch. `v0.1.0` is tagged on GitHub first, and the PyPI upload is a manual workflow run from a tag (release.yml, trusted publishing, environment `pypi` limited to `v*` tags).
  - The Action is tested in this repo's CI against a passing and a failing snapshot pair.
  - The HF Space and the mkdocs site are replaced by a Vercel website, with its own plan.
  - `smolvec demo --from-file` lets the demo run without the download.
  - Launch-day steps: docs/releasing.md.

**v1.1:** F9 ANN check, F10 hub-dampening re-ranker, Weaviate adapter.
**v1.2:** F11 cost calculator, OpenAI/Cohere embedders.
**Research phase:** §11.

Rough total for v1: **9–11 weeks** part-time.

## 10. Deployment (all free)

| Piece | Where | How |
|---|---|---|
| Source | GitHub (public) | Branch protection on main, CI required |
| Package | PyPI | GitHub Actions + PyPI **trusted publishing** (no API token stored). A `v*` tag makes the GitHub release; the PyPI upload is a manual run of release.yml from that tag |
| CLI without install | `uvx smolvec …` | Works automatically once on PyPI |
| MCP server | Same package | `uvx smolvec mcp`; listed in MCP server directories |
| Claude Code plugin | Same repo (`plugin/` + marketplace file) | Users add the marketplace and install |
| CI gate | GitHub Action in `action/` (composite: setup-uv → `uvx smolvec diff --gate`) | Published to the GitHub Marketplace |
| Website | Vercel (free tier) | What SmolVec is, docs, PyPI install, MCP server and Claude plugin; the demo is `smolvec demo` (owner decision 2026-12-10) |
| Heavy compute (research only) | Kaggle 2×T4 / Colab | Embedding BEIR corpora with several open models |

Index size never costs the project anything: all checkup compute runs on the user's machine, and the demo has an upload cap.

**Launch checklist:**
- README GIF of `/index-checkup` in Claude Code;
- blog post, "We shrank a Pinecone index 90% without labels";
- posts on r/LocalLLaMA, r/RAG, Hacker News (Show HN), LinkedIn;
- submit to MCP server lists.

## 11. Research track (after v1)

**Question:** can cheap, label-free statistics of an index predict how much retrieval quality it will lose under compression? Candidate statistics: hubness skew, anisotropy, intrinsic dimension, norm spread.

- **Data:** BEIR datasets (SciFact, NFCorpus, FiQA, ArguAna, …) × open embedding models (bge, e5, gte, MiniLM, nomic, …), embedded on Kaggle T4s.
- **Labels:** the real BEIR relevance judgments give the ground-truth quality loss for each compression setting.
- **Method:** fit a simple predictor (linear or gradient-boosted) from index statistics to quality loss. Report correlation and leave-one-model-out error.
- **Outputs:** a paper (free open-access venue / arXiv), plus a public **compressibility leaderboard** Space.
- **First step:** a proper literature search. Confirm the prediction angle is new before committing.

## 12. Risks

| Risk | Mitigation |
|---|---|
| Scope creep (checks × DBs × surfaces) | Phase order above; v1 line is firm |
| False alarms destroy trust | Planted-problem fixtures with precision targets; statistical tests (Poisson) instead of fragile z-scores; every finding shows evidence + confidence |
| Pinecone read costs | `within` mode by default; pre-flight estimate; hard `max_read_units` cap |
| Large indexes on laptops | Size modes; block-streamed search under `max_block_mb`; pre-flight disk/RAM/time check; always report mode and sample sizes |
| Wrong embedder silently breaks text checks | Verification gate; prefix presets |
| Copying other tools' code | Reimplement ideas only; check licenses before borrowing anything |
| Gemini free-tier limits or terms change | Caching, backoff, local writer default, `sentence` fallback, `--allow-remote` warning |

## 13. Decisions (resolved 2026-12-06)
1. Name: SmolVec. Confirm the PyPI name and GitHub search are clear before the first release.
2. License: **Apache-2.0**.
3. v1 scope: F8 mixed-model in v1 as a labelled heuristic; F9 ANN check in v1.1.
4. Approach A (Python core).
5. Size modes, pre-flight check and Pinecone budget cap: in v1 (§5.6).
6. Local question-writer model: chosen in Phase 4 by benchmark.
7. Business model: deferred (§15).

## 14. Glossary (plain language)
- **Matryoshka (MRL) embeddings:** models trained so the first N numbers of a vector are already a usable smaller vector.
- **float16 / int8 / binary quantization:** storing each number in 16, 8 or 1 bit instead of 32.
- **Rescoring / oversampling:** search the small vectors for e.g. 4× more candidates, then re-rank those with full vectors.
- **Hub:** a chunk that appears in far more top-k lists than it should.
- **k-occurrence:** how many queries' top-k include a given chunk.
- **Dark matter / antihub:** chunks that (almost) never appear in any top-k.
- **Overlap@k:** the fraction of the full-precision top-k you keep after compression.
- **Full / within mode:** search the whole index with sampled queries / search inside a sample of the index.
- **Poisson test:** checks whether a count is too high to be explained by chance, given how often it would happen randomly.
- **Banded LSH:** split a fingerprint into pieces; two items are candidates if any piece matches.

## 15. Later (not v1)
- **Business model** (decide after v1): candidates are open core (free CLI; paid hosted monitoring, history, alerts, multi-index dashboard), paid cloud runs for very large indexes on project-run GPUs, and support. No usage limits or paywalls in the local tool.
