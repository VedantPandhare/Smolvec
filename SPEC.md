# SmolVec — Design & Build Plan

> A read-only checkup for vector databases used in RAG. It shows how far you can **shrink** your index without losing retrieval quality, and finds the chunks that are broken, duplicated, stale, crowded out or impossible to retrieve.

- **Owner:** Vedant Pandhare
- **Status:** design agreed in brainstorming (2026-12-06). Calls marked **[decision to confirm]** were made by the assistant and need the owner's OK before or during Phase 0.
- **Name:** SmolVec (package and CLI: `smolvec`). Free on PyPI as of 2026-12-06. Recheck, and search GitHub, before the first release.

---

## 1. Why this exists

RAG teams put chunks into a vector DB (Pinecone, Qdrant, Chroma, pgvector, …) and then never look inside it again. Two problems build up without anyone noticing:

1. **They overpay for memory.** Most indexes keep full float32 vectors at full dimension. Matryoshka truncation, int8 and binary quantization can cut memory 4–32×, often with little quality loss. Every guide says to "measure it on your own data with a labeled query set", and almost nobody has one, so people don't compress.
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
- Anyone with a vector DB can run `smolvec check` and get a clear report in minutes, with no labels needed.
- The compression recommendation is trustworthy: measured on the user's own vectors, with the method stated.
- It runs entirely on the user's machine. No smolvec server, and nothing leaves the machine apart from optional embedding or LLM calls the user turns on with their own key.
- It costs nothing to run or host. GitHub, PyPI and the HF Spaces free tier are enough.

**Non-goals (v1)**
- Building or hosting a vector DB. Writing to the user's DB.
- Evaluating generated answers (RAGAS-style). We stop at retrieval.
- Chunking-strategy optimization that needs re-embedding the whole corpus.
- A hosted SaaS dashboard.

**Anti-goals (failure even if it "works")**
- **False alarms.** For example, flagging rarely asked-about chunks as broken. Every finding states its evidence and how confident it is.
- Any write, delete or update against a production DB.
- Silently spending the user's money: Pinecone read units, API calls. Show cost estimates and ask before expensive operations.
- Leaking API keys or data. Keys come from env vars only and are never logged or written into reports.

## 3. Users and how they use it

**Primary user:** anyone running RAG on a vector DB, from a solo developer with a local Chroma folder to a team with Pinecone, Qdrant or pgvector in production.

Ways to use it, in build order:
1. **CLI** (`pip install smolvec` / `uvx smolvec`). The real product.
2. **HTML + JSON report.** A self-contained file you can share, plus an optional README badge.
3. **CI gate.** A GitHub Action that fails a pull request if re-indexing drops recall or adds hubs or duplicates.
4. **MCP server** (`smolvec mcp`). Usable from Claude, Cursor or any other MCP client.
5. **Claude Code plugin.** Bundles the MCP server, a `/index-checkup` skill and instructions for reading the report and drafting fixes.
6. **Public demo on HF Spaces.** Runs on a bundled sample index, so people can see a report without installing anything.

## 4. Feature list

| # | Feature | Needs | Version |
|---|---|---|---|
| F1 | **Shrink**: compression advisor (Matryoshka dims × float32/int8/binary × rescore oversample) | vectors | v1 ⭐ headline |
| F2 | Broken vectors: NaN/Inf, zero-norm, wrong dimension, norm outliers | vectors | v1 |
| F3 | Near-duplicate chunks (cosine ≥ threshold) + exact text duplicates | vectors (+ text) | v1 |
| F4 | Hub chunks, split into good hubs (popular) and bad hubs (show up for unrelated queries) | vectors (+ query log) | v1 |
| F5 | Reachability: unreachable / crowded-out / unused / unknown | vectors (+ embedder, + query log) | v1 |
| F6 | Stale / orphaned / missing chunks against a source manifest | metadata + manifest | v1 |
| F7 | Snapshot diff + CI gate | two snapshots | v1 |
| F8 | Mixed-model detection (two embedding models in one index) | vectors | v1, heuristic, labelled as such **[decision to confirm]** |
| F9 | "Is your DB losing results?": the DB's own ANN search vs exact local search | DB query API | v1.1 (costs reads) **[decision to confirm]** |
| F10 | Hub-dampening re-ranker (CSLS / mutual-proximity style) the user can drop in | vectors | v1.1 |
| F11 | Cost calculator (monthly savings on Pinecone / Qdrant Cloud) | price table | v1.2 |
| F12 | Model-swap preview (re-embed a sample with a candidate model) | embedder | later |
| F13 | Metadata-filter health | metadata | later |
| F14 | Public "compressibility leaderboard" + research study (§11) | Kaggle T4 | research phase |

## 5. How it works

### 5.1 The core idea: compute once, check many things

Almost every check is a different reading of one structure: **for a set of queries, the exact top-K neighbours among the chunks, with similarities.**

```
               ┌─ F1 Shrink: same neighbours after compression?
               ├─ F3 Duplicates: neighbours with sim ≥ 0.98
 NeighbourSet ─├─ F4 Hubs: k-occurrence counts across queries
 (computed     ├─ F5 Reachability: does a chunk's own question find it?
  once)        ├─ F7 Diff: neighbour overlap between two snapshots
               └─ F9 ANN check: DB's answer vs this exact answer

 Source manifest ─► F6 Stale/orphan (hash comparison, no vectors needed)
 Raw vectors ────► F2 Broken vectors, F8 Mixed-model
```

**Where queries come from**, best first:
1. **Real query log** (`--queries log.jsonl`, with query text or vectors). The only way to measure actual usage.
2. **Own-question queries.** For each sampled chunk, a question it should answer, embedded with the same model as the index (§5.3).
3. **Pseudo-queries.** Other chunks' vectors used as queries, excluding the chunk itself. Always available, works from geometry alone, and labelled as an estimate.

**Exact search:** FAISS `IndexFlatIP` on L2-normalized float32, run in batches. Memory-mapped `.npy` keeps RAM bounded. Default sample is 200k chunks and 5k queries, both configurable. The report always states what was sampled.

### 5.2 Snapshot (the internal data format)

Every adapter produces a **Snapshot**. All analysis runs on snapshots, never on the live DB, apart from F9.

```
.smolvec/snapshots/<name>/
  meta.json        # source type, collection, dims, count, sample info, created_at, smolvec version, embedding model if known
  ids.parquet      # chunk id, row index
  vectors.npy      # float32 [N, D], memory-mapped
  metadata.parquet # payload / metadata columns (flattened)
  text.parquet     # optional chunk text (if stored in DB or provided)
```

Snapshots contain the user's data. `.smolvec/` goes in `.gitignore` by default, and the docs warn about this.

### 5.3 Embedders and question writers (pluggable)

The own-question test (F5) and query-log embedding only work with **the same model that built the index**. A different model's vectors live in a different space.

`Embedder` interface: `embed(texts: list[str]) -> np.ndarray`
- `st:<model>`: sentence-transformers, local CPU. Default for open-model indexes.
- `gemini:gemini-embedding-001`: Gemini API with `GEMINI_API_KEY`. 3072-d, Matryoshka (supports `output_dimensionality`), and has a free tier. Use only if the index was built with Gemini embeddings, at the same `output_dimensionality` and task type.
- `openai:<model>`, `cohere:<model>`: optional extras, added later on demand.
- `none`: skip text-based checks. Reachability then reports "unchecked".

`QuestionWriter` interface: `write(chunk_text) -> str`
- `sentence` (**default, free**): pick one informative sentence from the chunk, skipping very short or boilerplate ones.
- `gemini:<flash model>`: Gemini Flash on the free tier writes a natural question. Works for **any** index, because it only writes text. Rate-limit aware, with caching.
- `local:<small model>`: optional small local LLM (later).

> **Note on Gemini (from the brainstorm):** a Gemini key does two jobs. It can *write questions* for any index, and it can *embed* only when the index itself uses Gemini embeddings. An index built with OpenAI embeddings still needs the matching OpenAI model for embedding.

### 5.4 Check definitions

**F1 Shrink.** Build a grid of settings:
- dims ∈ {full, 1024, 768, 512, 256, 128} ∩ ≤ full
- precision ∈ {float32, int8 (per-dim scalar, ranges from the data), binary (sign bit)}
- rescore oversample ∈ {1, 2, 4, 8}, used for int8/binary, rescored with float32 on the shortlist.

For each setting:
- **overlap@k vs exact full-precision results.** Label-free: "what fraction of today's top-10 you keep".
- **Own-question hit rate**, if questions are available.
- Memory, and estimated query latency.

Output a Pareto chart, a **recommended setting** (cheapest one with overlap@10 ≥ 0.95 by default, configurable), and config snippets for FAISS, Qdrant (quantization config), pgvector (`halfvec` / `bit` types) and Pinecone (dimension choice at re-index).

**Caveat to print:** truncating dimensions is only meaningful for Matryoshka-trained models. The grid *measures* the loss either way, and the report says when truncation looks harmful.

**F2 Broken vectors.** NaN/Inf, zero or near-zero norm, wrong dimension (hard error), norm z-score outliers using median/MAD.

**F3 Duplicates.**
- Neighbour pairs with cosine ≥ `0.98` (configurable), grouped with union-find.
- Exact text duplicates via normalized-text hash, when text is available.
- Output: duplicate groups, with a suggested keeper and a delete list.

**F4 Hubs.**
- k-occurrence `N_k(x)`: how many query top-k lists include chunk x.
- Report the skewness of the `N_k` distribution, and flag chunks with robust z-score > 3.5.
- **Good vs bad hub:** look at how spread out the queries are that retrieve a hub. If they're semantically tight (one topic), it's a popular chunk (good). If they're spread across clusters, it's a bad hub. Measure this with the queries' mean pairwise similarity or the number of distinct k-means clusters they fall in.
- Name likely causes: boilerplate text, very short or very long chunk, near the global centroid.

**F5 Reachability.** Each sampled chunk gets one label:

| Label | Rule | Bug? |
|---|---|---|
| Unreachable | own question doesn't return it within top-K_max (50) | yes |
| Crowded out | found in top-K_max but not top-k; record which chunk(s) beat it | yes, and name the culprit |
| Unused | passes own-question test, but zero hits in the real query log | no, it's a content insight |
| Unknown | no query log provided | "usage unknown" |

Without an embedder, fall back to geometry-only signals (antihubs among pseudo-queries) and label them clearly as **estimates**.

Likely-cause tags: hub, duplicate, too long or mixed topic, boilerplate, language/model mismatch (script detection vs model), ANN miss (F9), top-k or filter configuration.

**F6 Stale / orphan / missing.** The user provides:
- a **manifest**: `source_id → content_hash`, built by `smolvec manifest ./docs`, or from JSON/CSV;
- a **field mapping** (in config): which metadata field holds the source id, and optionally the content hash.

Then:
- **Orphan:** the chunk's source isn't in the manifest.
- **Stale:** the hash differs.
- **Missing:** the source is in the manifest but has no chunks.

**F7 Diff + gate.** For snapshots A and B, report:
- added, removed and changed ids;
- the neighbour-overlap distribution for shared chunks;
- changes in hub/duplicate/unreachable counts;
- own-question hit-rate change, if available.

`--gate` exits non-zero on configured thresholds, for example `--max-hit-drop 0.02` or `--max-new-hubs 10`.

When the embedding model changed between A and B, vector-to-vector comparison is meaningless. Compare neighbour sets and own-question hit rates instead.

**F8 Mixed-model (heuristic).**
- Signals: bimodal norm distribution; 2-means on mean-centered vectors with strong separation (silhouette) and clusters that don't line up with topics or metadata; a `model` metadata field, if present.
- Report this as "possible", with the evidence.

**F9 ANN check (v1.1).**
- Send Q sample queries to the DB's search API and compare the result with exact top-k: recall@k of the DB.
- Show the cost estimate for Pinecone reads first, and require `--yes` or an interactive confirmation.

### 5.5 The report

- `report.html`: self-contained (inline CSS/JS, no CDN needed). Sections:
  - summary score card;
  - Shrink chart and recommended setting;
  - one tab per check;
  - for each finding: evidence, confidence, suggested fix, affected chunk ids (with text preview if available).
- `report.json`: the same content, machine-readable, with a stable schema (version it). This is what the MCP tools and CI read.
- `fixes/`: `delete_ids.txt`, `reembed_ids.txt`, `compression_config.{qdrant.json,faiss.py,pgvector.sql}`. These are scripts and plans the user runs themselves. smolvec never runs them.

## 6. Architecture & tech stack

### Approaches considered
| Approach | Pros | Cons |
|---|---|---|
| **A. Python + numpy/FAISS core** (chosen) | Every DB has a Python client; FAISS is fast on CPU; fastest to build; easy MCP (Python SDK) | Slower than native for huge indexes (handled by sampling and memmap) |
| B. Rust core + Python bindings | Fastest; single binary | Weeks slower to build; DB clients are weaker in Rust |
| C. Browser-first (JS/WASM) | Total privacy, zero install | ~100–200k vector ceiling; can't reach DBs directly; duplicates the work |

**Choice:** A **[decision to confirm]**. Revisit Rust only if profiling shows a real bottleneck. The HF demo uses the same Python core inside a Gradio app, so there's no separate browser code.

### Stack
- Python ≥ 3.10, managed with **uv**.
- Core: `numpy`, `faiss-cpu`, `pyarrow`/`pandas`, `scipy` (stats), `scikit-learn` (k-means, silhouette).
- CLI: `typer` + `rich`. Config: `smolvec.toml`, read with `tomllib`, validated by `pydantic`.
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
    snapshot.py           # Snapshot read/write, sampling
    adapters/
      base.py             # SourceAdapter protocol: iter_records(batch) -> (ids, vectors, metadata, text?)
      files.py            # .npy/.parquet/.jsonl import
      chroma.py qdrant.py pgvector.py pinecone.py   # weaviate.py later
    embedders/  base.py st.py gemini.py
    questions/  base.py sentence.py gemini.py
    engine/
      neighbours.py       # NeighbourSet: exact top-K, batched, memmap-aware
      compress.py         # quantizers + Matryoshka truncation + rescoring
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
  space/                      # HF Spaces demo app
  docs/
```

### Adapter notes (read-only, all of them)
| DB | How to read every record | Notes |
|---|---|---|
| Chroma | `collection.get(include=["embeddings","metadatas","documents"], limit, offset)` | local or server |
| Qdrant | `scroll(with_vectors=True, with_payload=True)` | named vectors: user picks one |
| pgvector | `SELECT` in a **read-only transaction** (`SET TRANSACTION READ ONLY`), server-side cursor | user gives table, id, vector and text columns |
| Pinecone | `list` IDs per namespace, then `fetch` in batches | `list` works on **serverless indexes only**; pod-based users export via file. Every call costs read units, so **estimate and confirm**; default to sample mode |
| Weaviate (v1.1) | `collection.iterator(include_vector=True)` | named vectors supported |
| Files | `.npy` + `.parquet`/`.jsonl` | the escape hatch for any other DB |

Credentials come only from env vars or the user's existing client config. Never accept keys as CLI flags (they'd end up in shell history), never print them, never put them in reports or snapshots.

## 7. CLI design

```
smolvec init                           # writes smolvec.toml template + .gitignore entry
smolvec snapshot --source qdrant --collection docs [--sample 200000] [--name prod-2026-12]
smolvec manifest ./docs --out manifest.json
smolvec check <snapshot> [--queries log.jsonl] [--embedder st:BAAI/bge-small-en-v1.5|gemini:gemini-embedding-001|none]
                           [--questions sentence|gemini:<flash-model>] [--manifest manifest.json] [--out report/]
smolvec shrink <snapshot> [--target-overlap 0.95]       # F1 only, quick
smolvec diff <snapA> <snapB> [--gate --max-hit-drop 0.02 --max-new-hubs 10]
smolvec ann-check --source ... (v1.1)  # asks before spending reads
smolvec mcp                            # start MCP server (stdio)
```

Exit codes: 0 = ok, 1 = findings above gate threshold, 2 = usage/config error, 3 = source connection error.

**Example `smolvec.toml`:**
```toml
[source]
type = "qdrant"                 # chroma | qdrant | pgvector | pinecone | files
url = "http://localhost:6333"   # secrets come from env: QDRANT_API_KEY, PINECONE_API_KEY, DATABASE_URL, GEMINI_API_KEY
collection = "docs"
vector_name = ""                # for named vectors
text_field = "text"             # where chunk text lives, if stored
source_id_field = "source"      # for staleness checks
content_hash_field = ""         # optional

[sample]
chunks = 200000
queries = 5000

[embedder]
kind = "st:BAAI/bge-small-en-v1.5"   # or "gemini:gemini-embedding-001" or "none"
output_dimensionality = 0            # Gemini only; must match how the index was built

[questions]
kind = "sentence"                    # or "gemini:<flash model>"

[thresholds]
duplicate_cosine = 0.98
hub_robust_z = 3.5
target_overlap = 0.95
```

**Query log format (`--queries`)**, one JSON per line:
`{"query": "how do I reset my password", "vector": [optional floats], "retrieved_ids": [optional]}`


## 8. MCP server & Claude Code plugin

**MCP tools** (all read-only; long operations report progress):
- `list_snapshots()`
- `take_snapshot(source, collection, sample)`: returns a cost estimate first for Pinecone and needs `confirm=true`.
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
The repo can also serve as a plugin marketplace so people can install it with one command. Follow the current Claude Code plugin docs when building, and validate with `claude plugin validate`.

Skill rules: never run a write or delete against the DB. Present fix scripts for the user to run. Always state the sample size and confidence.

## 9. Build plan (phases with acceptance criteria)

Each phase ends with tests passing and a commit. Build test fixtures *with planted problems* first, so each check is proven to find what it should.

**Phase 0: Setup (½ day)**
- uv project, ruff, pytest, GitHub Actions CI (lint + tests on 3.10–3.12), Apache-2.0 license **[decision to confirm]**, README stub.
- `tests/fixtures/synthetic.py`: generates indexes with known duplicates, hubs, unreachable chunks, NaN/zero vectors, a mixed-model block, and stale/orphan cases.
- Real sample dataset: BEIR **SciFact** corpus embedded with `BAAI/bge-small-en-v1.5` (or `all-MiniLM-L6-v2`). Make it on Kaggle/Colab, store it as a release asset (not in git).
- ✅ CI green; the fixture generator is deterministic for a given seed.

**Phase 1: Snapshots & adapters (2–3 days)**
- Snapshot format, sampling, memmap. Adapters: files, Chroma, Qdrant, pgvector, Pinecone.
- Integration tests: Qdrant and pgvector via docker-compose in CI; Chroma local; Pinecone mocked in CI plus one manual test on the free Starter plan.
- ✅ The same fixture loaded via each adapter gives an identical snapshot. pgvector runs read-only (a test proves writes fail).

**Phase 2: Neighbour engine + vector-only checks (3 days)**
- `NeighbourSet` (exact, batched), F2 broken, F3 duplicates, F4 hubs (pseudo-queries), F8 mixed-model.
- ✅ Recall of planted problems ≥ 0.95, false positives on clean fixtures ≤ 1%. Runs on a 200k × 768 sample in under 2 minutes on a laptop CPU.

**Phase 3: Shrink (3 days)**
- Quantizers (int8 per-dim, binary sign + Hamming), Matryoshka truncation, rescoring, Pareto chart, recommended setting, config writers.
- ✅ Overlap numbers on SciFact match a reference implementation. Config snippets are valid for each DB (test by loading the Qdrant config and pgvector SQL in the docker DBs).

**Phase 4: Text-aware checks (3 days)**
- Embedders (sentence-transformers, Gemini), question writers (sentence default, Gemini Flash optional), F5 reachability with the four labels and cause tags, query-log input.
- ✅ On fixtures, planted unreachable and crowded-out chunks are labelled correctly. Gemini calls are cached and respect free-tier rate limits. Everything works offline with `--embedder none`.

**Phase 5: Staleness + diff + gate (2 days)**
- `smolvec manifest`, F6, F7, `--gate` exit codes.
- ✅ Planted stale/orphan/missing cases found. Diff of identical snapshots shows zero changes. The gate fails on a planted regression.

**Phase 6: Report (2–3 days)**
- HTML (offline, self-contained) + JSON schema v1 + `fixes/` outputs. README with screenshots and a 60-second quickstart.
- ✅ Report opens offline. The JSON validates against its schema. A new user can go from install to report in under 5 minutes on the sample dataset.

**Phase 7: MCP + Claude Code plugin (2 days)**
- FastMCP server exposing the §8 tools. Plugin folder plus marketplace entry.
- ✅ Works from Claude Code: "check my Chroma collection X" produces a summary and fixes. `claude plugin validate` passes.

**Phase 8: Release & deploy (2 days)** — see §10.
- ✅ `pip install smolvec` works on a fresh machine. The Action runs in a demo repo. The HF Space is live.

**v1.1:** F9 ANN check, F10 hub-dampening re-ranker, Weaviate adapter.
**v1.2:** F11 cost calculator, OpenAI/Cohere embedders.
**Research phase:** §11.

Rough total for v1: **4–5 weeks** part-time.

## 10. Deployment (all free)

| Piece | Where | How |
|---|---|---|
| Source | GitHub (public) | Branch protection on main, CI required |
| Package | PyPI | GitHub Actions + PyPI **trusted publishing** on tag `v*` (no API token stored) |
| CLI without install | `uvx smolvec …` | Works automatically once on PyPI |
| MCP server | Same package | `uvx smolvec mcp`; listed in MCP server directories |
| Claude Code plugin | Same repo (`plugin/` + marketplace file) | Users add the marketplace and install |
| CI gate | GitHub Action in `action/` (composite: setup-uv → `uvx smolvec diff --gate`) | Published to the GitHub Marketplace |
| Demo | Hugging Face Space (Gradio, free CPU) | Runs on the bundled SciFact sample; upload-your-own `.npy` up to a size cap; nothing stored |
| Docs | GitHub Pages (mkdocs-material) | Built on push to main |
| Heavy compute (research only) | Kaggle 2×T4 / Colab | Embedding BEIR corpora with several open models |

AWS credits are **not needed**. Keep them for later if a hosted feature ever makes sense.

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
- **Outputs:** a paper (free open-access venue / arXiv), plus a public **compressibility leaderboard** Space ("which embedding models survive binary quantization?"), which also brings people to the tool.
- **First step:** a proper literature search. Related work exists on hubness in RAG (HubScan 2026, concentration and instability 2026) and on MRL + quantization trade-offs. Confirm the prediction angle is new before committing.

## 12. Risks

| Risk | Mitigation |
|---|---|
| Scope creep (6 checks × 4 DBs × 4 surfaces) | Phase order above; v1 line is firm |
| False alarms destroy trust | Planted-problem fixtures with precision targets; every finding shows evidence + confidence |
| Pinecone read costs | Sample mode by default; cost estimate + confirmation |
| Large indexes on laptops | Sampling + memmap + batching; always report the sample size |
| Copying other tools' code | Reimplement ideas only; check licenses before borrowing anything |
| Gemini free-tier limits change | Caching, backoff, `sentence` writer as the always-free default |

## 13. Open questions for the owner
1. Name: SmolVec chosen. Confirm the PyPI name and GitHub search are clear before the first release.
2. License: Apache-2.0 (suggested) or MIT?
3. Confirm v1 scope: F8 mixed-model in v1 as a heuristic, F9 ANN check moved to v1.1.
4. Approach A (Python core). OK?

## 14. Glossary (plain language)
- **Matryoshka (MRL) embeddings:** models trained so the first N numbers of a vector are already a usable smaller vector.
- **int8 / binary quantization:** storing each number in 8 bits or 1 bit instead of 32.
- **Rescoring / oversampling:** search the small vectors for e.g. 4× more candidates, then re-rank those with full vectors.
- **Hub:** a chunk that appears in far more top-k lists than it should.
- **k-occurrence:** how many queries' top-k include a given chunk.
- **Dark matter / antihub:** chunks that (almost) never appear in any top-k.
- **Overlap@k:** the fraction of the full-precision top-k you keep after compression.
