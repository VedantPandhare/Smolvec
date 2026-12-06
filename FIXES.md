# SmolVec — Spec Revision 2 (review fixes)

- **Date:** 2026-12-06
- **Status:** these amendments **override `SPEC.md` wherever they conflict**. Apply them to `SPEC.md` before starting Phase 0, or keep this file next to it and follow both.
- **Source:** a review of SPEC.md found 6 problems that change results and 8 smaller gaps. Each fix below lists the affected spec sections and a test that proves it works.

---

## Part A — Problems that change results

### A1. Sample the queries, search the full corpus
**Affects:** §5.1, §5.4 (F1, F3, F4, F5), §7 config, §12.

**Problem.** Searching inside a 200k sample of a 5M index gives a fake top-K:
- duplicate pairs are found at rate ≈ p² (both copies must be sampled);
- hubs and crowded-out chunks depend on the whole corpus;
- Shrink overlap looks too good because a sparse corpus is easy to separate.

**Fix.**
1. **Default mode: full corpus, sampled queries.**
   - Store all vectors in a memory-mapped `vectors.npy`.
   - Exact search streams the corpus in blocks (e.g. 256k rows), computes `queries × block`, and keeps a running top-K per query (heap merge).
   - Q defaults to 5,000.
2. **Duplicates in default mode** report:
   - the duplicate **rate**: the share of sampled chunks that have a near-twin anywhere in the corpus. This is unbiased, with a confidence interval;
   - the duplicate groups found for sampled chunks.

   The **full list** of duplicate groups is opt-in with `--full-dedup`. It finds candidates by bucketing binary sign codes (LSH-style), then verifies them with exact cosine.
3. **Fallback: within-sample mode.** Used when the full corpus can't be loaded: disk space, or the user declines Pinecone read costs.
   - Every affected number is labelled `within-sample estimate (p = X%)`.
   - The report states the bias direction for each check: duplicates undercounted (≈p²), Shrink optimistic, hubs/crowded-out unreliable.
4. **Before loading, show** the estimated disk use (N × D × 4 bytes) and, for Pinecone, the estimated read units. Ask to confirm.

**Config:**
```toml
[sample]
mode = "full"        # "full" (default) | "within"
queries = 5000
chunks = 200000      # only used when mode = "within"
```

**Tests.**
- On a 1M-vector fixture with planted duplicates, full mode's duplicate-rate estimate is within its CI of the truth. Within-sample mode at p = 0.1 finds ≈1% of pairs and is labelled as such.
- Shrink overlap in full mode ≤ within-sample overlap on the same data.

### A2. Deterministic sampling by id hash
**Affects:** §5.2, §5.4 (F7), Phase 1.

**Problem.** Independent random samples make snapshot diffs mostly noise.

**Fix.**
- Include chunk `id` if `xxhash64("chunk:" + id) mod 2^32 < p · 2^32`.
- Choose queries with a different salt (`"query:" + id`).
- The same id always gives the same decision, across snapshots and runs.
- **Pinecone:** run `list` over all IDs first (cheap), apply the hash rule, then `fetch` only the selected IDs.
- **Re-chunked indexes:** when ids don't match between snapshots, match chunks by a normalized-content hash (`sha256(normalized_text)`), if text is available.
- Report which matching was used and the match rate.

**Tests.**
- Snapshotting the same index twice gives identical sampled id sets.
- A diff of identical snapshots shows zero changes.
- On a fixture re-chunked with new ids but the same text, content-hash matching recovers ≥ 99% of pairs.

### A3. Question writers: a realistic default and honest labels
**Affects:** §5.3, §5.4 (F5), §7.

**Problem.** A sentence copied from the chunk almost always retrieves its own chunk, so reachability looks near-perfect.

**Fix.**
1. **Writer resolution order:**
   1. real query log;
   2. `local:<small instruct model>` (default when installed; CPU, about 15 min per 500 questions);
   3. `gemini:<flash model>`, only with `--allow-remote` (see B7);
   4. `sentence`.
2. **Instruction for LLM writers:** "Write the question a user would type to find this information, without reusing distinctive phrases from the text." Reject a question if it shares a ≥ 8-token span with the chunk, and regenerate it once.
3. **Sentence-writer results** are labelled **"optimistic lower bound"** in the report header and on every reachability number, with a note naming the better writer.
4. Each question is cached by `(writer, model, chunk content hash)`.

**Tests.**
- On a fixture with planted unreachable chunks, the sentence writer reports fewer of them than the LLM writer, and its output carries the label.
- Rejected copy-paste questions are regenerated.

### A4. Respect the index's distance metric
**Affects:** §5.1, §5.2, §5.4 (F1, F2, F8), adapters.

**Problem.** The spec always normalized vectors and used inner product (cosine). Indexes using dot product or L2 on unnormalized vectors rank differently, so our "exact top-K" would differ from the user's DB.

**Fix.**
1. Read the metric at snapshot time and store `metric` in `meta.json`:
   - **Qdrant:** collection `distance`.
   - **Pinecone:** index `metric`.
   - **Chroma:** `hnsw:space`. Default is **l2** when unset.
   - **pgvector:** the index opclass (`vector_l2_ops` / `vector_ip_ops` / `vector_cosine_ops`), or ask the user if there is no index.
   - **Files:** required config field.
2. **Store raw vectors.** Normalize only at search time, and only for `cosine`.
   - `dot` → raw inner product.
   - `l2` → Euclidean (FAISS `IndexFlatL2` semantics).
3. **Quantization per metric:** binary codes approximate angle. For `l2`/`dot` on unnormalized data, the report notes that binary results may differ more, and the grid still *measures* it.
4. **F2** runs on raw vectors.
5. **F8 signals are re-weighted.** Most models output unit-length vectors, so norm bimodality is a weak signal. Primary signals:
   - a **per-dimension fingerprint**: per-dimension mean/variance profiles of 2-means clusters differ sharply between models;
   - cluster separation that doesn't line up with metadata or topics;
   - a `model` metadata field, if present.

**Tests.** For each metric, our exact top-10 matches brute-force numpy on raw vectors 100%. A Chroma collection with default settings is read as `l2`.

### A5. Query/document prefixes and task types
**Affects:** §5.3, §7 config.

**Problem.** e5, bge, nomic, Gemini and others embed queries and documents differently. Without the right prefix or task type, question and query-log embeddings land in the wrong place.

**Fix.** Embedder config gains `query_prefix`, `document_prefix`, `query_task_type`, `document_task_type`, `document_template`, plus **presets**:

| Model family | Query | Document |
|---|---|---|
| e5 (`intfloat/e5-*`) | `query: ` | `passage: ` |
| bge v1.5 (en) | `Represent this sentence for searching relevant passages: ` | (none) |
| nomic-embed-text | `search_query: ` | `search_document: ` |
| gemini-embedding-001 | `task_type=RETRIEVAL_QUERY` | `task_type=RETRIEVAL_DOCUMENT` |
| sentence-transformers models with `prompts` in config | use the model's own `query` / `document` prompts | same |

Verify each preset against the model card at build time. Unknown models: no prefix, and print a warning that asks the user to set one.

**Test.** For e5 on SciFact, own-question hit rate *with* the prefix exceeds hit rate *without* it.

### A6. Verify the embedder matches the index (hard gate)
**Affects:** §5.3, §5.4 (F5), CLI.

**Problem.** A wrong model or a wrong `output_dimensionality` silently breaks every text-based check.

**Fix.**
- Before any text-based check, re-embed 20 stored chunks (chosen by id hash) using `document_prefix` / `document_task_type` / `document_template`, and compare with the stored vectors.
- **Pass:** median cosine ≥ 0.99. **Fail:** stop with exit code 2 and an error that names likely causes:
  - wrong model;
  - wrong dimension setting;
  - the pipeline embedded a template (e.g. "title + text") → set `document_template = "{title}\n{text}"`;
  - stored vectors were already quantized.
- **Override:** `--trust-embedder`, for known-quantized stores. Every text-based number is then labelled "embedder unverified".
- **No stored text:** text-based checks are labelled **"unverified"**.

**Tests.** Correct model passes. Planted wrong model fails with exit code 2. A planted template mismatch fails and the error suggests `document_template`.

---

## Part B — Smaller gaps

### B1. Add float16 to the Shrink grid (§5.4 F1)
Precision grid becomes `{float32, float16, int8, binary}`. float16 maps to pgvector `halfvec` and Qdrant `float16`. Pinecone: not user-selectable (see B6).

### B2. Renormalize after Matryoshka truncation (§5.4 F1)
For `cosine` indexes, or when the original vectors are unit-length, renormalize after truncating. For `dot`/`l2`, don't renormalize, and measure as-is.

### B3. Tolerance-aware overlap (§5.4 F1, F7)
A compressed result counts as a hit if its **full-precision** score is within ε of the exact k-th score. Default ε = 1e-3 for cosine; scale it by score spread for other metrics. This stops identical chunks and near-ties at the cut-off from counting as losses. Report both strict and tolerance-aware overlap. The recommendation uses tolerance-aware overlap.

### B4. Prefer real queries over pseudo-queries (§5.1, F1, F4)
**Query source order** for Shrink and hubs: query log, then generated questions (embedded with the query prefix), then pseudo-queries (document vectors). The recommendation line prints its source. With pseudo-queries on an asymmetric model, it adds "estimate: document vectors used as queries".

### B5. Remove the "ANN miss" cause tag from v1 (§5.4 F5)
It depends on F9, which is in v1.1. Re-add it in v1.1.

### B6. Be honest about Pinecone savings (§5.4 F1, §5.5)
For Pinecone sources, the Shrink section states:
- storage precision isn't user-configurable;
- the only available saving is fewer dimensions;
- that needs a Matryoshka-capable model and a **rebuild** of the index.

Show the dimension-only rows of the grid for Pinecone, and say so plainly.

### B7. Privacy warning for remote models (§2, §5.3, README)
- Any remote embedder or question writer (Gemini, OpenAI, …) needs `--allow-remote` or an interactive yes.
- Show a one-time warning before the first call: text will be sent to the provider, and on **free tiers** the provider may use it to improve its products and human reviewers may read it. Don't send sensitive or confidential data on free tiers.
- Default question writer is local (A3).
- Change the README and §2 claim to: **"Nothing leaves your machine unless you turn on a remote model."**

### B8. Realistic timeline and split Phase 1 (§9)
- Total v1 estimate: **8–10 weeks part-time** (was 4–5).
- **Phase 1a:** snapshot format + files, Chroma, Qdrant adapters. Phases 2–4 can start after 1a.
- **Phase 1b:** pgvector + Pinecone adapters, done before Phase 5.
- Add to Phase 2: block-streamed exact search (A1), metric handling (A4), id-hash sampling (A2).
- Add to Phase 4: embedder presets (A5), verification gate (A6), local question writer (A3).

---

## Updated `smolvec.toml` (merged)

```toml
[source]
type = "qdrant"
url = "http://localhost:6333"
collection = "docs"
vector_name = ""
metric = ""                      # auto-detected; required for type = "files"
text_field = "text"
source_id_field = "source"
content_hash_field = ""

[sample]
mode = "full"                    # "full" | "within"
queries = 5000
chunks = 200000                  # within-mode only

[embedder]
kind = "st:BAAI/bge-small-en-v1.5"   # or "gemini:gemini-embedding-001" or "none"
preset = "auto"                      # auto | e5 | bge | nomic | gemini | none
query_prefix = ""
document_prefix = ""
document_template = "{text}"
output_dimensionality = 0            # Gemini only; must match the index
verify = true                        # A6 gate

[questions]
kind = "auto"                        # auto | local:<model> | gemini:<model> | sentence
allow_remote = false

[thresholds]
duplicate_cosine = 0.98
hub_robust_z = 3.5
target_overlap = 0.95
overlap_tolerance = 0.001
embedder_verify_cosine = 0.99
```

## Report labels introduced by this revision
| Label | When |
|---|---|
| `within-sample estimate (p = X%)` | A1 fallback mode |
| `optimistic lower bound` | sentence question writer (A3) |
| `embedder unverified` | `--trust-embedder` or no stored text (A6) |
| `estimate: document vectors used as queries` | pseudo-queries on asymmetric models (B4) |
| `query source: log / generated / pseudo` | every Shrink and hub result (B4) |
