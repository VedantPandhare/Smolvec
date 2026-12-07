# Phase 4: Text-aware checks (plan record)

**Goal (SPEC §9 Phase 4, §5.3, §5.4 F5):** embedders with prefix presets and a verification gate; question writers (sentence, local LLM, Gemini with `--allow-remote`); F5 reachability with four labels and likely causes; query-log input.

**Acceptance (SPEC):**
- Planted unreachable and crowded-out chunks are labelled correctly. CI uses a stub writer with fixed questions; the real LLM comparison runs manually.
- The correct model passes verification. A wrong model and a template mismatch are caught, and the vector-only checks still run.
- For e5 on SciFact, hit rate with prefix > without.
- Everything works offline with `--embedder none`.

Owner said to proceed without waiting for approval (2026-12-07, away for 2 h).

**Owner decisions (2026-12-07):**
- Local question-writer benchmark: **3 candidates on 200 SciFact chunks**: Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct (all Apache-2.0, no sign-up). ~7.5 GB download, ~1–1.5 h CPU.
- e5 acceptance: **e5-small-v2, SciFact embedded twice at 256 tokens** (with and without prefixes), ~25 min.
- Gemini embedder and writer are built and tested against a fake client. The owner supplied a key for a real test; it is used only through the `GEMINI_API_KEY` env var.
- Gemini as a fallback: local → Gemini (only with `--allow-remote`) → sentence, also when the local writer fails to load or would take longer than `max_local_minutes`.

## Design

### Embedders (`src/smolvec/embedders/`)

```
Embedder: name, dim, embed_queries(texts) -> float32 [n, d], embed_documents(texts) -> float32 [n, d]
```

- `presets.py`: e5 (`query: ` / `passage: `), bge v1.5 en (query instruction / none), nomic (`search_query: ` / `search_document: `), gemini (task types), none. `preset = "auto"` picks by model name, else warns "no prefix; set one". Verify each against its model card when implementing.
- `document_template` (default `"{text}"`) is filled from the chunk text and its metadata fields (e.g. `"{title}\n{text}"`).
- `st.py`: sentence-transformers, local CPU. New extra `smolvec[st]`. A model download goes through the pre-flight (size shown, confirm).
- `gemini.py`: `google-genai`, `GEMINI_API_KEY` only, `task_type`, `output_dimensionality`. New extra `smolvec[gemini]`. Batching, backoff on rate limits, cache by content hash. Needs `--allow-remote` or an interactive yes, plus the one-time free-tier warning (SPEC §5.3).
- `none`: text checks are skipped and labelled.
- `verify.py`: the **verification gate**. Re-embed 20 stored chunks (picked by id hash) with the document settings. **Pass:** median cosine ≥ `embedder_verify_cosine` (0.99).
  - On failure only the text checks are skipped: `skipped: embedder failed verification`, with likely causes (wrong model, wrong dimension, template mismatch → suggest `document_template`, stored vectors quantized).
  - `--trust-embedder` overrides; numbers are then labelled `embedder unverified`.
  - No stored text → `unverified`.
  - Exit code 2 only if the user asked for text checks alone.

### Question writers (`src/smolvec/questions/`)

```
QuestionWriter: name, write(texts) -> list[str]
```

- `sentence.py`: picks the most informative sentence of the chunk. Free and always available; results labelled **`optimistic lower bound`**.
- `local.py`: `local:<model>`, a transformers chat model on CPU, greedy decoding. Instruction (SPEC): "Write the question a user would type to find this information, without reusing distinctive phrases from the text." A question sharing a ≥ 8-token span with the chunk is rejected and regenerated once (sampled). New extra `smolvec[local]`. Model download goes through the pre-flight. Default model chosen by the benchmark (Task 9).
- `gemini.py`: `gemini:<flash model>`, only with `--allow-remote`. Verify the current model name and API when implementing.
- Cache: `.smolvec/cache/questions.jsonl` keyed by `(writer, model, chunk content hash)`. It holds generated text derived from user chunks, so it stays under `.smolvec/` (gitignored).
- Resolution order (`--questions auto`): query log → local (if the extra and the model are present) → Gemini (only with `--allow-remote`) → sentence.

### F5 Reachability (`src/smolvec/checks/reachability.py`)

- Own sample: 500 chunks (`[sample] reachability_chunks`), id-hash salt `reach:`.
- Each sampled chunk: question → embedded as a query → exact top-50 (`K_max`) over the full corpus (index metric) → rank of the chunk itself.

| Label | Rule |
|---|---|
| unreachable | not in the top 50 |
| crowded out | in the top 50 but not the top 10; record the chunks ranked above it |
| unused | reachable, but zero hits in the query log |
| unknown | no query log |

- Summary: unreachable and crowded-out rates with Wilson intervals; own-question hit@10.
- Likely-cause tags:
  - **hub**: a culprit is a bad hub from F4;
  - **duplicate**: a culprit has cosine ≥ 0.98 to the chunk;
  - **too long / mixed topic**: more than 4× the median length;
  - **boilerplate**: regex, shared with F4;
  - **language/model mismatch**: chunk script (Unicode ranges) vs an English-only model name;
  - **top-k configuration**: crowded out at ranks 11–15.
- Confidence: LLM or log questions → medium/high by margin; sentence writer → low, labelled `optimistic lower bound`.
- No embedder: geometry-only **estimates** from the F4 search (chunks with k-occurrence 0). When λ = Q·k/N < 1: "not measurable at this sample size".

### Query log (`--queries log.jsonl`)

- One JSON object per line: `{"query": "...", "vector": [optional], "retrieved_ids": [optional]}`.
- Queries without vectors are embedded (only through a verified or trusted embedder).
- **Unused** label: zero hits across the log. Hits come from `retrieved_ids` when present, else from exact top-10 search of the log queries.
- The log becomes the query source for hubs and Shrink (`query source: log`). Shrink then drops the pseudo-query margin (owner decision, Phase 3).
- Generated questions from an LLM writer are also used by Shrink (`query source: generated`, no pseudo margin). The sentence writer is treated like pseudo-queries (margin stays).
- Shrink gets the **own-question hit-rate column** (SPEC §5.4) whenever questions exist.

### CLI and config

- `smolvec check` gains `--queries`, `--embedder`, `--questions`, `--allow-remote`, `--trust-embedder`.
- `[embedder]` and `[questions]` sections exist in SPEC §7; add them to `config.py`.
- Pre-flight additions: model downloads (size, confirm); remote calls (count, free-tier warning, confirm); question-generation time (seconds per question × 500, measured in the benchmark).

## Modules

| Module | Responsibility |
|---|---|
| `embedders/base.py`, `presets.py`, `st.py`, `gemini.py`, `verify.py` | interface, prefixes, backends, verification gate |
| `questions/base.py`, `sentence.py`, `local.py`, `gemini.py`, `cache.py` | writers, overlap rejection, cache, resolution order |
| `checks/reachability.py` | F5 labels, culprits, causes, rates, geometry fallback |
| `querylog.py` | parse and validate the log, embed, hit counting |
| `shrink/run.py` | query source log/generated, hit-rate column |
| `cli.py`, `config.py`, `preflight.py` | flags, config sections, download/remote/time checks |
| `tests/fixtures/stub_models.py` | stub embedder (lookup from fixture texts to stored vectors, question text to question vectors) and stub writer (fixed questions) for CI |

## Tasks (test-first; each ends green and committed)

1. **Embedder interface, presets, template, stub embedder.** Tests: preset by model name; prefixes applied; template fills metadata fields; stub returns fixture vectors.
2. **Verification gate.** Tests with stub embedders:
   - the correct one passes;
   - a "wrong model" (rotated vectors) fails;
   - a template mismatch (different text in) fails with the template hint;
   - `--trust-embedder` labels results;
   - no stored text → unverified;
   - the vector checks still run after a failure.
3. **sentence-transformers backend.** Unit tests with a tiny fake model; a real-model test gated on the SciFact cache (bge-small verifies against its own stored vectors).
4. **Gemini embedder + remote consent.** Fake client: batching, backoff, task types, `output_dimensionality`, key only from env, the warning shown once, refusal without `--allow-remote`. Check the current `google-genai` API first.
5. **Question writers.** Sentence writer; stub writer; 8-token overlap rejection and single retry; cache hit/miss; resolution order; local writer with a tiny fake generator; Gemini writer with a fake client.
6. **F5 reachability.** On planted fixtures for every metric with the stub embedder and writer:
   - planted unreachable → `unreachable`;
   - crowded-out targets → `crowded out`, with the planted crowders named as culprits;
   - clean chunks ≥ 99% reachable;
   - cause tags (hub, duplicate, too long, boilerplate);
   - geometry fallback and "not measurable" when λ < 1.
7. **Query log.** Parsing and validation errors; vectors vs text; `retrieved_ids`; `unused` labels; Shrink and hubs switch to `query source: log` and the pseudo margin drops.
8. **CLI, config, pre-flight.** CliRunner tests:
   - `--embedder none` fully offline: no network, text checks labelled, vector checks run;
   - a download prompt is declined;
   - `--allow-remote` is required for Gemini;
   - exit code 2 only for text-only requests with a failed gate.
9. **SciFact (manual, local).**
   - `scripts/scifact.py`: add e5-small-v2 with and without prefixes at 256 tokens. Test: hit@10 against SciFact relevance judgments, with prefix > without.
   - Real verification-gate tests: bge passes on its own vectors; e5 on bge vectors fails; template mismatch fails.
   - `scripts/bench_writers.py`: 3 candidates × 200 SciFact chunks (those with real test queries). Measures seconds per question; own-question hit@10 (bge-small); rate of copied spans (≥ 8 tokens) and word overlap with the chunk; side-by-side with the real SciFact queries' hit@10. Picks the default: best hit@10 among writers that rarely copy, weighed against speed. Results go to `docs/benchmarks.md`.
10. **Docs and release.** SPEC/README updates, lint, full suite on 3.10–3.12, commit, push.

## Risks and notes

- LLM generation on this laptop's CPU is slow and varies with power state (Phase 3: battery halved the speed). Benchmarks run plugged in, with Discord closed.
- A question writer that copies the text makes chunks look reachable. Mitigated by the 8-token rejection, the overlap metric in the benchmark, and the `optimistic lower bound` label for the sentence writer.
- Gemini free tier: text may be used by Google and read by humans. One-time warning, `--allow-remote` required, local writer by default.
- Model downloads are user resources: each goes through the pre-flight with its size shown.
- New extras keep the core light: `st`, `local`, `gemini`.

## Decisions made while building

- **A query log does not replace own questions.** It drives hubs and Shrink (`query source: log`) and the *unused* label; F5 still gets its questions from the writer chain.
- **Fallback is per chunk.** A writer that fails to load, or hits its daily quota part-way, hands the remaining chunks to the next writer; questions already written stay cached (`.smolvec/cache/questions.jsonl`, written batch by batch). The report counts questions per writer; any sentence-writer questions make the result `optimistic lower bound`.
- **Gemini rate limits.** Free-tier numbers are not published per model any more, so: a client-side limit (`requests_per_minute = 10`, configurable), the server's `retryDelay` on 429, exponential backoff on 5xx (max 5 retries), and an immediate stop on a daily-quota (`PerDay`) error. Ten chunks per request (JSON array out) cut 500 questions to ~50 requests.
- **`[embedder] kind = "auto"`** uses the model the snapshot recorded (`st:<model>`), else `none`; nothing is downloaded unless the user names a model, and a download is confirmed with its size first.
- **`--text-only`** added: the only case where a failed verification gate exits with code 2.
- **Verification gate on real data** (SciFact, bge-small): correct setup median cosine 1.000; leaving out the title drops it only to 0.989, just under 0.99, and the gate then suggests `document_template = "{title}
{text}"` (whitespace between title and text makes no difference to the tokenizer). The 0.99 threshold is therefore not loose.
- **e5 acceptance:** e5-small-v2 hit@10 on SciFact test queries: **0.827 with prefixes, 0.800 without**.
- **Confidence:** sentence-writer findings are `low`; LLM or log questions are `high` only when the chunk scores ≥ 0.05 (cosine; relative otherwise) below the cut-off, else `medium`.
- **Shrink** takes generated or log queries; with them the pseudo margin is dropped (sentence-writer questions keep it), and every row gets the own-question hit@10.
