# Phase 5: Staleness, diff and gate (plan record)

Owner approved the plan on 2026-12-07.

**Goal (SPEC §9 Phase 5, §5.4 F6/F7, §7):** `smolvec manifest`; F6 stale / orphan / missing chunks against a source manifest; F7 `smolvec diff` of two snapshots (id or content-hash matching); `--gate` exit codes for CI.

**Acceptance (SPEC):**
- Planted stale / orphan / missing cases are found.
- A diff of identical snapshots shows zero changes.
- Content-hash matching recovers ≥ 99% of re-chunked pairs.
- The gate fails on a planted regression.

**Owner decisions (2026-12-07):**
- No `content_hash_field` → stale is reported as `unknown`; orphan and missing still run. No re-reading of source files.
- `smolvec diff` runs the vector checks on both snapshots itself (time shown in the pre-flight).
- Gate: a threshold that can't be measured is shown as `not measured` and passes; `--strict` makes it fail.

## F6 Stale / orphan / missing (`checks/staleness.py`)

Inputs: the snapshot's metadata, `[source] source_id_field` (default `source`) and `content_hash_field`, and a manifest.

- **Manifest** (`manifest.py`): `{source_id: content_hash}`. Read from JSON (`{"id": "hash"}`), JSONL (`{"source": ..., "hash": ...}` per line) or CSV (`source,hash` columns). Written by `smolvec manifest ./docs --out manifest.json`: walks the folder (skips hidden files and `.smolvec/`), `source_id` = path relative to the folder with `/` separators, `hash` = sha256 of the file bytes (first 16 hex chars, like the fixture). Large folders: pre-flight shows file count and total size.
- **Source id matching.** Pipelines store ids differently (`docs/a.md`, `./docs/a.md`, `C:\docs\a.md`, `a.md`). Match exactly; otherwise normalise (slashes, leading `./`, case on Windows) and match on the longest unique path suffix. The report gives the match rate and examples of unmatched ids. Below 50% matched, F6 says the ids don't line up and stops (no orphan flood).
- **Labels** (one finding per source, chunk ids listed):
  - **orphan**: chunk's source not in the manifest → delete its chunks (`fixes/delete_orphans.json` with chunk ids; never run by smolvec).
  - **stale**: stored `content_hash_field` ≠ manifest hash → re-index that source.
  - **missing**: in the manifest, no chunks → index it.
  - Chunks without a source id: counted, not flagged.
- **Without `content_hash_field`, staleness can't be measured** (we can't know what the source looked like at index time). Report `stale: unknown (set content_hash_field)`; orphan and missing still work.
- Confidence: high for exact id matches, medium for suffix matches.
- Within mode: orphan/stale counts are scaled estimates; **missing is not reported** (a source can look missing only because its chunks weren't sampled).
- `smolvec check --manifest manifest.json` runs F6 with the other checks.

## F7 Diff (`diff.py`, `smolvec diff A B`)

1. **Matching.** By id first. If fewer than 50% of ids match and both snapshots have text: match by `sha256(normalised text)` (lowercase, collapsed whitespace); duplicate texts matched in order. Report method, matched count, rate.
2. **Changes:** added, removed, changed (same id, vector cosine < 0.999 or text changed), unchanged. Model changed? (`embedding_model` differs, or dims differ, or median cosine of matched unchanged-text pairs < 0.9) → vector-to-vector comparison is skipped and said so.
3. **Neighbour overlap** for shared chunks: the same query sample (id-hash `query:` salt over matched chunks, default 1,000), exact top-10 in A and in B, translated to matched ids. Tolerance-aware overlap like Shrink (a neighbour counts if its score in B is within ε of B's 10th). Report mean, p10, p50 and the share of queries below 0.5.
4. **Check deltas:** runs the vector checks on both snapshots (pre-flight shows the time for two) and reports hub / duplicate / broken / mixed-model count changes, with the new hubs named. With `--embedder` (and questions), the own-question hit rate in A and B on the same sampled matched chunks, reusing the question cache.
5. Output: console table, `--json`, and a short markdown summary (for a PR comment).

## Gate (`smolvec diff --gate`)

Exit 1 when any configured threshold is crossed, 0 otherwise. Thresholds from flags or `[gate]` in `smolvec.toml`:

| Setting | Default | Meaning |
|---|---|---|
| `max_hit_drop` | 0.02 | own-question hit rate may drop at most 2 points (only if measured) |
| `min_overlap` | 0.90 | mean neighbour overlap of shared chunks (skipped if the model changed) |
| `max_new_hubs` | 10 | bad hubs in B not in A |
| `max_new_duplicates` | 0.01 | duplicate-rate increase |
| `max_new_broken` | 0 | broken vectors added |

The output lists each threshold, its value and pass/fail. A threshold that couldn't be measured is shown as `not measured` and never fails the gate (no false alarms), unless `--strict`.

## Modules

| Module | Responsibility |
|---|---|
| `manifest.py` | build from a folder, read JSON/JSONL/CSV, id normalisation and suffix matching |
| `checks/staleness.py` | F6 labels, findings, delete-list file |
| `diff.py` | matching, change counts, neighbour overlap, check deltas, gate evaluation |
| `cli.py`, `config.py` | `manifest`, `diff` commands, `check --manifest`, `[gate]` section |
| `tests/fixtures/synthetic.py` | add stored `content_hash` metadata; helpers for a re-ided ("re-chunked") copy and a planted regression |

## Tasks (test-first; each ends green and committed)

1. **Manifest.** Build from a temp folder (hashes, relative ids, hidden files skipped); read JSON/JSONL/CSV; malformed input errors name the line; id normalisation and suffix matching.
2. **F6.** Planted stale/orphan/missing found exactly on every metric (fixture gains `content_hash` metadata); no content hash → stale `unknown`; low match rate → stop with explanation; within mode drops `missing`; delete list written.
3. **Diff matching.** Identical snapshots → zero changes, overlap 1.0; re-ided copy matched by content hash ≥ 99%; added/removed/changed counted exactly on a planted edit.
4. **Neighbour overlap + model change.** Overlap 1.0 on identical; drops on a planted perturbation; rotated vectors (model change) → vector comparison skipped and labelled.
5. **Check deltas + gate.** Plant a regression (add hubs + duplicates in B) → gate exits 1 naming the thresholds; identical → exit 0; unmeasured thresholds don't fail.
6. **CLI + config.** `smolvec manifest`, `smolvec diff [--gate] [--json]`, `check --manifest`, `[gate]` section; CliRunner tests.
7. **Docs.** SPEC/README, plan decisions, full suite on 3.10–3.12, push.

## Out of scope here

- The GitHub Action wrapper (`action/`, SPEC §10 packaging): Phase 7, with the release.
- F6 for Pinecone metadata limits: works on whatever the snapshot stored.

## Estimate

About 3–4 hours of work, no downloads or paid calls. Diff runs the vector checks twice, so its time is shown in the pre-flight (two `check` runs, ~1.5 min at 200k × 768).

## Decisions made while building

- **Identical vectors are unchanged even when broken.** NaN and zero vectors have no cosine, so the diff first compares rows exactly; only differing rows get a cosine.
- **Model change** is detected from different dims, different recorded `embedding_model`, or a median cosine < 0.9 between matched chunks with unchanged text. Overlap and vector "changed" counts are then skipped (gate shows `not measured`).
- **Neighbour overlap is tolerance-aware like Shrink:** an A neighbour counts if its score in B is within ε of B's 10th score.
- **Diff hit rates** (`--embedder`) run the own-question test on the *same* matched chunks in A and B (question cache reused), so the two numbers are comparable.
- `--markdown FILE` writes the PR-comment summary; the GitHub Action that posts it comes in Phase 7.
- **Local question writer time budget** (owner decision 2026-12-07, CPU-only laptops are the normal case): with a local LLM writer the reachability sample is as many chunks as fit in `[questions] local_budget_minutes` (15), at least `local_min_chunks` (200), at most `[sample] reachability_chunks` (500). On the owner's laptop (Qwen 0.5B, ~5 s/question) that is 200 chunks, ~18 min; GPU machines get the full 500. Gemini and query logs keep 500. The report notes the reduced sample.
