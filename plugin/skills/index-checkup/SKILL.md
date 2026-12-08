---
name: index-checkup
description: Check a RAG vector index (Chroma, Qdrant, pgvector, Pinecone or .npy files) with smolvec. Finds broken, duplicate, stale and unreachable chunks, hubs and mixed embedding models, and says how far the index can be compressed. Use when the user asks to check, audit, debug or clean up a vector database or collection, or asks why retrieval misses chunks.
---

# Index checkup with smolvec

smolvec is read-only. It copies the index into a local snapshot, checks the copy, and writes
a report plus fix files for the user to apply. Use the `smolvec` MCP tools.

## Rules

- Never run a write, delete, re-embed or re-index against the user's database yourself, and
  never claim smolvec changed it. Fixes are files the user reviews and runs:
  `fixes/delete_ids.txt`, `fixes/reembed_ids.txt` and `fixes/compression_config.*`.
- Costly tools (`take_snapshot`, `run_checkup`, `recommend_compression`, `diff_snapshots`)
  first return an estimate. Show it to the user (time, disk, model downloads, Pinecone read
  units) and call again with `confirm: true` only after they agree.
- Credentials stay in environment variables (`QDRANT_API_KEY`, `DATABASE_URL`,
  `PINECONE_API_KEY`, `GEMINI_API_KEY`). Never ask the user to paste a key into the chat or
  into smolvec.toml.
- Remote models (Gemini) are off unless the user set `[questions] allow_remote = true` in
  smolvec.toml themselves. Don't set it for them; explain that it sends chunk text to Google.
- When you report results, always state the mode (full, or within-sample with its p), the
  sample sizes, the labels (for example "query source: pseudo", "optimistic lower bound") and
  each finding's confidence. Prefer saying "possible" over overstating.

## Steps

1. **Find the source.** Look for `smolvec.toml` in the project. If there is none, help the
   user write one: run `smolvec init` in a terminal, then fill in `[source]` (type, path or
   url, collection; `metric` for .npy files). Secrets go in env vars, not the file.
2. **Snapshot.** `list_snapshots` first; reuse a recent snapshot if the user agrees.
   Otherwise `take_snapshot` (optionally with `collection`), show the estimate, then confirm.
3. **Check.** `run_checkup` with the snapshot name, show the estimate, then confirm. Pass
   `manifest` if the user has one (`smolvec manifest ./docs`). For the own-question
   reachability test, `[embedder] kind` must name the model that built the index
   (for example `st:BAAI/bge-small-en-v1.5`); otherwise pass `embedder: "none"`.
4. **Explain.** Start from the summary: one line per check with its status and headline.
   Then `get_findings` for the checks that need attention, and `explain_chunk` for a chunk
   the user asks about. Group what you say by impact:
   - broken vectors and stale or orphan chunks (wrong answers or dead results),
   - duplicates and hubs (crowded result lists),
   - unreachable chunks and possible second models,
   - compression savings (Shrink).
5. **Fixes.** Point to `report.html` and the fix files with their counts. If the user wants
   a script to apply a fix list to their database, draft it for them to review and run
   themselves; don't run it.
