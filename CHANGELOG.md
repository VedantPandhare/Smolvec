# Changelog

All notable changes to SmolVec. Versions follow [semantic versioning](https://semver.org/).

## [0.1.1] - 2026-12-24

The first version on PyPI. The checks and their results are the same as in 0.1.0.

- Every option of `smolvec snapshot` and `smolvec diff` now has help text.
- New README, with links and images that also work on the PyPI page.
- The source archive contains only the package, not the tests, docs or scripts.

## [0.1.0] - 2026-12-10

The first release. SmolVec is a read-only checkup for RAG vector databases. It never writes to
your database: fixes come out as files you review and apply yourself.

### Sources
- Local files (`.npy`, `.parquet`, JSONL), Chroma, Qdrant, pgvector (read-only transactions)
  and Pinecone. Pinecone supports serverless vector indexes, with a read-unit estimate and a
  hard `max_read_units` budget cap.
- Snapshots copy the index to `.smolvec/`, either in full or as a labelled random sample. A
  pre-flight check shows time, disk, memory, downloads and read units before anything runs.

### Checks (`smolvec check`)
- Broken vectors: NaN, Inf, zero, and norm outliers.
- Exact and near duplicates, with a rate and a 95% interval.
- Bad hubs, meaning chunks that crowd into unrelated results.
- A possible second embedding model mixed into the index.
- Reachability: chunks their own questions can't find, with the likely cause. The questions
  come from a local model, a sentence-based writer or Gemini, and Gemini is used only if you
  allow it.
- Staleness against a manifest of your source documents: orphan, stale and missing sources.
- Every finding carries its evidence and a confidence level.

### Shrink (`smolvec shrink`)
- Measures how far the index can be compressed (float16, int8, binary, fewer dimensions, with
  oversampling) while still returning the same results.
- Writes a recommended setting and config files for Qdrant, pgvector, FAISS and Pinecone.

### Over time (`smolvec diff`)
- Compares two snapshots: what changed, model changes, neighbour overlap and check deltas.
- A configurable gate for CI, with a GitHub Action (`action/`) that posts the summary.

### Output
- An offline `report.html` and a `report.json` (schema v1).
- `delete_ids.txt` and `reembed_ids.txt`, built from high-confidence findings only.
- `smolvec report` re-renders a report, for example a copy without chunk text.
- `smolvec demo`: SciFact with planted problems. It takes about a minute, and `--from-file`
  works offline.

### Assistants
- `smolvec mcp`: an MCP server with seven tools. Costly tools return an estimate until they
  are confirmed, secrets are scrubbed from errors, and remote models are allowed only through
  your config.
- A Claude Code plugin with `/index-checkup` and `/shrink`, installable from this repo's
  marketplace.

### Known limits
- Pinecone document indexes (indexes created with a schema) are refused with a clear message.
  Support is planned.
- Pod-based Pinecone indexes can't list ids: export them to files instead.
