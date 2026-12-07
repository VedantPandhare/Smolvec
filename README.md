# SmolVec

A read-only checkup for vector databases used in RAG. It shows how far you can **shrink** your index without losing retrieval quality, and finds the chunks that are broken, duplicated, stale, crowded out or impossible to retrieve.

> **Status:** early development (Phase 3). Snapshots, the vector-only checks and Shrink work; text checks and the HTML report are coming. See [SPEC.md](SPEC.md) for the design.

## Try it

```bash
pip install "smolvec[chroma]"      # or [qdrant], [pgvector], [pinecone]
smolvec init                       # writes smolvec.toml, adds .smolvec/ to .gitignore
# edit [source] in smolvec.toml (Chroma folder, Qdrant URL, or .npy files)
smolvec snapshot                   # read-only copy into .smolvec/snapshots/
smolvec check <snapshot-name>      # broken vectors, duplicates, hubs, mixed models, Shrink
smolvec shrink <snapshot-name>     # Shrink only: how small can the index get?
```

`smolvec check` adds `--json out.json` for machine-readable results and `--full-dedup` to list every duplicate pair, not only the estimated rate. Every finding carries its evidence and a confidence level.

**Shrink** tries fewer dimensions × float32 / float16 / int8 / binary × rescoring, and measures how many of each query's exact top-10 results every setting keeps. It recommends the cheapest setting that keeps 95% (`--target-overlap`), and writes config files for Qdrant, pgvector, FAISS or Pinecone to `.smolvec/reports/<snapshot>/fixes/`. You review and apply them; smolvec never changes your database.

Before reading anything, `smolvec snapshot` shows a pre-flight estimate of disk, memory and time, and asks first if the run is large. Secrets come only from environment variables (`QDRANT_API_KEY`, `DATABASE_URL`, `PINECONE_API_KEY`). Pinecone reads cost money: smolvec estimates the read units first, asks before reading, and never goes over `[pinecone] max_read_units`.

Speed: about 40 s for 200k × 768 chunks and 3.5 min for 1M × 768 on a laptop ([benchmarks](docs/benchmarks.md)).

## Development

```bash
uv sync
uv run pytest
uv run ruff check
uv run ruff format --check
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
