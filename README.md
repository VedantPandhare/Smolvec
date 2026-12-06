# SmolVec

A read-only checkup for vector databases used in RAG. It shows how far you can **shrink** your index without losing retrieval quality, and finds the chunks that are broken, duplicated, stale, crowded out or impossible to retrieve.

> **Status:** early development (Phase 1b). Snapshots work; checks and reports are coming. See [SPEC.md](SPEC.md) for the design.

## Try it (snapshots only, so far)

```bash
pip install "smolvec[chroma]"      # or [qdrant], [pgvector], [pinecone]
smolvec init                       # writes smolvec.toml, adds .smolvec/ to .gitignore
# edit [source] in smolvec.toml (Chroma folder, Qdrant URL, or .npy files)
smolvec snapshot                   # read-only copy into .smolvec/snapshots/
```

Before reading anything, `smolvec snapshot` shows a pre-flight estimate of disk, memory and time, and asks first if the run is large. Secrets come only from environment variables (`QDRANT_API_KEY`, `DATABASE_URL`, `PINECONE_API_KEY`). Pinecone reads cost money: smolvec estimates the read units first, asks before reading, and never goes over `[pinecone] max_read_units`.

## Development

```bash
uv sync
uv run pytest
uv run ruff check
uv run ruff format --check
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
