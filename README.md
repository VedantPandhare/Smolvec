# SmolVec

A read-only checkup for vector databases used in RAG. It shows how far you can **shrink** your index without losing retrieval quality, and finds the chunks that are broken, duplicated, stale, crowded out or impossible to retrieve.

> **Status:** early development (Phase 5). Snapshots, the vector-only checks, Shrink, the own-question test, staleness and snapshot diff with a CI gate work; the HTML report is coming. See [SPEC.md](SPEC.md) for the design.

## Try it

```bash
pip install "smolvec[chroma]"      # or [qdrant], [pgvector], [pinecone]
smolvec init                       # writes smolvec.toml, adds .smolvec/ to .gitignore
# edit [source] in smolvec.toml (Chroma folder, Qdrant URL, or .npy files)
smolvec snapshot                   # read-only copy into .smolvec/snapshots/
smolvec check <snapshot-name>      # broken vectors, duplicates, hubs, mixed models, reachability, Shrink
smolvec shrink <snapshot-name>     # Shrink only: how small can the index get?
smolvec manifest ./docs            # hash your source files -> manifest.json
smolvec check <snapshot> --manifest manifest.json   # + stale / orphan / missing chunks
smolvec diff <old> <new> --gate    # what changed; exit 1 if results got worse
```

`smolvec check` adds `--json out.json` for machine-readable results and `--full-dedup` to list every duplicate pair, not only the estimated rate. Every finding carries its evidence and a confidence level.

**Shrink** tries fewer dimensions × float32 / float16 / int8 / binary × rescoring, and measures how many of each query's exact top-10 results every setting keeps. It recommends the cheapest setting that keeps 95% (`--target-overlap`), and writes config files for Qdrant, pgvector, FAISS or Pinecone to `.smolvec/reports/<snapshot>/fixes/`. You review and apply them; smolvec never changes your database.

**Reachability** asks: does each chunk's own question find it? 500 sampled chunks each get a question, embedded with the model that built your index (`--embedder st:<model>`; e5/bge/nomic prefixes are applied automatically), and searched over the whole index. Chunks that their question can't find in the top 50 are *unreachable*; found but below the top 10 they are *crowded out*, with the chunks above them and likely causes (hubs, duplicates, boilerplate, very long chunks). Before any of that, the embedder must reproduce 20 stored vectors (median cosine ≥ 0.99), so a wrong model or prefix can't produce wrong numbers. Questions come from a small local LLM (`pip install "smolvec[local]"`), Gemini (only with `--allow-remote` and `GEMINI_API_KEY`), or the chunk's own sentences (free, labelled *optimistic lower bound*). With `--queries log.jsonl` your real queries drive the hub and Shrink checks and mark chunks nobody retrieves as *unused*. `--embedder none` runs fully offline.

**Staleness** compares the index with your source files: chunks whose file is gone (*orphan*, listed in `fixes/delete_orphans.json` for you to delete), chunks indexed from an older version of the file (*stale*; needs `content_hash_field`), and files never indexed (*missing*). **Diff** compares two snapshots: added, removed and changed chunks (matched by id, or by text after re-chunking), how much each shared chunk's top-10 moved, and new hubs, duplicates or broken vectors. With `--gate` it exits 1 when a `[gate]` limit is crossed, for CI; `--markdown` writes a summary for a pull-request comment.

Before reading anything, `smolvec snapshot` shows a pre-flight estimate of disk, memory and time, and asks first if the run is large. Secrets come only from environment variables (`QDRANT_API_KEY`, `DATABASE_URL`, `PINECONE_API_KEY`, `GEMINI_API_KEY`). Model downloads and remote calls are listed and confirmed first. Pinecone reads cost money: smolvec estimates the read units first, asks before reading, and never goes over `[pinecone] max_read_units`.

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
