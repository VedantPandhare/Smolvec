# SmolVec

A read-only checkup for vector databases used in RAG. It shows how far you can **shrink** your index without losing retrieval quality, and finds the chunks that are broken, duplicated, stale, crowded out or impossible to retrieve.

> **Status:** 0.1.0. Snapshots, the vector-only checks, Shrink, the own-question test, staleness, snapshot diff with a CI gate and GitHub Action, the HTML report, the MCP server and the Claude Code plugin work. See [SPEC.md](SPEC.md) for the design and [CHANGELOG.md](CHANGELOG.md) for what's in each version.

## Quickstart: a report in about a minute

```bash
pip install smolvec        # or run without installing: uvx smolvec demo
smolvec demo
```

`smolvec demo` downloads a ready-made index (10 MB, checksum verified), checks it and opens the report. The index is SciFact (5,183 scientific abstracts, CC BY-NC 2.0), embedded with `BAAI/bge-small-en-v1.5`, with problems planted on purpose: duplicate copies, broken vectors, a block from a "second model", and a source manifest with removed, changed and new files. On a laptop CPU, a fresh install plus the demo takes under a minute. [What is planted](docs/demo-data.md). Offline? Download the zip from the [`demo-data-v1` release](https://github.com/VedantPandhare/Smolvec/releases/tag/demo-data-v1) and run `smolvec demo --from-file smolvec-demo-scifact-v1.zip`.

![Summary: one card per check with its status and key number](docs/images/report-summary.png)

Each check has a tab with its findings: the evidence, a confidence level, the fix, the chunk ids and a preview of their text.

![Duplicates tab: near-duplicate groups with cosine, keeper and fix](docs/images/report-findings.png)

Shrink shows memory against how many of the exact top-10 results each compressed setting keeps, and marks the recommendation.

![Shrink tab: memory against overlap@10 for 30 settings](docs/images/report-shrink.png)

## On your own index

```bash
pip install "smolvec[chroma]"      # or [qdrant], [pgvector], [pinecone]
smolvec init                       # writes smolvec.toml, adds .smolvec/ to .gitignore
# edit [source] in smolvec.toml (Chroma folder, Qdrant URL, or .npy files)
smolvec snapshot                   # read-only copy into .smolvec/snapshots/
smolvec check <snapshot-name>      # all checks -> .smolvec/reports/<snapshot>/report.html
smolvec shrink <snapshot-name>     # Shrink only: how small can the index get?
smolvec manifest ./docs            # hash your source files -> manifest.json
smolvec check <snapshot> --manifest manifest.json   # + stale / orphan / missing chunks
smolvec diff <old> <new> --gate    # what changed; exit 1 if results got worse
```

**The report.** `smolvec check` writes the following into `.smolvec/reports/<snapshot>/` (or `--out`):

- `report.html`: one offline file with no scripts and no network access;
- `report.json`: the same content, versioned ([schema v1](src/smolvec/report/schema_v1.json)), for CI and tools;
- `fixes/`: files you review and apply yourself:
  - `delete_ids.txt`: orphan chunks, and the extra copies of chunks with identical text;
  - `reembed_ids.txt`: broken vectors and stale chunks;
  - compression configs.

Only high-confidence findings go into these lists. Near-duplicates and hubs stay advice. The report includes short previews of flagged chunks' text. Use `--no-text` for a report without them, or `smolvec report report.json --no-text --out shared/` for a copy to share. Add `--open` to open the report when done.

`--json FILE` writes a copy of report.json elsewhere, and `--full-dedup` to list every duplicate pair, not only the estimated rate. Every finding carries its evidence and a confidence level.

**Shrink** tries fewer dimensions × float32 / float16 / int8 / binary × rescoring, and measures how many of each query's exact top-10 results every setting keeps. It recommends the cheapest setting that keeps 95% (`--target-overlap`), and writes config files for Qdrant, pgvector, FAISS or Pinecone to `.smolvec/reports/<snapshot>/fixes/`. You review and apply them; smolvec never changes your database.

**Reachability** asks: does each chunk's own question find it? 500 sampled chunks each get a question, embedded with the model that built your index (`--embedder st:<model>`; e5/bge/nomic prefixes are applied automatically), and searched over the whole index. Chunks that their question can't find in the top 50 are *unreachable*; found but below the top 10 they are *crowded out*, with the chunks above them and likely causes (hubs, duplicates, boilerplate, very long chunks). Before any of that, the embedder must reproduce 20 stored vectors (median cosine ≥ 0.99), so a wrong model or prefix can't produce wrong numbers. Questions come from a small local LLM (`pip install "smolvec[local]"`), Gemini (only with `--allow-remote` and `GEMINI_API_KEY`), or the chunk's own sentences (free, labelled *optimistic lower bound*). With `--queries log.jsonl` your real queries drive the hub and Shrink checks and mark chunks nobody retrieves as *unused*. `--embedder none` runs fully offline.

**Staleness** compares the index with your source files: chunks whose file is gone (*orphan*, listed in `fixes/delete_ids.txt` for you to delete), chunks indexed from an older version of the file (*stale*; needs `content_hash_field`), and files never indexed (*missing*). **Diff** compares two snapshots: added, removed and changed chunks (matched by id, or by text after re-chunking), how much each shared chunk's top-10 moved, and new hubs, duplicates or broken vectors. With `--gate` it exits 1 when a `[gate]` limit is crossed, for CI; `--markdown` writes a summary for a pull-request comment.

Before reading anything, `smolvec snapshot` shows a pre-flight estimate of disk, memory and time, and asks first if the run is large. Secrets come only from environment variables (`QDRANT_API_KEY`, `DATABASE_URL`, `PINECONE_API_KEY`, `GEMINI_API_KEY`). Model downloads and remote calls are listed and confirmed first. Pinecone reads cost money: smolvec estimates the read units first, asks before reading, and never goes over `[pinecone] max_read_units`.

Speed: about 40 s for 200k × 768 chunks and 3.5 min for 1M × 768 on a laptop ([benchmarks](docs/benchmarks.md)).

## In Claude Code (and other MCP clients)

```text
/plugin marketplace add VedantPandhare/Smolvec
/plugin install smolvec@smolvec
```

Then ask "check my Chroma collection docs". The plugin runs the smolvec MCP server and adds the `/index-checkup` and `/shrink` skills. Costly steps return an estimate first, and the assistant asks you before it confirms them. No tool writes to your database. Remote models stay off unless you set `[questions] allow_remote = true` yourself. For other MCP clients, run `smolvec mcp` over stdio (`pip install "smolvec[mcp]"`). Tools and rules: [docs/mcp.md](docs/mcp.md).

## In CI: fail a pull request when the index got worse

Take a snapshot before and after re-indexing, then let the GitHub Action compare them against the `[gate]` limits in `smolvec.toml`. It writes a summary to the job page and, optionally, a PR comment.

```yaml
- uses: VedantPandhare/Smolvec/action@v0.1.0
  with:
    snapshot-a: before
    snapshot-b: after
    comment: "true"        # needs permissions: pull-requests: write
```

Inputs, outputs and limits: [action/README.md](action/README.md).

## Development

```bash
uv sync
uv run pytest
uv run ruff check
uv run ruff format --check
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
