<p align="center">
  <img src="https://raw.githubusercontent.com/VedantPandhare/Smolvec/main/docs/images/banner.svg" alt="SmolVec: a read-only checkup for the vector database behind your RAG" width="100%">
</p>

<p align="center">
  <a href="https://github.com/VedantPandhare/Smolvec/actions/workflows/ci.yml"><img src="https://github.com/VedantPandhare/Smolvec/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-e8794a?labelColor=1a1918" alt="Python 3.10+">
  <a href="https://github.com/VedantPandhare/Smolvec/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-e8794a?labelColor=1a1918" alt="License: Apache-2.0"></a>
  <a href="https://pypi.org/project/smolvec/"><img src="https://img.shields.io/pypi/v/smolvec?color=e8794a&labelColor=1a1918" alt="PyPI version"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#on-your-own-index">Your index</a> ·
  <a href="#what-it-checks">Checks</a> ·
  <a href="#in-claude-code-and-other-mcp-clients">MCP</a> ·
  <a href="#in-ci-fail-a-pull-request-when-the-index-got-worse">CI</a> ·
  <a href="https://github.com/VedantPandhare/Smolvec/blob/main/docs/benchmarks.md">Benchmarks</a>
</p>

---

**SmolVec** is a read-only checkup for the vector database behind your RAG. It shows how far you can **shrink** your index without losing retrieval quality, and finds the chunks that are broken, duplicated, stale, crowded out or impossible to retrieve.

- **Never writes to your database.** It reads a snapshot. Fixes come out as files you review and apply yourself.
- **Evidence for every finding.** Each one carries a confidence level; when in doubt, SmolVec stays quiet rather than raise a false alarm.
- **Runs on a laptop.** About 40 s for 200k × 768 chunks, 3.5 min for 1M × 768, on CPU.
- **Works where you work.** CLI, offline HTML report, GitHub Action, MCP server and Claude Code plugin.

On SciFact, Shrink found that **int8 makes the index 4× smaller while keeping 100% of each query's top-10 results**, for both models tested ([benchmarks](https://github.com/VedantPandhare/Smolvec/blob/main/docs/benchmarks.md)).

> **Status:** 0.1.1. Snapshots, the vector-only checks, Shrink, the own-question test, staleness, snapshot diff with a CI gate and GitHub Action, the HTML report, the MCP server and the Claude Code plugin all work. See [SPEC.md](https://github.com/VedantPandhare/Smolvec/blob/main/SPEC.md) for the design and [CHANGELOG.md](https://github.com/VedantPandhare/Smolvec/blob/main/CHANGELOG.md) for what's in each version.

## Quickstart

A report in about a minute:

```bash
pip install smolvec        # or run without installing: uvx smolvec demo
smolvec demo
```

`smolvec demo` downloads a ready-made index (10 MB, checksum verified), checks it and opens the report. The index is SciFact (5,183 scientific abstracts, CC BY-NC 2.0), embedded with `BAAI/bge-small-en-v1.5`, with problems planted on purpose: duplicate copies, broken vectors, a block from a "second model", and a source manifest with removed, changed and new files. On a laptop CPU, a fresh install plus the demo takes under a minute. [What is planted](https://github.com/VedantPandhare/Smolvec/blob/main/docs/demo-data.md).

Offline? Download the zip from the [`demo-data-v1` release](https://github.com/VedantPandhare/Smolvec/releases/tag/demo-data-v1) and run `smolvec demo --from-file smolvec-demo-scifact-v1.zip`.

![Summary: one card per check with its status and key number](https://raw.githubusercontent.com/VedantPandhare/Smolvec/main/docs/images/report-summary.png)

<table>
  <tr>
    <td width="50%"><img src="https://raw.githubusercontent.com/VedantPandhare/Smolvec/main/docs/images/report-findings.png" alt="Duplicates tab: near-duplicate groups with cosine, keeper and fix"></td>
    <td width="50%"><img src="https://raw.githubusercontent.com/VedantPandhare/Smolvec/main/docs/images/report-shrink.png" alt="Shrink tab: memory against overlap@10 for 30 settings"></td>
  </tr>
  <tr>
    <td>Each check has a tab with its findings: the evidence, a confidence level, the fix, the chunk ids and a preview of their text.</td>
    <td>Shrink plots memory against how many of the exact top-10 results each compressed setting keeps, and marks the recommendation.</td>
  </tr>
</table>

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

| Source | Install |
|---|---|
| Chroma | `pip install "smolvec[chroma]"` |
| Qdrant | `pip install "smolvec[qdrant]"` |
| pgvector | `pip install "smolvec[pgvector]"` (read-only transactions) |
| Pinecone | `pip install "smolvec[pinecone]"` (read units estimated and capped) |
| NumPy | `.npy` files, no extra needed |

### The report

`smolvec check` writes the following into `.smolvec/reports/<snapshot>/` (or `--out`):

| File | What it is |
|---|---|
| `report.html` | One offline file with no scripts and no network access. |
| `report.json` | The same content, versioned ([schema v1](https://github.com/VedantPandhare/Smolvec/blob/main/src/smolvec/report/schema_v1.json)), for CI and tools. |
| `fixes/delete_ids.txt` | Orphan chunks, and the extra copies of chunks with identical text. |
| `fixes/reembed_ids.txt` | Broken vectors and stale chunks. |
| `fixes/` configs | Compression settings for Qdrant, pgvector, FAISS or Pinecone. |

Only high-confidence findings go into the fix lists. Near-duplicates and hubs stay advice. The report includes short previews of flagged chunks' text: use `--no-text` for a report without them, or `smolvec report report.json --no-text --out shared/` for a copy to share. Add `--open` to open the report when done, `--json FILE` to write a copy of report.json elsewhere, and `--full-dedup` to list every duplicate pair, not only the estimated rate.

## What it checks

| Check | Finds | Needs |
|---|---|---|
| **Shrink** | The cheapest dimension cut and precision (float16, int8, binary, with rescoring) that keeps your top-10 results | Vectors |
| **Duplicates** | Exact and near-duplicate chunks | Vectors (+ text for exact copies) |
| **Broken vectors** | NaN/Inf, zero or near-zero norm, norm outliers | Vectors |
| **Hubs** | Chunks that show up in the results of unrelated queries | Vectors |
| **Mixed models** | A block of vectors from a different embedding model | Vectors |
| **Reachability** | Chunks their own question can't find (*unreachable*) or finds too low (*crowded out*) | Text + embedder |
| **Staleness** | Orphan, stale and missing chunks against your source files | Manifest |
| **Diff** | What changed between two snapshots, and whether results got worse | Two snapshots |

<details>
<summary><b>Shrink</b>: how small can the index get?</summary>

<br>

Shrink tries fewer dimensions × float32 / float16 / int8 / binary × rescoring, and measures how many of each query's exact top-10 results every setting keeps. It recommends the cheapest setting that keeps 95% (`--target-overlap`), and writes config files for Qdrant, pgvector, FAISS or Pinecone to `.smolvec/reports/<snapshot>/fixes/`. You review and apply them; SmolVec never changes your database. Its numbers match FAISS within 0.005 for float16 and int8 ([benchmarks](https://github.com/VedantPandhare/Smolvec/blob/main/docs/benchmarks.md)).

</details>

<details>
<summary><b>Reachability</b>: does each chunk's own question find it?</summary>

<br>

500 sampled chunks each get a question, embedded with the model that built your index (`--embedder st:<model>`; e5/bge/nomic prefixes are applied automatically), and searched over the whole index. Chunks that their question can't find in the top 50 are *unreachable*; found but below the top 10 they are *crowded out*, with the chunks above them and likely causes (hubs, duplicates, boilerplate, very long chunks).

Before any of that, the embedder must reproduce 20 stored vectors (median cosine ≥ 0.99), so a wrong model or prefix can't produce wrong numbers. Questions come from a small local LLM (`pip install "smolvec[local]"`), Gemini (only with `--allow-remote` and `GEMINI_API_KEY`), or the chunk's own sentences (free, labelled *optimistic lower bound*). With `--queries log.jsonl` your real queries drive the hub and Shrink checks and mark chunks nobody retrieves as *unused*. `--embedder none` runs fully offline.

</details>

<details>
<summary><b>Staleness</b>: does the index still match your files?</summary>

<br>

Compares the index with your source files: chunks whose file is gone (*orphan*, listed in `fixes/delete_ids.txt` for you to delete), chunks indexed from an older version of the file (*stale*; needs `content_hash_field`), and files never indexed (*missing*).

</details>

<details>
<summary><b>Diff</b>: what changed between two snapshots?</summary>

<br>

Shows added, removed and changed chunks (matched by id, or by text after re-chunking), how much each shared chunk's top-10 moved, and new hubs, duplicates or broken vectors. With `--gate` it exits 1 when a `[gate]` limit is crossed, for CI; `--markdown` writes a summary for a pull-request comment.

</details>

## Safe by design

- **Read-only.** Adapters only read; pgvector uses read-only transactions. Fixes are files you run yourself.
- **Asks before it spends.** Before reading anything, `smolvec snapshot` shows a pre-flight estimate of disk, memory and time, and asks first if the run is large. Model downloads and remote calls are listed and confirmed first.
- **Pinecone costs are capped.** SmolVec estimates the read units first, asks before reading, and never goes over `[pinecone] max_read_units`.
- **Secrets only from environment variables** (`QDRANT_API_KEY`, `DATABASE_URL`, `PINECONE_API_KEY`, `GEMINI_API_KEY`), never flags, never in logs or reports.

## In Claude Code (and other MCP clients)

```text
/plugin marketplace add VedantPandhare/Smolvec
/plugin install smolvec@smolvec
```

Then ask "check my Chroma collection docs". The plugin runs the SmolVec MCP server and adds the `/index-checkup` and `/shrink` skills. Costly steps return an estimate first, and the assistant asks you before it confirms them. No tool writes to your database. Remote models stay off unless you set `[questions] allow_remote = true` yourself.

For other MCP clients, run `smolvec mcp` over stdio (`pip install "smolvec[mcp]"`). Tools and rules: [docs/mcp.md](https://github.com/VedantPandhare/Smolvec/blob/main/docs/mcp.md).

## In CI: fail a pull request when the index got worse

Take a snapshot before and after re-indexing, then let the GitHub Action compare them against the `[gate]` limits in `smolvec.toml`. It writes a summary to the job page and, optionally, a PR comment.

```yaml
- uses: VedantPandhare/Smolvec/action@v0.1.1
  with:
    snapshot-a: before
    snapshot-b: after
    comment: "true"        # needs permissions: pull-requests: write
```

Inputs, outputs and limits: [action/README.md](https://github.com/VedantPandhare/Smolvec/blob/main/action/README.md).

## Development

```bash
uv sync
uv run pytest
uv run ruff check
uv run ruff format --check
```

## License

Apache-2.0. See [LICENSE](https://github.com/VedantPandhare/Smolvec/blob/main/LICENSE) and [NOTICE](https://github.com/VedantPandhare/Smolvec/blob/main/NOTICE).
