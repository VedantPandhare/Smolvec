# MCP server and Claude Code plugin

## Install

**Claude Code plugin.** It bundles the MCP server and the `/index-checkup` and `/shrink`
skills:

```text
/plugin marketplace add VedantPandhare/Smolvec
/plugin install smolvec@smolvec
```

The plugin starts the server with `uvx`. Until the PyPI release it installs from GitHub:

```text
uvx --from "smolvec[mcp,chroma,qdrant,pgvector,pinecone] @ git+https://github.com/VedantPandhare/Smolvec" smolvec mcp
```

The first start downloads about 300 MB, all database adapters included. uv caches it after
that.

**Any other MCP client** (Claude Desktop, Cursor, …): install `smolvec[mcp]` plus your
database's extra, then run `smolvec mcp` over stdio from your project folder. The server
reads `smolvec.toml` and `.smolvec/` there.

## Tools

| Tool | What it does | Costly (needs `confirm`) |
|---|---|---|
| `list_snapshots()` | Local snapshots, and whether each has a report | no |
| `take_snapshot(config, collection, mode, name, confirm)` | Reads the `[source]` from smolvec.toml into a snapshot, read-only | yes |
| `run_checkup(snapshot, config, sample_queries, manifest, embedder, text_only, include_text_in_report, confirm)` | All checks; writes report.html, report.json and fixes/ | yes |
| `recommend_compression(snapshot, target_overlap, sample_queries, config, confirm)` | Shrink only: the recommendation and config files | yes |
| `diff_snapshots(a, b, config, confirm)` | What changed between two snapshots, and the `[gate]` verdict | yes |
| `get_findings(snapshot, check, limit, include_text)` | Findings from the last checkup, most confident first | no |
| `explain_chunk(snapshot, chunk_id, include_text)` | One chunk's findings, its 10 nearest neighbours, and the likely causes | no |

## Rules the server enforces

- **Read-only.** No tool writes to the vector database. Fixes are files the user reviews
  and applies.
- **Estimate first.** A costly tool called without `confirm=true` returns the pre-flight
  estimate (time, disk, memory, model downloads, Pinecone read units) and does nothing else.
  The skills tell the assistant to show the estimate to the user and to confirm only after
  they agree.
- **No secrets in arguments.** Sources come from `smolvec.toml`. Credentials come from
  environment variables (`QDRANT_API_KEY`, `DATABASE_URL`, `PINECONE_API_KEY`,
  `GEMINI_API_KEY`). Error messages are scrubbed of URL passwords and of those variables'
  values.
- **Remote models only on the user's say-so.** Gemini, as embedder or question writer, is
  used only when the user has set `[questions] allow_remote = true` in smolvec.toml. No tool
  argument can turn it on, and `confirm=true` doesn't either.
- **Text reaching the assistant.** `get_findings` and `explain_chunk` return short previews
  (at most 200 characters per chunk), never full chunks. Pass `include_text=false` to get
  ids only.

## End-to-end check (2026-12-08)

The test used a Chroma collection of 2,200 chunks with planted duplicates, hubs, zero
vectors, length outliers and a second-model block, and a `smolvec.toml` pointing at it.
Claude Code ran headless with the plugin loaded from a local copy and only the smolvec
tools allowed. The prompt was "Check my Chroma collection docs with smolvec. I agree to the
estimates in advance…".

The assistant called `take_snapshot` and `run_checkup`, each first without and then with
`confirm`. Its summary named:

- the run details: full mode, 2,198 pseudo-queries, labelled an estimate;
- the 2 zero vectors and 3 length outliers;
- duplicates at 1.1% (CI 0.8–1.7%) in 10 groups;
- the 5 bad hubs;
- the possible second model (100 chunks);
- the int8 Shrink recommendation (75% less memory, overlap@10 100%);
- the fix files with their counts.

It said the database was not changed, and offered to draft an apply script for the user to
run.
