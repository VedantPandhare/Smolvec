# Phase 7: MCP server and Claude Code plugin: plan

SPEC §8 and §9, Phase 7. Status: **approved by the owner 2026-12-08**.

**Goal:**

- `smolvec mcp` runs an MCP server over stdio that exposes the SPEC §8 tools.
- `plugin/` is a Claude Code plugin: the MCP server plus the `/index-checkup` and `/shrink` skills.
- The repo works as a plugin marketplace.

**Acceptance (SPEC §9):**

- From Claude Code, "check my Chroma collection X" produces a summary and the fix files.
- `claude plugin validate` passes. The `claude` CLI 2.1.337 is installed on the laptop.

## Owner decisions (2026-12-08)

1. **Remote calls: only if the config allows them.**
   - The MCP tools have no `allow_remote` parameter.
   - Gemini (question writer or embedder) is used only when the user has set `[questions] allow_remote = true` in `smolvec.toml`. The model can't opt the user in.
2. **Text sent to the AI: short previews.**
   - `get_findings` and `explain_chunk` return the same previews as the report: up to 200 characters, a few chunks per finding.
   - `include_text=false` turns them off.
   - Full chunk text is never returned.
3. **Adapters: all of them.**
   - The plugin starts `uvx --from "smolvec[mcp,chroma,qdrant,pgvector,pinecone]" smolvec mcp`.
   - The first start downloads about 300 MB once; uv caches it after that.
   - Until the PyPI release (Phase 8), the spec points at the GitHub repository: `smolvec[...] @ git+https://github.com/VedantPandhare/Smolvec`.

## Rules every tool follows

These come from CLAUDE.md and SPEC §8.

- **Read-only.** No tool writes to a vector DB. Fixes are files the user runs, and tool results say so.
- **Pre-flight gate on anything costly.** Costly means:
  - long runs (above the CLI's confirmation threshold);
  - model downloads;
  - Pinecone reads, which never exceed `max_read_units`;
  - large disk use.

  Called without `confirm=true`, such a tool returns the pre-flight estimate and does nothing. With `confirm=true`, it runs.
- **Secrets only from environment variables.**
  - Tools take no credentials, URLs with passwords or DSNs.
  - Sources come from `smolvec.toml`. The model may pick the config file path, the collection name and the mode.
  - Errors are scrubbed so no secret reaches the model.
- **Evidence and context.** Every result states the mode, sample sizes, labels and confidence, which come from `report.json`.
- **Progress.** Long tools call `ctx.report_progress`. The blocking work runs in a worker thread so the server stays responsive.

## SDK note

The newest `mcp` Python SDK renamed `FastMCP` to `MCPServer` (`from mcp.server import MCPServer`, `mcp.server.mcpserver.Context`). Task 1 pins whichever version `uv add` resolves, and the tests use its in-memory client.

## Tasks

### Task 1: Server skeleton and read-only tools

**Files:**

- Modify `pyproject.toml`: a new `mcp` extra.
- Create `src/smolvec/mcp_server.py`.
- Modify `cli.py`: add the `smolvec mcp` command.
- Tests: `tests/test_mcp.py`.

**Tools in this task:**

- `list_snapshots()`: name, source, count, dims, metric, mode, created, and whether a report exists.
- `get_findings(snapshot, check=None, limit=20, include_text=True)`: reads `report.json`, sorted by confidence.
- `explain_chunk(snapshot, chunk_id, include_text=True)`:
  - every finding that names the chunk;
  - its exact top-10 neighbours, found with one query against the snapshot;
  - the likely causes, from the reachability cause tags and hub/duplicate membership.

**Tests:**

- Each tool, through the SDK's in-memory client session.
- `include_text=false` returns no text.
- An unknown snapshot or chunk gives a clear error.
- The server starts over stdio from `smolvec mcp`.

### Task 2: Service layer for the costly operations

**Files:**

- Create `src/smolvec/service.py`, moving the plan and run logic out of `cli.py`.
- `cli.py` keeps only prompts and printing.
- Tests: the existing CLI tests stay green, plus `tests/test_service.py`.

**What `service.py` provides:**

- `plan_snapshot`, `plan_check`, `plan_shrink` and `plan_diff` each return an `Estimate`: time, disk, RAM, downloads, Pinecone read units, the remote calls planned, and whether confirmation is needed.
- `run_snapshot`, `run_check`, `run_shrink` and `run_diff` each take a progress callback and return the result paths.

**Why:** the CLI and the MCP server then share one code path, and the pre-flight gate can't be skipped from either side.

### Task 3: Costly tools behind `confirm`

**Files:** `mcp_server.py`. Tests: `tests/test_mcp.py`.

**Tools:**

- `take_snapshot(config="smolvec.toml", collection=None, mode="auto", confirm=False)`.
- `run_checkup(snapshot, sample_queries=None, manifest=None, embedder=None, no_text=False, confirm=False)`: returns a summary (status and headline per check, labels, mode, sample sizes), the paths to `report.html` and `report.json`, and the fix files.
- `recommend_compression(snapshot, target_overlap=0.95, confirm=False)`: the recommendation with its 95% interval, the query source, and the config file paths.
- `diff_snapshots(a, b, confirm=False)`: changes, neighbour overlap, check deltas, and the gate result.

**Tests:**

- Without `confirm`, a tool returns the estimate and writes nothing.
- Pinecone (mocked) is never called past `max_read_units`.
- A model download needs `confirm`.
- With `allow_remote` unset in the config, a Gemini embedder or writer is refused with a message telling the user to set it themselves.
- An error message from a source that contains a URL with a password comes back scrubbed.

### Task 4: Plugin and marketplace

**Files:**

- `plugin/.claude-plugin/plugin.json`
- `plugin/.mcp.json`
- `plugin/skills/index-checkup/SKILL.md`
- `plugin/skills/shrink/SKILL.md`
- `.claude-plugin/marketplace.json` at the repo root, with `{"name": "smolvec", "source": "./plugin"}`

**The skills:**

- **`/index-checkup`:**
  1. Find `smolvec.toml` or help write one.
  2. `take_snapshot`, showing the estimate and asking the user before `confirm=true`.
  3. `run_checkup`.
  4. Read the summary and explain the top issues with their evidence.
  5. Point to the fix files.
  6. Never run deletes or writes.
- **`/shrink`:** `recommend_compression`, then explain the trade-off and show the config file for the user's DB.

**Steps:**

1. Run `claude plugin validate ./plugin` and `claude plugin validate .` (the marketplace).
2. Add a test that the JSON files parse, the names match, and every path they reference exists.

### Task 5: End-to-end check from Claude Code, then docs

1. Build a Chroma collection from the synthetic fixture.
2. Load the plugin with `claude --plugin-dir ./plugin`, or add the local marketplace and install it. The plugin's `.mcp.json` points at the local checkout for this test.
3. Prompt "check my Chroma collection X".
   - Expected: it asks before the costly steps, then gives a summary with the planted problems and the fix file paths.
4. Record the transcript summary in `docs/mcp.md`.
5. Update the README (MCP and plugin sections) and the SPEC (Phase 7 notes).
6. Run lint and the full suite on 3.10–3.12, then commit and push.

## Not in this phase

- Publishing to MCP server directories (Phase 8, with the PyPI release).
- The HTTP transport.
- An `apply_fixes` tool. It will never exist: smolvec does not write to databases.

## Estimate

About 1–1.5 hours of build time, plus a 10-minute test run. Task 2 (the refactor) is the largest part.

## Outcome (2026-12-08)

- All five tasks are built.
- `smolvec.service` now holds the plan and run logic. The CLI keeps its prompts and printing.
- `mcp_server.py` uses SDK 2.3 (`MCPServer`, `ToolError`, `ToolAnnotations`). Long work runs in a worker thread, and its progress goes out as a growing counter with the stage in the message.
- Tests: `tests/test_mcp.py` covers every tool through the in-memory client, plus a stdio launch of `smolvec mcp`. `tests/test_plugin.py` covers the plugin files.
- `claude plugin validate` passes for `./plugin` and for the repo marketplace.
- The headless Claude Code run against a Chroma collection produced the expected summary and the fix files (docs/mcp.md).
- One deviation: Chroma rejects NaN and Inf vectors, so the end-to-end collection had no NaN/Inf rows. Those cases stay covered by the files-source tests.
