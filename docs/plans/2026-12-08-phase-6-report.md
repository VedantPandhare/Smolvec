# Phase 6: Report: plan

SPEC §5.5 and §9, Phase 6. Status: **approved by the owner 2026-12-08**.

**Goal:** every `smolvec check` writes these files into one folder, by default `.smolvec/reports/<snapshot>/`:

- `report.html`: self-contained and offline;
- `report.json`: schema v1, validated;
- `fixes/`: lists and configs the user runs themselves.

A new user can install smolvec and get a report on the demo dataset in under 5 minutes.

**Acceptance (SPEC §9):**

- The report opens offline.
- The JSON validates against its schema.
- Install to report takes under 5 minutes on the sample dataset.
- In addition, each label in the §5.5 table is produced by a test that plants its condition.

## Owner decisions (2026-12-08)

1. **Text previews: on by default.**
   - Each flagged chunk shows its first ~200 characters, for up to 5 chunks per finding.
   - A banner says the report contains chunk text.
   - `--no-text` writes ids only, so the report can be shared. It applies to both HTML and JSON.
2. **Sample dataset: SciFact with planted problems.**
   - Pre-embedded with bge-small and published as a GitHub release asset. Embedding SciFact takes 19 minutes on a CPU laptop, which is too slow for the quickstart.
   - A few labelled problems are planted so the report has findings to show.
   - SciFact is CC BY-NC. It is redistributed non-commercially, with attribution and its license file included.
   - The owner uploads the asset, because `gh` isn't installed here.
3. **Summary card: one status per check.**
   - Each check shows *ok*, *needs attention* or *not measured*, plus its key number.
   - There is no overall score.
4. **Fix lists: high-confidence findings only.**
   - `delete_ids.txt`: orphan chunks, plus the extra copies in exact-text-duplicate groups (the keeper stays).
   - `reembed_ids.txt`: broken vectors (NaN, Inf, zero) and stale chunks.
   - Near-duplicates, hubs, norm outliers and mixed-model findings are advice in the report only.

## Design

- **The JSON is the single source.**
  - `build_report(...) -> dict` assembles everything.
  - `render_html(report: dict) -> str` is a pure function of that dict.
  - `smolvec report report.json --no-text` re-renders a report, for example as a share-safe copy without text.
- **Template engine: Jinja2.**
  - It becomes a new core dependency, as SPEC §6 already plans (`report/templates/report.html.j2`).
  - Autoescape is on. Chunk text is untrusted data, so a test plants `<script>` in chunk text and checks it comes out escaped.
- **Offline by construction.**
  - CSS is inline.
  - Tabs are CSS-only (radio inputs), so the report works with JavaScript off.
  - The Shrink chart is inline SVG built in Python: memory against overlap@10, with the Pareto line, the target line and the recommended point marked.
  - No fonts, images or CDN. A test checks that there are no external `src` or `href` attributes.
- **Size.**
  - The HTML shows at most 200 findings per check and says how many more are in `report.json`.
  - The JSON keeps the full lists.
- **Labels.**
  - `report/labels.py` derives the §5.5 labels from the context and check summaries: within-sample, optimistic lower bound, embedder unverified, failed verification, document vectors used as queries, query source, and antihubs not measurable.
  - Today these exist as free-text notes. Each label becomes structured, as `labels: [...]` per check, and the notes stay.

## Tasks

### Task 1: Report model, labels, JSON schema v1

**Files:**

- Create `src/smolvec/report/{__init__,build,labels}.py`.
- Create `src/smolvec/report/schema_v1.json` (JSON Schema 2020-12).
- Modify `pyproject.toml`: `jsonschema` goes in the dev group; the package data includes the schema.
- Tests: `tests/report/test_build.py` and `tests/report/test_labels.py`.

**Steps:**

1. Write the failing tests:
   - a report built from a synthetic checkup validates against the schema in full, within and text-only modes;
   - statuses follow the rules below;
   - each label appears when its condition is planted and is absent otherwise;
   - `--no-text` removes every preview.
2. Implement `build_report(checkup, meta, *, previews: Mapping[str, str] | None, fixes: list[dict]) -> dict`. Top-level keys:
   - `schema_version` ("1.0"), `smolvec_version`, `created`, `snapshot`, `context`;
   - `checks[]`, each with `check`, `status`, `headline`, `labels`, `summary`, `findings`, `notes`;
   - `fixes[]` and `contains_text`.
3. Apply the status rules:
   - *not measured*: the summary status starts with `skipped` or `stopped`;
   - *needs attention*: there is at least one finding other than the informational kinds (`popular_chunk`, `unused_chunks`);
   - *ok*: everything else.
4. Run the tests, then commit.

### Task 2: Fix lists

**Files:**

- Create `src/smolvec/fixes/{__init__,writers}.py`.
- Modify `checks/duplicates.py`: the near-duplicate fix text no longer says "listed in delete_ids".
- Modify `checks/staleness.py`: `write_delete_list` is replaced by the writer.
- Tests: `tests/test_fixes.py`.

**Steps:**

1. Write the failing tests. On the planted fixture:
   - `delete_ids.txt` holds exactly the orphans and the non-keeper exact duplicates;
   - `reembed_ids.txt` holds NaN, Inf, zero and stale chunks;
   - near-duplicate and norm-outlier chunks are absent from both;
   - only high-confidence findings are included;
   - ids are unique and in a stable order.
2. Implement `write_fixes(out_dir, checkup, shrink_outcome) -> list[dict]`:
   - one id per line, no comments;
   - each file's entry in `report.json` gives its path, purpose and the reason per finding kind;
   - the existing Shrink config writers are called from here.
3. Remove `fixes/delete_orphans.json`. Its content moves to `delete_ids.txt`.
4. Run the tests, then commit.

### Task 3: HTML renderer and Shrink chart

**Files:**

- Create `src/smolvec/report/{render.py,chart.py,templates/report.html.j2}`.
- Modify `pyproject.toml`: add `jinja2>=3.1`.
- Tests: `tests/report/test_render.py`.

**Steps:**

1. Write the failing tests:
   - the HTML parses;
   - it has no external `src` or `href`;
   - planted `<script>` chunk text is escaped;
   - there is one tab per check;
   - the summary card shows every check's status;
   - the text banner appears only when the report contains text;
   - the "N more in report.json" cut-off works;
   - the chart SVG has a point for each setting and marks the recommended one.
2. Read the dataviz skill before writing the chart and page styles. Light and dark come from `prefers-color-scheme`.
3. Implement the template with these sections:
   - header: snapshot, mode and sample sizes, query source;
   - summary card;
   - one tab per check, each with its findings table: kind, confidence, evidence, fix, chunk ids and previews;
   - fixes list;
   - footer.
4. Run the tests, then commit.

### Task 4: CLI wiring

**Files:** modify `src/smolvec/cli.py`. Tests: `tests/test_cli_report.py`.

**Steps:**

1. Write the failing tests:
   - `check` writes `report.html`, `report.json` and `fixes/` to `--out`, or to the default folder;
   - `--no-text` leaves no chunk text in either file;
   - `shrink` writes a report with only the Shrink tab;
   - `smolvec report <json> --no-text --out DIR` re-renders;
   - `--json FILE` still writes a copy;
   - `--open` calls `webbrowser.open` (monkeypatched).
2. Implement it. Previews come from the snapshot's stored text, only for flagged ids. Print the report path at the end.
3. Run the tests, then commit.

### Task 5: Demo dataset (release asset)

**Files:**

- Create `scripts/make_demo.py`, a dev-only script that reads `.smolvec/datasets/scifact/bge-small/`.
- Create `docs/demo-data.md`.

**What the script plants** (seeded, listed in `PLANTED.md` inside the zip):

| Problem | How it is planted |
|---|---|
| Exact text duplicates | 40 copies of chunks under new ids |
| Near-duplicates | 30 chunks with lightly edited text and noise at cosine ≈ 0.99 |
| Broken vectors | 5 zero vectors and 3 NaN vectors |
| Mixed model | a 300-chunk block rotated by a random orthogonal matrix and tagged `model: other-model`. This simulates a second embedding model and is labelled as simulated. |
| Staleness | 25 orphan sources (removed from the manifest), 15 stale sources (hash changed) and 10 missing sources (in the manifest only) |

**The zip contains:**

- `vectors.npy` (float32), `records.jsonl` (`id`, `text`, `source`, `content_hash`, `model`);
- `manifest.json`, `smolvec.toml`;
- `PLANTED.md`, the SciFact license and attribution.

**Steps:**

1. Run the script.
2. Check that a local `check` finds every planted kind. If the mixed-model detector misses the rotated block, tune the planting, not the detector.
3. Record the zip's size and sha256. The owner uploads it to the GitHub release tag `demo-data-v1`.
4. Commit the script and the docs. The data is never committed.

### Task 6: `smolvec demo`

**Files:** create `src/smolvec/demo.py`, modify `cli.py`. Tests: `tests/test_demo.py`.

**Steps:**

1. Write the failing tests, using a tiny local zip built from the synthetic fixture with a monkeypatched URL and hash:
   - the command asks before downloading;
   - a bad sha256 stops it and deletes the partial file;
   - a second run reuses the extracted data;
   - it produces a report with findings;
   - `--yes` skips the prompt.
2. Implement it:
   - pre-flight: download size, disk space, confirmation;
   - stream the download to `.smolvec/datasets/demo/` and verify the pinned sha256;
   - extract, snapshot with the files adapter, then run `check` with the demo manifest and `--embedder none` so it runs in seconds with no model download;
   - open the report unless `--no-open`.
3. The report's reachability tab says how to run the text checks on the demo, for example: `smolvec check demo --embedder st:BAAI/bge-small-en-v1.5 --questions sentence`.
4. Run the tests, then commit.

### Task 7: README, screenshots, 5-minute check

**Files:** `README.md`, `docs/images/report-*.png`, `SPEC.md` (Phase 6 notes).

**Steps:**

1. Write a quickstart: `pip install smolvec` (or `uv tool install`), then `smolvec demo`, then a tour of the report, then "run it on your own DB".
2. Take screenshots with headless Edge (`msedge --headless --screenshot`) of the summary card, a findings tab and the Shrink chart.
3. Timed run: in a fresh venv in the scratchpad, `uv pip install .` and then `smolvec demo --yes` must finish in under 5 minutes. Record the time in `docs/benchmarks.md`.
4. Run lint and the full suite on 3.10–3.12, then commit. Push once the phase is done.

## Not in this phase

- An HTML report for `diff`: it keeps Markdown and JSON, and the MCP tools read the JSON.
- PDF export.
- Hosting reports anywhere.

## Outcome (2026-12-08)

- All seven tasks are built. Tests: `tests/report/` (model, labels, schema, fix lists, renderer), `tests/test_cli_report.py` and `tests/test_demo.py`.
- Two changes from the plan:
  - **Reachability status.** A geometry reachability estimate (no embedder) has no findings, but the report shows it as *needs attention* when never-retrieved chunks exceed 2 × the chance expectation + 5. Before this, the demo showed "OK" next to "133 never retrieved (0.38 expected by chance)".
  - **`--json` output.** `--json` on `check` and `shrink` now writes a copy of the schema-v1 `report.json` instead of the old checkup dict.
- **Demo run.** On the real asset, every planted kind is found: 40/40 exact copies, 29/30 near-duplicates (the duplicate check samples its queries), 8/8 broken vectors, 300/300 rotated chunks, and the exact orphan, stale and missing counts.
- **Timing.** A fresh install plus `smolvec demo` takes 43 s, not counting the download.
- **Waiting on the owner:** upload `.smolvec/demo-build/smolvec-demo-scifact-v1.zip` to the GitHub release `demo-data-v1`. Its sha256 is pinned in `src/smolvec/demo.py`.
