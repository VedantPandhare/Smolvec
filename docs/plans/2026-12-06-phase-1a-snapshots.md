# Phase 1a: Snapshots + first adapters (plan record)

Owner approved going straight to implementation (2026-12-06). This file records the task breakdown and interfaces.

**Goal (SPEC §9 Phase 1a):** snapshot format (raw vectors, metric, mode), id-hash sampling, memmap; Files, Chroma and Qdrant adapters; size-mode detection and pre-flight check (disk, RAM, time); `smolvec init` and `smolvec snapshot`.

**Acceptance:**
- The same fixture loaded via each adapter gives an identical snapshot, including metric.
- Snapshotting twice gives identical sampled id sets.
- Chroma default collections read as `l2`.
- Pre-flight stops when disk is insufficient (exit code 4).

## Modules

| Module | Responsibility |
|---|---|
| `errors.py` | `SmolvecError` + `ConfigError` (exit 2), `SourceError` (3), `PreflightStop` (4) |
| `sampling.py` | `keep_mask(ids, p, salt)`, `pick_queries(ids, n, salt)`: xxhash64-based, deterministic |
| `config.py` | pydantic `Config` (`source`, `sample` sections), `load_config()`, `TEMPLATE` |
| `adapters/base.py` | `METRICS`, `SourceInfo`, `Batch`, `SourceAdapter` protocol, `normalize_metric()` |
| `adapters/files.py` | `.npy` vectors + optional `.parquet` / `.jsonl` records |
| `adapters/chroma.py` | `collection.get` paging; metric from `configuration.hnsw/spann.space`, legacy `hnsw:space`, default `l2` |
| `adapters/qdrant.py` | `scroll` paging; metric from collection `distance`; named vectors; `id_field` for payload ids |
| `adapters/__init__.py` | `open_source(SourceConfig)`; friendly error when an extra isn't installed |
| `snapshot.py` | `SnapshotMeta`, `SnapshotWriter` (streams `.npy` with a fixed 128-byte header, atomic `.partial` → final rename), `Snapshot.open()`, `take_snapshot()` |
| `preflight.py` | `choose_mode()` (size tiers by vector volume), `estimate_snapshot()`, `check()`, `machine_resources()` |
| `cli.py` | `smolvec init`, `smolvec snapshot` |

## Snapshot layout (format_version 1)

```
.smolvec/snapshots/<name>/
  meta.json          # SnapshotMeta
  vectors.npy        # float32 [N, D], raw
  ids.parquet        # row:int64, id:string
  metadata.parquet   # row:int64, metadata:string (JSON object per row)
  text.parquet       # row:int64, text:string (nullable); omitted if no chunk has text
```

Metadata is stored as one JSON object per row instead of flattened columns, because sources have different keys per record and the file is written in a streaming way. Checks parse only the fields they need.

## Tasks

1. Errors, sampling, config (+ tests).
2. Snapshot writer/reader + `take_snapshot` (+ tests, incl. abort cleanup, wrong-dimension error).
3. Pre-flight + size modes (+ tests with injected disk/RAM numbers).
4. Adapters: files, Chroma, Qdrant (+ cross-adapter equality tests per metric, Chroma default `l2`, Qdrant named vectors, deterministic within-mode ids).
5. CLI `init` / `snapshot` (+ CliRunner tests: happy path, exit 4 on disk stop, declined confirmation).
6. Lint, full suite on 3.10–3.12, commit, push to `main`.
