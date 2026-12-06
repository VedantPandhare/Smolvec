# Phase 1b: pgvector + Pinecone adapters (plan record)

Owner approved going straight to implementation (2026-12-06).

**Goal (SPEC §9 Phase 1b):** pgvector (read-only, opclass metric detection); Pinecone (list → id-hash → fetch, read-unit estimate, budget cap).

**Acceptance:**
- pgvector runs read-only: a test proves writes fail (`ReadOnlySqlTransaction`).
- Pinecone never exceeds `max_read_units` (a fake client counts read units exactly as documented).

## Decisions
- **pgvector** connection string only from `DATABASE_URL`. `source.collection` = table, `vector_field` = vector column, `id_field` (default `id`), `text_field`. Vectors read as `::real[]`, so `vector` and `halfvec` work without the pgvector Python package. Metric: explicit `source.metric`, else the single metric implied by vector index opclasses on the column; none or several → ask. NULL vectors become NaN rows so F2 reports them.
- **Pinecone** costs (docs.pinecone.io, checked 2026-12-06): list = 1 RU per call (≤ 100 ids); fetch = 1 RU per 10 records, min 1, ≤ 1,000 ids per call. Starter plan: 1M RU/month. Only serverless, dense indexes (pod indexes can't `list`; export to files instead).
- Sampling happens **before** fetch, so unselected ids cost nothing. Selected ids are buffered and fetched 1,000 at a time.
- **Estimate** = list calls + ceil(k/10) + fetch calls, where k includes a 4-sigma binomial margin over N·p (hash sampling keeps ~N·p, not exactly).
- **Budget:** `[pinecone] max_read_units` (default 200,000). If the estimate is over the cap, the CLI lowers `p` to fit (binary search) or stops if listing alone exceeds it. At run time every call is charged first; if the next call would exceed the cap, reading stops and the snapshot is saved with `complete = false` and a note.
- Pinecone runs always ask for confirmation (they cost money) unless `--yes`.

## Testing
- pgvector: real Postgres. CI uses the `pgvector/pgvector:pg17` service container; locally `pgserver` (pip-installable Postgres + pgvector; its pgvector is older, so the `halfvec` test runs in CI only).
- Pinecone: in-memory fake with the documented RU accounting. One manual test on a real Starter-plan index is still to do (needs the owner's API key).
