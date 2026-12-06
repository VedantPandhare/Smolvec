# CLAUDE.md — SmolVec (smolvec)

Read `SPEC.md` (revision 2) before doing anything. It is the agreed design and build plan; the earlier `FIXES.md` is merged into it. Work through its §9 phases in order. Don't start a phase until the previous one's acceptance criteria pass.

## Before each phase
- SPEC §13 decisions are resolved. Ask the owner about anything new; don't assume.
- Turn the current phase into a detailed task-by-task plan in `docs/plans/`, and get the owner's OK before writing code.

## Hard rules
- **Never write to a user's vector DB.** Adapters are read-only. pgvector uses read-only transactions. Fixes are emitted as files the user runs themselves.
- **Secrets only from env vars** (`PINECONE_API_KEY`, `QDRANT_API_KEY`, `DATABASE_URL`, `GEMINI_API_KEY`, …). Never accept them as CLI flags, never log or print them, never put them in reports or snapshots.
- **Anything that spends the user's money or resources** (Pinecone reads, API calls, large disk use, long runs, model downloads) goes through the pre-flight check (SPEC §5.6) and needs confirmation. Pinecone never exceeds `max_read_units`.
- Every finding in a report carries evidence and a confidence level. Prefer missing a problem over raising false alarms.
- `.smolvec/` (snapshots of user data) is always gitignored.

## Workflow
- Python ≥ 3.10, `uv` for everything (`uv run pytest`, `uv run ruff check`).
- Test-first for checks: plant the problem in `tests/fixtures/synthetic.py`, write the failing test, then implement.
- Keep the core free of DB client imports. DB clients live in `adapters/` behind optional extras.
- Small commits, one logical change each, with clear messages.

## Git commits
- Do **not** add Claude as co-author or contributor. No `Co-Authored-By: Claude …` lines and no "Generated with Claude Code" footers in commits or PR descriptions.
- Work directly on `main`. No feature branches, no pull requests.
- Commit locally as often as needed, but push rarely: push once per finished phase (or a big milestone inside one), not after every few files. Push without asking once the phase's tests pass.
