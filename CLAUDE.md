# CLAUDE.md — SmolVec (smolvec)

Read `SPEC.md` and then `FIXES.md` before doing anything. Together they are the agreed design and build plan. `FIXES.md` (revision 2) overrides `SPEC.md` wherever they conflict. Work through its §9 phases in order. Don't start a phase until the previous one's acceptance criteria pass.

## Before Phase 0
- Ask the owner about the open questions in SPEC §13 and every item marked **[decision to confirm]**. Don't assume.
- Turn the current phase into a detailed task-by-task plan, and get the owner's OK before writing code.

## Hard rules
- **Never write to a user's vector DB.** Adapters are read-only. pgvector uses read-only transactions. Fixes are emitted as files the user runs themselves.
- **Secrets only from env vars** (`PINECONE_API_KEY`, `QDRANT_API_KEY`, `DATABASE_URL`, `GEMINI_API_KEY`, …). Never accept them as CLI flags, never log or print them, never put them in reports or snapshots.
- **Anything that spends the user's money** (Pinecone reads, API calls) shows an estimate and needs confirmation.
- Every finding in a report carries evidence and a confidence level. Prefer missing a problem over raising false alarms.
- `.smolvec/` (snapshots of user data) is always gitignored.

## Workflow
- Python ≥ 3.10, `uv` for everything (`uv run pytest`, `uv run ruff check`).
- Test-first for checks: plant the problem in `tests/fixtures/synthetic.py`, write the failing test, then implement.
- Keep the core free of DB client imports. DB clients live in `adapters/` behind optional extras.
- Small commits, one logical change each, with clear messages.

## Git commits
- Do **not** add Claude as co-author or contributor. No `Co-Authored-By: Claude …` lines and no "Generated with Claude Code" footers in commits or PR descriptions.
