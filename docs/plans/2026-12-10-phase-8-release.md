# Phase 8: Release (plan)

- **Status:** approved by the owner on 2026-12-10 ("continue with the rest of implementation, just wait for my input for web interface").
- **Goal:** SmolVec can be released. Tagging `v0.1.0` builds a tested package and a GitHub release. The upload to PyPI waits until the owner starts it, and the CI gate ships as a GitHub Action.

## Owner decisions (2026-12-10)

- **Repo:** stays private until a launch date the owner picks.
- **`v0.1.0` today, on GitHub only.** The owner decides later when to publish it to PyPI.
- **PyPI:** trusted publishing, no stored token.
  - The pending publisher is set up: project `smolvec`, repo `VedantPandhare/Smolvec`, workflow `release.yml`, environment `pypi`.
  - GitHub environment `pypi`: limited to tags `v*`. Required reviewers aren't available on the owner's plan for private repos, so the upload is a manual "Run workflow" step instead.
- **Plugin:** it switches from the GitHub install to PyPI on the day of the first PyPI upload. Switching earlier would break it, since nothing is on PyPI yet.
- **No Hugging Face Space and no mkdocs site.** A project website deployed on Vercel replaces both. It covers what SmolVec is, the docs, the PyPI install, the MCP server and the Claude plugin. Its design waits for the owner's ideas, and it gets its own plan.
- **Report cosmetics:** they wait for the owner's ideas too, in a separate plan.
- **Claude Code plugin:** it installs from the repo's own marketplace, which needs no approval. A listing in Anthropic's official directory is optional and can come after launch.
- **Before the public release,** the owner tests SmolVec by hand. While the repo is private, `smolvec demo` can't download its data (anonymous requests get 404), so the demo gains `--from-file`.

## Tasks

1. **`smolvec demo --from-file ZIP`.** It uses a local copy of the demo zip, with the same size and sha256 check, the same safe extraction, and no network. It is tested with the existing `asset` fixture.
2. **`.github/workflows/release.yml`:**
   - On a pushed `v*` tag:
     - check that the tag matches `smolvec.__version__` and the `pyproject.toml` version;
     - run lint and the tests;
     - build the sdist and wheel;
     - install the wheel in a clean environment and run `smolvec --version`;
     - create a GitHub release with the files and the changelog section.
   - On `workflow_dispatch`, from a tag: build that tag, then upload to PyPI from environment `pypi` with `id-token: write`. Other refs are refused.
3. **GitHub Action `action/action.yml`** (composite):
   - setup-uv, then `uvx smolvec diff A B --gate [--strict] --markdown FILE`;
   - writes the markdown to the job summary and optionally posts it as a PR comment with `gh` and the workflow token;
   - inputs: `snapshot-a`, `snapshot-b`, `config`, `strict`, `comment`, `smolvec` (package spec, default `smolvec`);
   - outputs: the exit code and the markdown path.
   - CI runs it via `uses: ./action` against two snapshots built from the synthetic fixture, with `smolvec: .`, because nothing is on PyPI yet.
4. **Version `0.1.0`** in `pyproject.toml`, `smolvec/__init__.py`, `plugin.json` and the marketplace. Add `CHANGELOG.md`. A test checks that all of them agree.
5. **Docs:**
   - README: install from PyPI (marked "after release"), the GitHub Action, `demo --from-file`;
   - `docs/releasing.md`: how to tag, how to publish to PyPI, the launch-day checklist;
   - SPEC §9 and §10: Vercel site instead of the HF Space and mkdocs.
6. Lint and the full suite on 3.10–3.12, then commit and push. Then tag `v0.1.0` and push the tag, which creates the GitHub release with no PyPI upload.

## Launch-day checklist (for docs/releasing.md)

1. The owner tests by hand: `smolvec demo --from-file …`, and a real index.
2. Make the repo public.
3. Actions → Release → Run workflow from tag `v0.1.0`. This uploads to PyPI.
4. Switch `plugin/.mcp.json` to `smolvec[mcp,…]` from PyPI, then commit and push.
5. On a clean machine:
   - `pip install smolvec` works;
   - `smolvec demo` downloads its data and the sha256 matches;
   - the plugin installs from the marketplace and runs one checkup.
6. Deploy the Vercel site. Optional: submit to MCP directories and the official Claude plugin directory.

## Acceptance

- Pushing the `v0.1.0` tag creates a GitHub release with the wheel and sdist, and the CI job of that run is green.
- The Action job in CI passes on a clean pair (gate passes) and fails on a changed pair (gate fails).
- `smolvec demo --from-file` works offline and refuses a wrong file.
