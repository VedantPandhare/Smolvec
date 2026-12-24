# Releasing (maintainers)

## Make a release

1. Update the version in four places. `tests/test_version.py` checks that they agree:
   - `pyproject.toml`
   - `src/smolvec/__init__.py`
   - `plugin/.claude-plugin/plugin.json`
   - the first `## [X.Y.Z]` heading in `CHANGELOG.md`, which is also where the notes go

   Then update the version in `plugin/.mcp.json` and `docs/mcp.md` (`==X.Y.Z`), run `uv lock`
   and `uv run python scripts/export_cli_docs.py`, and update the `action@vX.Y.Z` examples.
   The plugin on `main` can't install X.Y.Z until it is on PyPI, so publish soon after pushing.
2. Commit, push `main`, and wait for CI to pass.
3. `git tag vX.Y.Z && git push origin vX.Y.Z`. The **Release** workflow:
   - checks that the tag matches the package version;
   - runs lint and the tests;
   - builds the wheel and sdist;
   - installs the wheel in a clean environment;
   - creates the GitHub release with the files and that version's changelog section.

   Nothing goes to PyPI at this step.

## Publish to PyPI

On GitHub: **Actions → Release → Run workflow**. Under **Use workflow from**, choose
**Tags → vX.Y.Z**, then click **Run workflow**. The workflow builds that tag and uploads it
with PyPI trusted publishing, so no token is stored anywhere.

- The `pypi` environment only accepts tags matching `v*`, and the workflow refuses branches.
- A version can be uploaded to PyPI only once. To fix a release, publish a new version.

One-time setup (done 2026-12-10):
- A pending publisher on PyPI: project `smolvec`, owner `VedantPandhare`, repo `Smolvec`,
  workflow `release.yml`, environment `pypi`.
- A GitHub environment `pypi` with a deployment rule for tags `v*`.

## Name placeholder (0.0.1)

A pending publisher does not reserve the name, so `smolvec` 0.0.1 was uploaded early to hold
it. It is built from `placeholder/`, contains none of SmolVec's code, and only prints "coming
soon". The tag `v0.0.1` builds it instead of the real package (no tests, no GitHub release);
**Run workflow** from that tag uploads it. On launch day 0.1.1 becomes the latest version and
`pip install smolvec` picks it up. Never reuse `v0.0.1` for anything else.

## Launch day (first public release)

Done 2026-12-24 with 0.1.1: steps 2 to 4, and the install, demo and MCP server checks in step 5.

1. Test by hand while the repo is still private:
   - `smolvec demo --from-file D:\Smolvec\.smolvec\demo-build\smolvec-demo-scifact-v1.zip`
   - a snapshot and a check of one real index
2. Make the repo public: Settings → General → Danger Zone → Change visibility.
3. Publish `v0.1.1` to PyPI as described above. Then check https://pypi.org/project/smolvec/.
4. Switch the plugin to PyPI. In `plugin/.mcp.json`, replace
   `smolvec[mcp,chroma,qdrant,pgvector,pinecone] @ git+https://github.com/VedantPandhare/Smolvec@v0.1.1`
   with `smolvec[mcp,chroma,qdrant,pgvector,pinecone]==0.1.1`. Commit and push.
5. On a clean machine or a fresh virtual environment:
   - `pip install smolvec` and `smolvec --version`;
   - `smolvec demo`: the download works and its checksum passes;
   - in Claude Code, `/plugin marketplace add VedantPandhare/Smolvec`,
     `/plugin install smolvec@smolvec`, then one checkup;
   - the Action in a test repo: `uses: VedantPandhare/Smolvec/action@v0.1.1`.
6. Website: in Vercel set `SITE_PUBLIC=1` and redeploy, so search engines may index it (setup in
   `website/README.md`).
7. Optional: list the MCP server in MCP directories, and submit the plugin to Anthropic's
   official plugin directory.
