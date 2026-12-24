# SmolVec index gate (GitHub Action)

Compares two SmolVec snapshots of your vector index and fails the job if quality dropped
beyond the `[gate]` limits in `smolvec.toml`. Read-only: the action never touches your
database. It only reads two snapshot folders.

```yaml
name: Index check
on: pull_request
permissions:
  contents: read
  pull-requests: write          # only for comment: "true"
jobs:
  gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      # ... your steps that produce .smolvec/snapshots/before and .smolvec/snapshots/after,
      # e.g. `uvx smolvec snapshot --name after` against a staging index
      - uses: VedantPandhare/Smolvec/action@v0.1.1
        with:
          snapshot-a: before
          snapshot-b: after
          comment: "true"
```

| Input | Default | Meaning |
|---|---|---|
| `snapshot-a` | (required) | Snapshot before the change: a name under `root`, or a path |
| `snapshot-b` | (required) | Snapshot after the change |
| `config` | `smolvec.toml` | Holds the `[gate]` limits. If the file is missing, the defaults apply |
| `root` | `.smolvec/snapshots` | Folder holding the snapshots |
| `strict` | `false` | Limits that can't be measured fail too (by default they pass and show "not measured") |
| `comment` | `false` | Post the summary as a PR comment |
| `fail-on-gate` | `true` | `false` reports only and never fails the job |
| `smolvec` | `smolvec` | Package to run (e.g. `smolvec==0.1.1` to pin) |
| `python-version` | `3.12` | Python used by uvx |

Outputs:
- `exit-code`: 0 passed, 1 gate failed, 2 config error, 3 source error.
- `markdown`: the path of the summary.

The summary always goes to the job's summary page.

Default limits (override them in `[gate]`):

| Limit | Default |
|---|---|
| Own-question hit-rate drop | at most 0.02 (needs an embedder) |
| Mean top-10 neighbour overlap | at least 0.90 |
| New bad hubs | at most 10 |
| Duplicate-rate increase | at most 0.01 |
| New broken vectors | 0 |

Snapshots hold copies of your data. Keep `.smolvec/` out of git and out of public artifacts.
