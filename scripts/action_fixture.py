"""Build snapshots for the GitHub Action test in CI: a, b-same (unchanged), b-broken (new zero
vectors, so the default gate `max_new_broken = 0` fails)."""

from __future__ import annotations

import sys
import tempfile
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smolvec.adapters.files import FilesAdapter  # noqa: E402
from smolvec.snapshot import take_snapshot  # noqa: E402
from tests.adapters.export import to_files  # noqa: E402
from tests.fixtures.synthetic import make_index  # noqa: E402


def main(root: Path) -> None:
    index = make_index(seed=3, n=800, plant=False)
    broken = index.vectors.copy()
    broken[:20] = 0.0
    for name, vectors in (("a", index.vectors), ("b-same", index.vectors), ("b-broken", broken)):
        with tempfile.TemporaryDirectory() as tmp:
            vec, rec = to_files(replace(index, vectors=vectors), Path(tmp), fmt="jsonl")
            take_snapshot(FilesAdapter(vec, index.metric, rec), root=root, name=name)
    print(f"snapshots in {root}: a, b-same, b-broken")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else ".smolvec/snapshots"))
