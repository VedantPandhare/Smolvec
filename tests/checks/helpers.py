from __future__ import annotations

from pathlib import Path

from smolvec.adapters.files import FilesAdapter
from smolvec.snapshot import Snapshot, take_snapshot
from tests.adapters.export import to_files
from tests.fixtures.synthetic import SyntheticIndex


def snapshot_of(
    index: SyntheticIndex, tmp_path: Path, name: str = "snap", hashes: bool = False
) -> Snapshot:
    folder = tmp_path / f"src-{name}"
    folder.mkdir(parents=True, exist_ok=True)
    vectors, records = to_files(index, folder, hashes=hashes)
    return take_snapshot(
        FilesAdapter(vectors, index.metric, records), root=tmp_path / "snaps", name=name
    )
