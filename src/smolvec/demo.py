"""The demo dataset for `smolvec demo`: download, verify, extract (docs/demo-data.md)."""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath

from smolvec.errors import SourceError

FOLDER = "smolvec-demo-scifact-v1"
RELEASE = "https://github.com/VedantPandhare/Smolvec/releases/download/demo-data-v1"
DEMO_URL = f"{RELEASE}/{FOLDER}.zip"
DEMO_SIZE = 10_496_180
DEMO_SHA256 = "d75dfbfa902599ba5e3f62427dc7318d0ac62590e09363a9d82075a2a0808308"
DEMO_METRIC = "cosine"
DESCRIPTION = (
    "SciFact (5,183 scientific abstracts, CC BY-NC 2.0) embedded with BAAI/bge-small-en-v1.5, "
    "with problems planted on purpose"
)
_FILES = ("vectors.npy", "records.jsonl", "manifest.json", "smolvec.toml")
_READY = ".verified"
_CHUNK = 1 << 16


def data_dir() -> Path:
    return Path(".smolvec") / "datasets" / "demo"


def ready(root: Path) -> Path | None:
    """The extracted demo folder, if a verified download is already there."""
    folder = root / FOLDER
    if (folder / _READY).exists() and all((folder / f).exists() for f in _FILES):
        return folder
    return None


def download(
    root: Path,
    url: str | None = None,
    sha256: str | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Stream the zip to `root`, check its sha256, return its path. Partial or wrong files
    are deleted."""
    url, sha256 = url or DEMO_URL, sha256 or DEMO_SHA256
    root.mkdir(parents=True, exist_ok=True)
    part = root / f"{FOLDER}.zip.part"
    final = root / f"{FOLDER}.zip"
    digest = hashlib.sha256()
    done = 0
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, part.open("wb") as f:  # noqa: S310
            while chunk := resp.read(_CHUNK):
                f.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if progress:
                    progress(done, DEMO_SIZE)
    except OSError as e:
        part.unlink(missing_ok=True)
        raise SourceError(f"demo download failed ({url}): {e}") from e
    if digest.hexdigest() != sha256:
        part.unlink(missing_ok=True)
        raise SourceError(
            "demo download failed its checksum (sha256 mismatch); nothing was kept. "
            "Try again, or report it if it repeats."
        )
    part.replace(final)
    return final


def extract(zpath: Path, root: Path) -> Path:
    """Unpack the demo zip into `root`/FOLDER. Only the expected folder is accepted."""
    folder = root / FOLDER
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            parts = PurePosixPath(name).parts
            if not parts or parts[0] != FOLDER or ".." in parts or name.startswith("/"):
                raise SourceError(f"demo zip has an unexpected path: {name!r}")
        if folder.exists():
            shutil.rmtree(folder)
        z.extractall(root)
    (folder / _READY).write_text("ok\n", encoding="utf-8")
    return folder


def fetch(
    root: Path,
    progress: Callable[[int, int], None] | None = None,
    from_file: Path | None = None,
) -> Path:
    """Download (or copy `from_file`), verify and extract; the copy is removed afterwards."""
    url = None
    if from_file is not None:
        if not from_file.is_file():
            raise SourceError(f"demo file not found: {from_file}")
        url = from_file.resolve().as_uri()
    zpath = download(root, url=url, progress=progress)
    try:
        return extract(zpath, root)
    except (zipfile.BadZipFile, OSError) as e:
        shutil.rmtree(root / FOLDER, ignore_errors=True)
        raise SourceError(f"demo data could not be unpacked: {e}") from e
    finally:
        zpath.unlink(missing_ok=True)
