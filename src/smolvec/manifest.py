"""Source manifests: `source_id -> content_hash` (SPEC §5.4 F6).

Built from a folder by `smolvec manifest ./docs`, or read from JSON / JSONL / CSV.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from smolvec.errors import ConfigError

HASH_CHARS = 16  # first 16 hex chars of sha256
_SKIP_DIRS = {".git", ".smolvec", "__pycache__", "node_modules", ".venv"}


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:HASH_CHARS]


def scan_folder(folder: Path) -> tuple[int, int]:
    """(files, bytes) that `build_manifest` would hash, for the pre-flight."""
    n = size = 0
    for p in _files(folder):
        n += 1
        size += p.stat().st_size
    return n, size


def _files(folder: Path) -> Iterable[Path]:
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in _SKIP_DIRS)
        for name in sorted(files):
            if not name.startswith("."):
                yield Path(root) / name


def build_manifest(folder: Path) -> dict[str, str]:
    """`relative/path` (with `/`) -> hash of the file bytes, for every non-hidden file."""
    if not folder.is_dir():
        raise ConfigError(f"not a folder: {folder}")
    return {p.relative_to(folder).as_posix(): file_hash(p) for p in _files(folder)}


def read_manifest(path: Path) -> dict[str, str]:
    """JSON object `{id: hash}`, JSONL `{"source": id, "hash": h}` per line, or CSV with
    `source` and `hash` columns."""
    if not path.exists():
        raise ConfigError(f"manifest not found: {path}")
    suffix = path.suffix.lower()
    out: dict[str, str] = {}
    if suffix == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ConfigError(f"{path}: not valid JSON ({e.msg}, line {e.lineno})") from e
        if not isinstance(data, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in data.items()
        ):
            raise ConfigError(f"{path}: expected an object of source id -> hash strings")
        return dict(data)
    if suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ConfigError(f"{path}:{n}: not valid JSON ({e.msg})") from e
                if (
                    not isinstance(row, dict)
                    or not isinstance(row.get("source"), str)
                    or not (isinstance(row.get("hash"), str))
                ):
                    raise ConfigError(f"{path}:{n}: needs string fields 'source' and 'hash'")
                out[row["source"]] = row["hash"]
        return out
    if suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or not {"source", "hash"} <= set(reader.fieldnames):
                raise ConfigError(f"{path}: needs 'source' and 'hash' columns")
            for n, row in enumerate(reader, 2):
                if not row["source"] or not row["hash"]:
                    raise ConfigError(f"{path}:{n}: empty source or hash")
                out[row["source"]] = row["hash"]
        return out
    raise ConfigError(f"{path}: manifest must be .json, .jsonl or .csv")


def normalise_id(source_id: str) -> str:
    s = source_id.strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    if os.name == "nt" or (len(s) > 1 and s[1] == ":"):
        s = s.lower()
    return s


@dataclass
class IdMatch:
    """Chunk source ids mapped onto manifest ids."""

    mapping: dict[str, str]  # chunk source id -> manifest id
    exact: int = 0
    suffix: int = 0
    unmatched: list[str] = field(default_factory=list)

    @property
    def rate(self) -> float:
        n = len(self.mapping) + len(self.unmatched)
        return len(self.mapping) / n if n else 1.0


def match_ids(source_ids: Iterable[str], manifest_ids: Iterable[str]) -> IdMatch:
    """Exact match, else normalised, else the longest path suffix that is unique."""
    manifest_ids = list(manifest_ids)
    exact_set = set(manifest_ids)
    norm = {}
    for m in manifest_ids:
        norm.setdefault(normalise_id(m), []).append(m)
    out = IdMatch({})
    for sid in dict.fromkeys(source_ids):
        if sid in exact_set:
            out.mapping[sid] = sid
            out.exact += 1
            continue
        n = normalise_id(sid)
        if len(norm.get(n, [])) == 1:
            out.mapping[sid] = norm[n][0]
            out.exact += 1
            continue
        hit = _suffix_match(n, norm)
        if hit is None:
            out.unmatched.append(sid)
        else:
            out.mapping[sid] = hit
            out.suffix += 1
    return out


def _suffix_match(n: str, norm: dict[str, list[str]]) -> str | None:
    """One path ends with the other at a `/` boundary, and only one candidate does."""
    found = []
    for key, originals in norm.items():
        if len(originals) != 1:
            continue
        long, short = (n, key) if len(n) >= len(key) else (key, n)
        if long == short or long.endswith("/" + short):
            found.append(originals[0])
            if len(found) > 1:
                return None
    return found[0] if found else None
