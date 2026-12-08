"""fixes/: id lists and config files the user reviews and runs themselves (SPEC §5.5).

Only high-confidence findings of kinds with an unambiguous action go into the id lists
(owner decision 2026-12-08). Near-duplicates, hubs, norm outliers and mixed-model findings
stay in the report as advice. smolvec never runs any of these files.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from smolvec.checks.base import CheckResult, Finding

DELETE = "delete_ids.txt"
REEMBED = "reembed_ids.txt"
_DELETE_KINDS = ("orphan_source", "exact_text_duplicate")
_REEMBED_KINDS = ("nan", "inf", "zero", "stale_source")
_PURPOSE = {
    DELETE: "Chunk ids to delete: chunks whose source is gone, and extra copies of chunks with "
    "identical text (one copy is kept). One id per line. Review, then delete them yourself.",
    REEMBED: "Chunk ids to re-embed: broken vectors (NaN, Inf, zero) and chunks indexed from an "
    "older version of their source. One id per line. Review, then re-embed them yourself.",
}
_CONFIG_PURPOSE = {
    "faiss.py": "FAISS",
    "qdrant.json": "Qdrant",
    "pgvector.sql": "pgvector",
    "pinecone.md": "Pinecone",
}
# files this module owns; cleared before each run so an old list never outlives its report
_OWNED = (DELETE, REEMBED, "delete_orphans.json")


def _ids_for(f: Finding) -> list[str]:
    if f.kind == "exact_text_duplicate":
        keeper = f.evidence.get("keeper")
        return [c for c in f.chunk_ids if c != keeper]
    return list(f.chunk_ids)


def id_lists(
    results: Iterable[CheckResult],
) -> dict[str, tuple[list[str], dict[str, int]]]:
    """File name -> (ids in a stable order, ids contributed per finding kind)."""
    out: dict[str, tuple[list[str], dict[str, int]]] = {DELETE: ([], {}), REEMBED: ([], {})}
    seen: dict[str, set[str]] = {DELETE: set(), REEMBED: set()}
    findings = [f for r in results for f in r.findings if f.confidence == "high"]
    for name, kinds in ((DELETE, _DELETE_KINDS), (REEMBED, _REEMBED_KINDS)):
        ids, reasons = out[name]
        for f in findings:
            if f.kind not in kinds:
                continue
            for cid in _ids_for(f):
                # a chunk to delete needs no re-embedding
                if cid in seen[name] or (name == REEMBED and cid in seen[DELETE]):
                    continue
                seen[name].add(cid)
                ids.append(cid)
                reasons[f.kind] = reasons.get(f.kind, 0) + 1
    return out


def clear_fixes(out_dir: Path) -> None:
    """Remove the files an earlier run wrote here (id lists and compression configs)."""
    folder = out_dir / "fixes"
    if not folder.is_dir():
        return
    for path in folder.iterdir():
        if path.is_file() and (path.name in _OWNED or path.name.startswith("compression_config.")):
            path.unlink()


def write_fixes(
    out_dir: Path, results: Iterable[CheckResult], configs: Sequence[Path] = ()
) -> list[dict[str, Any]]:
    """Write the non-empty id lists; describe them and the given config files for report.json.
    Paths in the entries are relative to `out_dir`."""
    folder = out_dir / "fixes"
    entries: list[dict[str, Any]] = []
    for name, (ids, reasons) in id_lists(results).items():
        if not ids:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text("\n".join(ids) + "\n", encoding="utf-8", newline="\n")
        entries.append(
            {
                "path": f"fixes/{name}",
                "purpose": _PURPOSE[name],
                "count": len(ids),
                "reasons": reasons,
            }
        )
    for path in configs:
        suffix = path.name.removeprefix("compression_config.")
        db = _CONFIG_PURPOSE.get(suffix, suffix)
        entries.append(
            {
                "path": f"fixes/{path.name}",
                "purpose": f"Shrink: compressed index settings for {db}. Review, then apply "
                "yourself.",
                "count": 0,
                "reasons": {},
            }
        )
    return entries
