"""F6 Stale / orphan / missing chunks against a source manifest (SPEC §5.4)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from smolvec.checks.base import CheckResult, Finding
from smolvec.manifest import match_ids, normalise_id

MIN_MATCH_RATE = 0.5  # below this the ids don't line up: say so instead of flagging orphans
_EXAMPLES = 10


def check_staleness(
    ids: Sequence[str],
    metadata: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, str],
    *,
    source_field: str = "source",
    hash_field: str = "",
    mode: str = "full",
    sample_p: float = 1.0,
) -> CheckResult:
    chunks_of: dict[str, list[str]] = {}
    hashes_of: dict[str, dict[str, str | None]] = {}
    no_source = 0
    for cid, meta in zip(ids, metadata, strict=True):
        src = meta.get(source_field) if meta else None
        if src is None or str(src).strip() == "":
            no_source += 1
            continue
        src = str(src)
        chunks_of.setdefault(src, []).append(cid)
        if hash_field:
            h = meta.get(hash_field)
            hashes_of.setdefault(src, {})[cid] = None if h is None else str(h)

    notes: list[str] = []
    summary: dict[str, Any] = {
        "manifest_sources": len(manifest),
        "index_sources": len(chunks_of),
        "chunks_without_source": no_source,
        "source_field": source_field,
    }
    if not chunks_of:
        summary["status"] = f"skipped: no chunk has a '{source_field}' field"
        notes.append(
            f"No chunk stores a source id in '{source_field}'. Set [source] source_id_field "
            "to the metadata field that holds it."
        )
        return CheckResult("staleness", summary, [], notes)

    match = match_ids(chunks_of, manifest)
    summary["id_match"] = {
        "rate": round(match.rate, 4),
        "exact": match.exact,
        "suffix": match.suffix,
        "unmatched": len(match.unmatched),
    }
    if match.rate < MIN_MATCH_RATE:
        summary["status"] = "stopped: source ids don't match the manifest"
        notes.append(
            f"Only {match.rate:.0%} of the index's source ids match the manifest, so they are "
            "probably written differently (e.g. URLs vs file paths). Examples from the index: "
            + ", ".join(match.unmatched[:3])
            + "; from the manifest: "
            + ", ".join(list(manifest)[:3])
            + ". Fix source_id_field or rebuild the manifest; nothing is flagged."
        )
        return CheckResult("staleness", summary, [], notes)

    findings: list[Finding] = []
    sure = "high" if match.rate >= 0.9 else "medium"
    orphan_chunks = 0
    for src in match.unmatched:
        cids = chunks_of[src]
        orphan_chunks += len(cids)
        findings.append(
            Finding(
                "staleness",
                "orphan_source",
                cids,
                sure,
                {"source": src, "chunks": len(cids)},
                "Its source is no longer in the manifest: delete these chunks "
                "(fixes/delete_orphans.json lists them).",
            )
        )

    stale_sources = stale_chunks = unhashed = 0
    if hash_field:
        for src, mid in match.mapping.items():
            stored = hashes_of.get(src, {})
            unhashed += sum(1 for h in stored.values() if h is None)
            old = [c for c, h in stored.items() if h is not None and h != manifest[mid]]
            if not old:
                continue
            stale_sources += 1
            stale_chunks += len(old)
            exact = normalise_id(src) == normalise_id(mid)
            findings.append(
                Finding(
                    "staleness",
                    "stale_source",
                    old,
                    "high" if exact else "medium",
                    {
                        "source": src,
                        "manifest_id": mid,
                        "chunks": len(old),
                        "stored_hash": sorted({stored[c] for c in old})[:3],
                        "manifest_hash": manifest[mid],
                    },
                    "The source changed after these chunks were indexed: re-index it.",
                )
            )
        summary["stale"] = {"sources": stale_sources, "chunks": stale_chunks}
        if unhashed:
            summary["chunks_without_hash"] = unhashed
    else:
        summary["stale"] = "unknown (set content_hash_field)"
        notes.append(
            "Staleness needs each chunk to store its source's content hash at index time "
            "([source] content_hash_field). Orphan and missing sources are still checked."
        )

    summary["orphan"] = {"sources": len(match.unmatched), "chunks": orphan_chunks}
    if mode == "within":
        summary["missing"] = "not measured in within mode"
        notes.insert(
            0,
            f"within-sample estimate (p = {sample_p:.1%}): orphan and stale counts cover the "
            "sample only; missing sources can't be told apart from unsampled ones.",
        )
    else:
        matched = set(match.mapping.values())
        missing = [m for m in manifest if m not in matched]
        summary["missing"] = {"sources": len(missing)}
        for m in missing:
            findings.append(
                Finding(
                    "staleness",
                    "missing_source",
                    [],
                    sure,
                    {"source": m},
                    "In the manifest but not in the index: index it.",
                )
            )
    if match.suffix:
        notes.append(
            f"{match.suffix} source id(s) matched the manifest by path suffix (findings for "
            "them are medium confidence)."
        )
    if match.unmatched:
        summary["orphan_examples"] = match.unmatched[:_EXAMPLES]
    return CheckResult("staleness", summary, findings, notes)


def write_delete_list(out_dir: Path, result: CheckResult) -> Path | None:
    """`fixes/delete_orphans.json`: orphan chunk ids, for the user to delete themselves."""
    orphans = [f for f in result.findings if f.kind == "orphan_source"]
    if not orphans:
        return None
    path = out_dir / "fixes" / "delete_orphans.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "note": "Chunks whose source is not in the manifest. Review, then delete them with your "
        "own tooling; smolvec never changes your database.",
        "sources": {f.evidence["source"]: f.chunk_ids for f in orphans},
    }
    path.write_text(json.dumps(body, indent=2), encoding="utf-8")
    return path
