from __future__ import annotations

from smolvec.checks.base import CheckResult, Finding
from smolvec.fixes.writers import DELETE, REEMBED, clear_fixes, id_lists, write_fixes


def _read(path):
    return path.read_text(encoding="utf-8").splitlines()


def test_planted_fix_lists(planted, tmp_path):
    index, _, checkup, _ = planted
    p = index.planted
    entries = write_fixes(tmp_path, checkup.results)
    delete = _read(tmp_path / "fixes" / DELETE)
    reembed = _read(tmp_path / "fixes" / REEMBED)

    by_source: dict[str, list[str]] = {}
    for cid, src in zip(index.ids, index.sources, strict=True):
        by_source.setdefault(src, []).append(cid)
    orphans = {c for s in p.orphan_sources for c in by_source[s]}
    text_dups = next(c for c in checkup.results if c.check == "duplicates")
    extra_copies = {
        c
        for f in text_dups.findings
        if f.kind == "exact_text_duplicate"
        for c in f.chunk_ids
        if c != f.evidence["keeper"]
    }
    assert set(delete) == orphans | extra_copies
    keepers = {f.evidence["keeper"] for f in text_dups.findings if f.kind == "exact_text_duplicate"}
    assert not keepers & set(delete)

    stale = {c for s in p.stale_sources for c in by_source[s]}
    broken = set(p.nan_vectors + p.inf_vectors + p.zero_vectors)
    assert set(reembed) <= stale | broken
    assert broken <= set(reembed)
    assert not set(p.norm_outliers) & set(delete + reembed)  # advice only
    assert len(delete) == len(set(delete)) and len(reembed) == len(set(reembed))
    assert not set(delete) & set(reembed)

    paths = {e["path"]: e for e in entries}
    assert paths[f"fixes/{DELETE}"]["count"] == len(delete)
    assert paths[f"fixes/{DELETE}"]["reasons"]["orphan_source"] == len(orphans)
    assert paths[f"fixes/{REEMBED}"]["reasons"]["nan"] == len(p.nan_vectors)


def _f(kind, ids, keeper):
    return Finding("duplicates", kind, ids, "high", {"keeper": keeper}, "")


def test_only_high_confidence_and_safe_kinds():
    results = [
        CheckResult(
            "duplicates",
            {},
            [
                Finding(
                    "duplicates", "near_duplicate_group", ["a", "b"], "high", {"keeper": "a"}, ""
                ),
                Finding(
                    "duplicates", "exact_text_duplicate", ["c", "d"], "high", {"keeper": "c"}, ""
                ),
            ],
        ),
        CheckResult(
            "staleness",
            {},
            [
                Finding("staleness", "orphan_source", ["e"], "medium", {}, ""),
                Finding("staleness", "stale_source", ["f"], "medium", {}, ""),
                Finding("staleness", "stale_source", ["g"], "high", {}, ""),
            ],
        ),
        CheckResult("broken", {}, [Finding("broken", "norm_outlier", ["h"], "high", {}, "")]),
    ]
    lists = id_lists(results)
    assert lists[DELETE][0] == ["d"]
    assert lists[REEMBED][0] == ["g"]


def test_empty_lists_not_written_and_old_files_cleared(tmp_path):
    fixes = tmp_path / "fixes"
    fixes.mkdir()
    for name in (DELETE, REEMBED, "delete_orphans.json", "compression_config.faiss.py"):
        (fixes / name).write_text("old", encoding="utf-8")
    (fixes / "mine.txt").write_text("keep", encoding="utf-8")
    clear_fixes(tmp_path)
    assert write_fixes(tmp_path, [CheckResult("broken", {}, [])]) == []
    assert sorted(p.name for p in fixes.iterdir()) == ["mine.txt"]


def test_config_files_listed(tmp_path):
    cfg = tmp_path / "fixes" / "compression_config.faiss.py"
    cfg.parent.mkdir()
    cfg.write_text("x", encoding="utf-8")
    entries = write_fixes(tmp_path, [], configs=[cfg])
    assert entries == [
        {
            "path": "fixes/compression_config.faiss.py",
            "purpose": "Shrink: compressed index settings for FAISS. Review, then apply yourself.",
            "count": 0,
            "reasons": {},
        }
    ]
