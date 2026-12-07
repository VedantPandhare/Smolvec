import json

import pytest

from smolvec.checks.staleness import check_staleness, write_delete_list
from tests.checks.helpers import snapshot_of
from tests.fixtures.synthetic import METRICS, make_index


def _found(res, kind):
    return {f.evidence["source"] for f in res.findings if f.kind == kind}


@pytest.mark.parametrize("metric", METRICS)
def test_planted_stale_orphan_missing(metric, tmp_path):
    index = make_index(metric=metric)
    snap = snapshot_of(index, tmp_path, hashes=True)
    res = check_staleness(snap.ids, snap.metadata(), index.manifest, hash_field="content_hash")
    p = index.planted
    assert _found(res, "stale_source") == set(p.stale_sources)
    assert _found(res, "orphan_source") == set(p.orphan_sources)
    assert _found(res, "missing_source") == set(p.missing_sources)
    assert {f.confidence for f in res.findings} == {"high"}
    orphan_chunks = {c for f in res.findings if f.kind == "orphan_source" for c in f.chunk_ids}
    expected = {
        cid for cid, s in zip(index.ids, index.sources, strict=True) if s in p.orphan_sources
    }
    assert orphan_chunks == expected
    out = write_delete_list(tmp_path / "rep", res)
    body = json.loads(out.read_text())
    assert set(body["sources"]) == set(p.orphan_sources)


def test_clean_index_has_no_findings(tmp_path):
    index = make_index(plant=False)
    snap = snapshot_of(index, tmp_path, hashes=True)
    res = check_staleness(snap.ids, snap.metadata(), index.manifest, hash_field="content_hash")
    assert res.findings == [] and write_delete_list(tmp_path, res) is None


def test_no_hash_field_reports_unknown(tmp_path):
    index = make_index()
    snap = snapshot_of(index, tmp_path)
    res = check_staleness(snap.ids, snap.metadata(), index.manifest)
    assert res.summary["stale"].startswith("unknown")
    assert not _found(res, "stale_source")
    assert _found(res, "orphan_source") == set(index.planted.orphan_sources)


def test_ids_that_dont_line_up_stop(tmp_path):
    index = make_index(n=200, plant=False)
    snap = snapshot_of(index, tmp_path)
    manifest = {f"other-{i}": "h" for i in range(len(index.manifest))}
    res = check_staleness(snap.ids, snap.metadata(), manifest)
    assert res.summary["status"].startswith("stopped") and res.findings == []


def test_suffix_matched_ids_are_medium(tmp_path):
    ids = ["c1", "c2"]
    meta = [{"source": "/srv/docs/a.md", "h": "old"}, {"source": "docs/b.md", "h": "same"}]
    res = check_staleness(ids, meta, {"a.md": "new", "docs/b.md": "same"}, hash_field="h")
    (f,) = res.findings
    assert f.kind == "stale_source" and f.confidence == "medium" and f.chunk_ids == ["c1"]


def test_within_mode_skips_missing_and_no_source_field():
    meta = [{"source": "a"}, {}]
    res = check_staleness(["c1", "c2"], meta, {"a": "h", "b": "h"}, mode="within", sample_p=0.1)
    assert res.summary["missing"] == "not measured in within mode"
    assert res.summary["chunks_without_source"] == 1
    assert "within-sample" in res.notes[0]
    res = check_staleness(["c1"], [{}], {"a": "h"})
    assert res.summary["status"].startswith("skipped")
