from __future__ import annotations

import copy
import json

import jsonschema
import pytest

from smolvec.checks.base import CheckResult, Finding
from smolvec.checks.run import Checkup
from smolvec.report.build import PREVIEW_CHARS, PREVIEW_CHUNKS, build_report, status_of
from smolvec.report.schema import load_schema


def _report(planted, **kw):
    _, snap, checkup, _ = planted
    texts = dict(zip(snap.ids, snap.texts(), strict=True))
    return build_report(checkup, snap.meta, texts=kw.pop("texts", texts), **kw)


def test_report_validates_and_is_json(planted):
    report = _report(planted)
    jsonschema.validate(report, load_schema())
    assert json.loads(json.dumps(report)) == report  # plain JSON types only
    assert report["schema_version"] == "1.0"
    assert report["snapshot"]["name"] == planted[1].meta.name
    assert report["context"]["mode"] == "full"
    checks = [c["check"] for c in report["checks"]]
    assert checks == [
        "broken",
        "duplicates",
        "hubs",
        "mixed_model",
        "reachability",
        "staleness",
        "shrink",
    ]


def test_statuses_and_headlines(planted):
    by = {c["check"]: c for c in _report(planted)["checks"]}
    assert by["broken"]["status"] == "attention"
    assert by["duplicates"]["status"] == "attention"
    assert by["staleness"]["status"] == "attention"
    assert by["shrink"]["status"] == "ok"  # a saving is advice, not a problem
    assert "less memory" in by["shrink"]["headline"]
    assert "duplicate rate" in by["duplicates"]["headline"]
    for c in by.values():
        assert c["headline"]


@pytest.mark.parametrize(
    ("summary", "kinds", "expected"),
    [
        ({"status": "skipped: no stored chunk text"}, [], "not_measured"),
        ({"status": "stopped: source ids don't match the manifest"}, [], "not_measured"),
        ({"status": "not measurable at this sample size"}, [], "not_measured"),
        ({}, [], "ok"),
        ({}, ["popular_chunk", "unused_chunks", "compression_opportunity"], "ok"),
        ({}, ["bad_hub"], "attention"),
        (
            {"status": "estimate", "never_retrieved": 240, "expected_by_chance": 0.1},
            [],
            "attention",
        ),
        ({"status": "estimate", "never_retrieved": 6, "expected_by_chance": 2.0}, [], "ok"),
    ],
)
def test_status_rules(summary, kinds, expected):
    findings = [Finding("x", k, [], "high", {}, "") for k in kinds]
    assert status_of(CheckResult("x", summary, findings).to_dict()) == expected


def test_previews_capped_and_removable(planted):
    report = _report(planted)
    dup = next(c for c in report["checks"] if c["check"] == "duplicates")
    f = dup["findings"][0]
    assert 0 < len(f["previews"]) <= PREVIEW_CHUNKS
    assert all(len(t) <= PREVIEW_CHARS + 1 for t in f["previews"].values())
    assert set(f["previews"]) <= set(f["chunk_ids"])
    assert report["contains_text"] is True

    bare = _report(planted, texts=None)
    assert bare["contains_text"] is False
    assert all(not f["previews"] for c in bare["checks"] for f in c["findings"])
    jsonschema.validate(bare, load_schema())


def test_fixes_listed(planted):
    fixes = [{"path": "fixes/delete_ids.txt", "purpose": "delete", "count": 3, "reasons": {}}]
    report = _report(planted, fixes=fixes)
    assert report["fixes"] == fixes
    jsonschema.validate(report, load_schema())


def test_schema_rejects_drift(planted):
    report = _report(planted)
    bad = copy.deepcopy(report)
    bad["checks"][0]["status"] = "great"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, load_schema())
    bad = copy.deepcopy(report)
    del bad["checks"][0]["findings"]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, load_schema())


def test_text_only_checkup(planted):
    _, snap, checkup, _ = planted
    only = Checkup(checkup.snapshot, checkup.context, [checkup.results[4]])
    report = build_report(only, snap.meta, texts=None)
    jsonschema.validate(report, load_schema())
    assert [c["check"] for c in report["checks"]] == ["reachability"]


def test_headline_exact_duplicate_rate():
    from smolvec.report.build import headline

    r = {
        "check": "duplicates",
        "summary": {"duplicate_rate": 0.02, "ci95": None, "groups_found": 3},
    }
    assert headline(r) == "duplicate rate 2.0%, 3 groups found"
