from __future__ import annotations

import json

import jsonschema
import pytest
from typer.testing import CliRunner

from smolvec import cli
from smolvec.report.schema import load_schema
from tests.checks.helpers import snapshot_of
from tests.fixtures.synthetic import make_index


def _run(args, input=None):
    return CliRunner().invoke(cli.app, args, input=input)


@pytest.fixture(scope="module")
def snap(tmp_path_factory):
    return snapshot_of(make_index(), tmp_path_factory.mktemp("cli-report"))


def _check(snap, out, *extra):
    args = ["check", str(snap.path), "--embedder", "none", "--sample-queries", "500"]
    return _run([*args, "--out", str(out), "--yes", *extra])


def _texts(snap):
    return [t for t in snap.texts() if t]


def test_check_writes_report(snap, tmp_path):
    out = tmp_path / "rep"
    r = _check(snap, out, "--no-shrink")
    assert r.exit_code == 0, r.output
    data = json.loads((out / "report.json").read_text("utf-8"))
    jsonschema.validate(data, load_schema())
    html = (out / "report.html").read_text("utf-8")
    assert "Checkup:" in html and data["contains_text"] is True
    assert (out / "fixes" / "reembed_ids.txt").exists()
    assert {f["path"] for f in data["fixes"]} >= {"fixes/reembed_ids.txt"}
    assert "report.html" in " ".join(r.output.split())


def test_no_text_leaves_no_chunk_text(snap, tmp_path):
    out = tmp_path / "rep"
    r = _check(snap, out, "--no-shrink", "--no-text")
    assert r.exit_code == 0, r.output
    both = (out / "report.json").read_text("utf-8") + (out / "report.html").read_text("utf-8")
    assert not any(t[:60] in both for t in _texts(snap))
    assert json.loads((out / "report.json").read_text("utf-8"))["contains_text"] is False


def test_json_copy_and_open(snap, tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(cli, "_open_in_browser", opened.append)
    js = tmp_path / "copy.json"
    r = _check(snap, tmp_path / "rep", "--no-shrink", "--json", str(js), "--open")
    assert r.exit_code == 0, r.output
    assert json.loads(js.read_text("utf-8")) == json.loads(
        (tmp_path / "rep" / "report.json").read_text("utf-8")
    )
    assert opened == [tmp_path / "rep" / "report.html"]


def test_shrink_writes_report(snap, tmp_path):
    out = tmp_path / "rep"
    r = _run(["shrink", str(snap.path), "--sample-queries", "300", "--out", str(out)])
    assert r.exit_code == 0, r.output
    data = json.loads((out / "report.json").read_text("utf-8"))
    jsonschema.validate(data, load_schema())
    assert [c["check"] for c in data["checks"]] == ["shrink"]
    assert any(f["path"] == "fixes/compression_config.faiss.py" for f in data["fixes"])
    assert "<svg" in (out / "report.html").read_text("utf-8")


def test_report_command_rerenders_without_text(snap, tmp_path):
    src = tmp_path / "rep"
    assert _check(snap, src, "--no-shrink").exit_code == 0
    shared = tmp_path / "shared"
    r = _run(["report", str(src / "report.json"), "--no-text", "--out", str(shared)])
    assert r.exit_code == 0, r.output
    data = json.loads((shared / "report.json").read_text("utf-8"))
    jsonschema.validate(data, load_schema())
    assert data["contains_text"] is False
    html = (shared / "report.html").read_text("utf-8")
    assert not any(t[:60] in html for t in _texts(snap))
    assert (shared / "fixes" / "reembed_ids.txt").exists()  # ids only, copied along
    assert json.loads((src / "report.json").read_text("utf-8"))["contains_text"] is True


def test_report_command_rejects_other_files(tmp_path):
    bad = tmp_path / "x.json"
    bad.write_text('{"schema_version": "9.0"}', encoding="utf-8")
    assert _run(["report", str(bad)]).exit_code == 2
    assert _run(["report", str(tmp_path / "missing.json")]).exit_code == 2
