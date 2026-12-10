from __future__ import annotations

import hashlib
import json
import zipfile

import pytest
from typer.testing import CliRunner

from smolvec import cli, demo
from smolvec.errors import SmolvecError
from tests.adapters.export import to_files
from tests.fixtures.synthetic import make_index


def _run(args, input=None):
    return CliRunner().invoke(cli.app, args, input=input)


@pytest.fixture
def asset(tmp_path, monkeypatch):
    """A tiny demo zip from the planted fixture, served from a file:// URL."""
    index = make_index(n=600)
    build = tmp_path / "build" / demo.FOLDER
    build.mkdir(parents=True)
    to_files(index, build, fmt="jsonl", hashes=True)
    (build / "manifest.json").write_text(json.dumps(index.manifest), encoding="utf-8")
    (build / "smolvec.toml").write_text(
        '[source]\ncontent_hash_field = "content_hash"\n', encoding="utf-8"
    )
    (build / "PLANTED.md").write_text("# planted\n", encoding="utf-8")
    zpath = tmp_path / "demo.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        for p in build.iterdir():
            z.write(p, f"{demo.FOLDER}/{p.name}")
    data = zpath.read_bytes()
    monkeypatch.setattr(demo, "DEMO_URL", zpath.as_uri())
    monkeypatch.setattr(demo, "DEMO_SIZE", len(data))
    monkeypatch.setattr(demo, "DEMO_SHA256", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(demo, "DEMO_METRIC", index.metric)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(cli, "_open_in_browser", lambda path: None)
    return work


def test_demo_asks_then_reports(asset):
    r = _run(["demo"], input="n\n")
    assert r.exit_code == 0 and "Cancelled" in r.output
    assert not (asset / ".smolvec" / "datasets").exists()

    r = _run(["demo", "--no-open"], input="y\n")
    assert r.exit_code == 0, r.output
    report = json.loads(
        (asset / ".smolvec" / "reports" / "demo" / "report.json").read_text("utf-8")
    )
    statuses = {c["check"]: c["status"] for c in report["checks"]}
    assert statuses["broken"] == "attention" and statuses["staleness"] == "attention"
    assert "CC BY-NC" in r.output

    # second run: no download, no question, the same snapshot
    r = _run(["demo", "--no-open"])
    assert r.exit_code == 0, r.output
    assert "Download" not in r.output


def test_demo_yes_and_open(asset, monkeypatch):
    opened = []
    monkeypatch.setattr(cli, "_open_in_browser", opened.append)
    r = _run(["demo", "--yes"])
    assert r.exit_code == 0, r.output
    assert opened and opened[0].name == "report.html"


def test_bad_checksum_stops_and_cleans_up(asset, monkeypatch):
    monkeypatch.setattr(demo, "DEMO_SHA256", "0" * 64)
    r = _run(["demo", "--yes"])
    assert r.exit_code == 3, r.output
    assert "checksum" in r.output
    data = asset / ".smolvec" / "datasets" / "demo"
    assert not any(data.rglob("*.zip*")) and not (data / demo.FOLDER).exists()


def test_demo_from_file_needs_no_network(asset, monkeypatch, tmp_path):
    zpath = tmp_path / "demo.zip"
    monkeypatch.setattr(demo, "DEMO_URL", "https://invalid.example/never-used.zip")
    r = _run(["demo", "--no-open", "--from-file", str(zpath)])
    assert r.exit_code == 0, r.output
    assert (asset / ".smolvec" / "reports" / "demo" / "report.json").exists()
    assert zpath.exists()  # the user's own file is kept


def test_demo_from_file_refuses_a_wrong_file(asset, tmp_path):
    wrong = tmp_path / "other.zip"
    with zipfile.ZipFile(wrong, "w") as z:
        z.writestr(f"{demo.FOLDER}/x.txt", "x")
    r = _run(["demo", "--no-open", "--from-file", str(wrong)])
    assert r.exit_code == 3, r.output
    assert "checksum" in r.output
    r = _run(["demo", "--no-open", "--from-file", str(tmp_path / "missing.zip")])
    assert r.exit_code != 0 and "missing.zip" in r.output


def test_extract_refuses_unsafe_paths(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr(f"{demo.FOLDER}/../evil.txt", "x")
    with pytest.raises(SmolvecError, match="unexpected path"):
        demo.extract(bad, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()
