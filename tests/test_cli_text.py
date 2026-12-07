"""CLI: text-based checks with a stub embedder and writer (no network, no models)."""

import json
import socket

import numpy as np
import pytest
from typer.testing import CliRunner

from smolvec import cli, cli_text
from tests.checks.helpers import snapshot_of
from tests.fixtures.stub_models import StubEmbedder, StubWriter
from tests.fixtures.synthetic import make_index


@pytest.fixture
def stubs(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # caches go to tmp_path/.smolvec
    state = {"rotate": False, "built": []}
    index = make_index()

    def build(kind, **kw):
        state["built"].append(kind)
        return StubEmbedder(index, rotate=state["rotate"])

    monkeypatch.setattr(cli_text, "build_embedder", build)
    monkeypatch.setattr(cli_text, "is_cached", lambda repo: True)
    monkeypatch.setattr(cli_text, "local_available", lambda: False)
    monkeypatch.setattr(cli_text, "default_factory", lambda **kw: lambda spec: StubWriter())
    snap = snapshot_of(index, tmp_path)
    return index, snap, state


def _run(args, input=None):
    return CliRunner().invoke(cli.app, args, input=input)


def test_full_text_check_with_stubs(stubs, tmp_path):
    index, snap, state = stubs
    out = tmp_path / "r.json"
    r = _run(
        [
            "check",
            str(snap.path),
            "--embedder",
            "st:stub",
            "--questions",
            "sentence",
            "--json",
            str(out),
            "--out",
            str(tmp_path / "rep"),
            "--yes",
        ]
    )
    assert r.exit_code == 0, r.output
    assert state["built"] == ["st:stub"] and "verified" in r.output
    data = json.loads(out.read_text())
    reach = next(x for x in data["results"] if x["check"] == "reachability")
    found = {f["chunk_ids"][0] for f in reach["findings"] if f["kind"] == "unreachable_chunk"}
    sampled = reach["summary"]["sampled"]
    assert sampled == 500
    assert reach["summary"]["verification"]["status"] == "passed"
    assert found <= set(index.planted.unreachable) | index.planted.special_chunk_ids
    shrink = next(x for x in data["results"] if x["check"] == "shrink")
    assert shrink["summary"]["query_source"] == "generated"
    assert shrink["summary"]["required_overlap"] == pytest.approx(0.95)  # no pseudo margin
    assert shrink["summary"]["grid"][0]["own_question_hit_at_10"] is not None


def test_embedder_none_is_offline(stubs, monkeypatch, tmp_path):
    _, snap, state = stubs

    def no_network(*a, **kw):
        raise AssertionError("network used")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    out = tmp_path / "r.json"
    r = _run(["check", str(snap.path), "--embedder", "none", "--no-shrink", "--json", str(out)])
    assert r.exit_code == 0, r.output
    assert state["built"] == []
    data = json.loads(out.read_text())
    checks = [x["check"] for x in data["results"]]
    assert checks == ["broken", "duplicates", "hubs", "mixed_model", "reachability"]
    reach = data["results"][-1]
    assert reach["summary"]["method"] == "geometry estimate"


def test_download_declined(stubs, monkeypatch):
    _, snap, state = stubs
    monkeypatch.setattr(cli_text, "is_cached", lambda repo: False)
    monkeypatch.setattr(cli_text, "download_size", lambda repo: 130 * 2**20)
    r = _run(["check", str(snap.path), "--embedder", "st:some/model", "--no-shrink"], input="n\n")
    assert r.exit_code == 0, r.output
    assert "not downloaded yet (130.0 MB" in r.output and state["built"] == []
    assert "declined" in r.output


def test_remote_needs_allow_remote(stubs):
    _, snap, _ = stubs
    r = _run(["check", str(snap.path), "--embedder", "gemini:gemini-embedding-001", "--yes"])
    assert r.exit_code == 2 and "--allow-remote" in r.output
    assert "human reviewers may read it" in " ".join(r.output.split())
    r = _run(["check", str(snap.path), "--embedder", "st:stub", "--questions", "gemini:x", "--yes"])
    assert r.exit_code == 2 and "--allow-remote" in r.output


def test_failed_gate_skips_text_checks_only(stubs, tmp_path):
    _, snap, state = stubs
    state["rotate"] = True
    out = tmp_path / "r.json"
    r = _run(["check", str(snap.path), "--embedder", "st:stub", "--no-shrink", "--json", str(out)])
    assert r.exit_code == 0, r.output
    data = json.loads(out.read_text())
    reach = data["results"][-1]
    assert reach["summary"]["status"] == "skipped: embedder failed verification"
    assert len(data["results"]) == 5  # vector checks still ran
    r = _run(["check", str(snap.path), "--embedder", "st:stub", "--text-only"])
    assert r.exit_code == 2
    r = _run(
        [
            "check",
            str(snap.path),
            "--embedder",
            "st:stub",
            "--text-only",
            "--trust-embedder",
            "--questions",
            "sentence",
            "--json",
            str(out),
        ]
    )
    assert r.exit_code == 0, r.output
    data = json.loads(out.read_text())
    assert [x["check"] for x in data["results"]] == ["reachability"]
    assert "embedder unverified" in data["results"][0]["notes"]


def test_query_log_drives_hubs_shrink_and_unused(stubs, tmp_path):
    index, snap, _ = stubs
    log = tmp_path / "log.jsonl"
    with log.open("w", encoding="utf-8") as f:
        for i in range(0, 600):
            f.write(json.dumps({"query": f"q{i}", "vector": index.questions[i].tolist()}) + "\n")
    out = tmp_path / "r.json"
    r = _run(
        [
            "check",
            str(snap.path),
            "--embedder",
            "st:stub",
            "--questions",
            "sentence",
            "--queries",
            str(log),
            "--json",
            str(out),
            "--out",
            str(tmp_path / "rep"),
            "--yes",
        ]
    )
    assert r.exit_code == 0, r.output
    data = json.loads(out.read_text())
    by = {x["check"]: x for x in data["results"]}
    assert data["context"]["query_source"] == "log"
    assert by["shrink"]["summary"]["query_source"] == "log"
    assert by["reachability"]["summary"]["usage"] == "from query log"
    assert by["reachability"]["summary"]["unused"]["count"] > 0
    assert np.isfinite(by["shrink"]["summary"]["required_overlap"])


def test_local_writer_sample_fits_time_budget(stubs, monkeypatch, tmp_path):
    _, snap, _ = stubs
    monkeypatch.setattr(cli_text, "local_available", lambda: True)
    out = tmp_path / "r.json"
    r = _run(
        [
            "check",
            str(snap.path),
            "--embedder",
            "st:stub",
            "--questions",
            "local:tiny/m",
            "--no-shrink",
            "--json",
            str(out),
            "--yes",
        ]
    )
    assert r.exit_code == 0, r.output
    reach = json.loads(out.read_text())["results"][-1]
    assert reach["summary"]["sampled"] == 200
    assert any("200 of 500 chunks sampled to fit" in n for n in reach["notes"])
