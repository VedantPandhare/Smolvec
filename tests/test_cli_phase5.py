import json

from typer.testing import CliRunner

from smolvec import cli, cli_text
from tests.checks.helpers import snapshot_of
from tests.fixtures.stub_models import StubEmbedder, StubWriter
from tests.fixtures.synthetic import make_index


def _run(args, input=None):
    return CliRunner().invoke(cli.app, args, input=input)


def test_manifest_command(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("alpha", encoding="utf-8")
    out = tmp_path / "m.json"
    r = _run(["manifest", str(docs), "--out", str(out)])
    assert r.exit_code == 0, r.output
    assert list(json.loads(out.read_text())) == ["a.md"]
    assert _run(["manifest", str(tmp_path / "nope")]).exit_code == 2


def test_check_with_manifest(tmp_path):
    index = make_index()
    snap = snapshot_of(index, tmp_path, hashes=True)
    m = tmp_path / "manifest.json"
    m.write_text(json.dumps(index.manifest), encoding="utf-8")
    cfg = tmp_path / "smolvec.toml"
    cfg.write_text('[source]\ncontent_hash_field = "content_hash"\n', encoding="utf-8")
    out = tmp_path / "r.json"
    rep = tmp_path / "rep"
    r = _run(
        [
            "check",
            str(snap.path),
            "--config",
            str(cfg),
            "--manifest",
            str(m),
            "--embedder",
            "none",
            "--no-shrink",
            "--json",
            str(out),
            "--out",
            str(rep),
            "--yes",
        ]
    )
    assert r.exit_code == 0, r.output
    stale = next(x for x in json.loads(out.read_text())["results"] if x["check"] == "staleness")
    assert stale["summary"]["stale"]["sources"] == len(index.planted.stale_sources)
    assert stale["summary"]["missing"]["sources"] == len(index.planted.missing_sources)
    assert (rep / "fixes" / "delete_orphans.json").exists()


def test_diff_gate_exit_codes(tmp_path):
    a = snapshot_of(make_index(plant=False), tmp_path, "a")
    b = snapshot_of(make_index(plant=True), tmp_path, "b")
    md = tmp_path / "d.md"
    js = tmp_path / "d.json"
    r = _run(["diff", str(a.path), str(a.path), "--gate", "--sample-queries", "1000", "--yes"])
    assert r.exit_code == 0, r.output
    r = _run(
        [
            "diff",
            str(a.path),
            str(b.path),
            "--gate",
            "--max-new-hubs",
            "2",
            "--sample-queries",
            "1000",
            "--markdown",
            str(md),
            "--json",
            str(js),
            "--yes",
        ]
    )
    assert r.exit_code == 1, r.output
    assert "Gate failed" in r.output and "new broken vectors" in r.output
    assert "| new bad hubs |" in md.read_text()
    assert json.loads(js.read_text())["summary"]["checks"]["broken"]["change"] > 0
    r = _run(["diff", str(a.path), str(b.path), "--sample-queries", "1000", "--yes"])
    assert r.exit_code == 0  # no --gate: report only


def test_diff_with_embedder_compares_hit_rates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    index = make_index()
    monkeypatch.setattr(cli_text, "build_embedder", lambda kind, **kw: StubEmbedder(index))
    monkeypatch.setattr(cli_text, "is_cached", lambda repo: True)
    monkeypatch.setattr(cli_text, "local_available", lambda: False)
    monkeypatch.setattr(cli_text, "default_factory", lambda **kw: lambda spec: StubWriter())
    a = snapshot_of(index, tmp_path, "a")
    js = tmp_path / "d.json"
    r = _run(
        [
            "diff",
            str(a.path),
            str(a.path),
            "--embedder",
            "st:stub",
            "--questions",
            "sentence",
            "--sample-queries",
            "1000",
            "--gate",
            "--json",
            str(js),
            "--yes",
        ]
    )
    assert r.exit_code == 0, r.output
    hit = json.loads(js.read_text())["summary"]["own_question_hit_rate"]
    assert hit["a"] == hit["b"] and hit["a"] > 0.9 and hit["change"] == 0
