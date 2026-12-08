import json
from dataclasses import replace

import numpy as np
import pytest
from typer.testing import CliRunner

from smolvec import cli, service
from smolvec.checks.run import VectorCheckOptions, run_vector_checks
from smolvec.shrink.run import ShrinkOptions, estimate_shrink_seconds, run_shrink
from smolvec.snapshot import Snapshot
from tests.checks.helpers import snapshot_of
from tests.fixtures.synthetic import make_index


def _with_meta(snap: Snapshot, **changes) -> Snapshot:
    meta = replace(snap.meta, **changes)
    (snap.path / "meta.json").write_text(meta.to_json(), encoding="utf-8")
    return Snapshot.open(snap.path)


@pytest.fixture(scope="module")
def snap(tmp_path_factory):
    return snapshot_of(make_index(plant=False), tmp_path_factory.mktemp("shrink"))


def test_run_shrink_measures_the_grid(snap):
    out = run_shrink(snap, ShrinkOptions(queries=300))
    cells = {(r.cell.dims, r.cell.precision, r.oversample) for r in out.rows}
    assert (384, "float32", 1) in cells and (128, "binary", 8) in cells
    full = next(r for r in out.rows if (r.cell.dims, r.cell.precision) == (384, "float32"))
    assert full.tolerant == pytest.approx(1.0)
    res = out.result
    assert res.check == "shrink"
    assert res.summary["queries"] == 300
    assert res.summary["required_overlap"] == pytest.approx(0.99)  # pseudo-query margin
    assert res.summary["recommended"]["overlap_at_10"] >= 0.99 or not out.recommendation.met
    assert any("query source: pseudo" in n for n in res.notes)
    for f in res.findings:
        assert f.evidence and f.confidence in ("high", "medium", "low")


def test_recommendation_is_a_finding_with_evidence(snap):
    out = run_shrink(snap, ShrinkOptions(queries=300))
    if out.recommendation.met and out.recommendation.row.relative_size < 1:
        (f,) = out.result.findings
        assert f.kind == "compression_opportunity"
        assert {"overlap_at_10", "ci95", "memory_saving"} <= set(f.evidence)


def test_reusing_the_check_search_gives_the_same_numbers(snap):
    checkup = run_vector_checks(snap, VectorCheckOptions(queries=600))
    reused = run_shrink(snap, ShrinkOptions(queries=300), checkup=checkup)
    fresh = run_shrink(snap, ShrinkOptions(queries=300))
    assert reused.reused_search
    assert [r.to_dict() for r in reused.rows] == [r.to_dict() for r in fresh.rows]


def test_pinecone_shows_dimension_rows_only(snap):
    pine = _with_meta(snap, source_type="pinecone")
    out = run_shrink(pine, ShrinkOptions(queries=200))
    assert {r.cell.precision for r in out.rows} == {"float32"}
    assert any("Pinecone" in n for n in out.result.notes)
    _with_meta(snap, source_type="files")


def test_within_and_incomplete_are_labelled(snap):
    w = _with_meta(snap, mode="within", sample_p=0.25, complete=False, note="budget reached")
    notes = run_shrink(w, ShrinkOptions(queries=200)).result.notes
    assert notes[0].startswith("Snapshot is incomplete")
    assert any(n.startswith("within-sample estimate (p = 25.0%)") for n in notes)
    assert any("either way" in n for n in notes)
    _with_meta(snap, mode="full", sample_p=1.0, complete=True, note=None)


def test_within_mode_recommendation_needs_a_margin(snap):
    w = _with_meta(snap, mode="within", sample_p=0.25)
    out = run_shrink(w, ShrinkOptions(queries=300))
    assert out.recommendation.target == pytest.approx(0.99)
    assert out.result.summary["required_overlap"] == pytest.approx(0.99)
    assert out.recommendation.row.tolerant >= 0.99 or not out.recommendation.met
    _with_meta(snap, mode="full", sample_p=1.0, complete=True, note=None)


def test_truncation_warning_on_non_matryoshka_data(snap):
    notes = run_shrink(snap, ShrinkOptions(queries=300)).result.notes
    assert any("Matryoshka" in n for n in notes)


def test_estimate_scales_with_grid():
    small = estimate_shrink_seconds(1_000_000, 384, 1000, "files")
    big = estimate_shrink_seconds(1_000_000, 768, 1000, "files")
    pine = estimate_shrink_seconds(1_000_000, 768, 1000, "pinecone")
    assert big > small > 0
    assert pine < big


def test_cli_shrink_writes_configs(snap, tmp_path):
    out = tmp_path / "out"
    js = tmp_path / "s.json"
    result = CliRunner().invoke(
        cli.app,
        ["shrink", str(snap.path), "--sample-queries", "300", "--out", str(out), "--json", str(js)],
    )
    assert result.exit_code == 0, result.output
    assert "Recommended" in result.output
    assert (out / "fixes" / "compression_config.faiss.py").exists()
    data = json.loads(js.read_text())
    (shrink,) = data["checks"]
    assert shrink["check"] == "shrink" and shrink["summary"]["grid"]


def test_cli_shrink_asks_before_long_run(snap, monkeypatch):
    monkeypatch.setattr(service, "estimate_shrink_seconds", lambda *a: 10_000.0)
    result = CliRunner().invoke(cli.app, ["shrink", str(snap.path)], input="n\n")
    assert result.exit_code == 0 and "Cancelled" in result.output


def test_cli_check_includes_shrink_unless_skipped(snap, tmp_path):
    js = tmp_path / "c.json"
    args = ["check", str(snap.path), "--sample-queries", "500", "--json", str(js)]
    result = CliRunner().invoke(cli.app, [*args, "--out", str(tmp_path / "o")])
    assert result.exit_code == 0, result.output
    checks = [r["check"] for r in json.loads(js.read_text())["checks"]]
    assert "shrink" in checks
    result = CliRunner().invoke(cli.app, [*args, "--no-shrink"])
    assert result.exit_code == 0, result.output
    assert "shrink" not in [r["check"] for r in json.loads(js.read_text())["checks"]]
    assert np.isfinite(1.0)


def test_margins_do_not_stack(snap):
    w = _with_meta(snap, mode="within", sample_p=0.25)
    assert run_shrink(w, ShrinkOptions(queries=200)).recommendation.target == pytest.approx(0.99)
    _with_meta(snap, mode="full", sample_p=1.0)


def test_real_queries_need_no_pseudo_margin(snap):
    out = run_shrink(snap, ShrinkOptions(queries=200, query_source="log"))
    assert out.recommendation.target == pytest.approx(0.95)
    assert not any("needs" in n for n in out.result.notes)
