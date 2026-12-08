import json

import numpy as np
import pytest
from typer.testing import CliRunner

from smolvec import cli, service
from smolvec.checks.run import VectorCheckOptions, auto_queries, run_vector_checks
from smolvec.snapshot import take_snapshot
from tests.checks.helpers import snapshot_of
from tests.fixtures.synthetic import METRICS, make_index


def _ids(checkup, check, kind):
    r = next(r for r in checkup.results if r.check == check)
    return {cid for f in r.findings if f.kind == kind for cid in f.chunk_ids}


@pytest.mark.parametrize("metric", METRICS)
def test_full_pipeline_finds_planted_problems(metric, tmp_path):
    index = make_index(metric=metric)
    snap = snapshot_of(index, tmp_path)
    checkup = run_vector_checks(snap, VectorCheckOptions(queries=3000))
    p = index.planted
    assert _ids(checkup, "broken", "nan") == set(p.nan_vectors)
    assert _ids(checkup, "broken", "norm_outlier") == set(p.norm_outliers)
    dup_rows = {c for g in p.duplicate_groups for c in g}
    assert _ids(checkup, "duplicates", "near_duplicate_group") == dup_rows
    bad = _ids(checkup, "hubs", "bad_hub")
    assert set(p.hubs) <= bad
    extra = bad - set(p.hubs) - set(p.norm_outliers)  # x50 vectors are real hubs under dot
    assert len(extra) <= 0.01 * len(index.ids)
    mixed = _ids(checkup, "mixed_model", "possible_second_model")
    assert len(mixed & set(p.mixed_model)) >= 95
    assert checkup.context["queries"] == len(index.ids) - 6


def test_clean_pipeline_has_almost_no_findings(tmp_path):
    index = make_index(plant=False)
    checkup = run_vector_checks(snapshot_of(index, tmp_path))
    problems = [f for r in checkup.results for f in r.findings if f.kind != "popular_chunk"]
    assert len(problems) <= 0.01 * len(index.ids)
    assert all(f.kind != "near_duplicate_group" for f in problems)


def test_within_mode_results_are_labelled(tmp_path):
    from smolvec.adapters.files import FilesAdapter
    from tests.adapters.export import to_files

    index = make_index(plant=False)
    vectors, records = to_files(index, tmp_path)
    snap = take_snapshot(
        FilesAdapter(vectors, "cosine", records),
        root=tmp_path / "s",
        name="w",
        mode="within",
        sample_p=0.5,
    )
    checkup = run_vector_checks(snap)
    for r in checkup.results:
        assert r.notes[0].startswith("within-sample estimate (p = 50.0%)")


def test_auto_queries():
    assert auto_queries(2000, 384) == 2000
    assert auto_queries(1_000_000, 768) == 5000
    assert auto_queries(5_000_000, 768) > 5000
    assert auto_queries(50_000_000, 768) == 20_000
    assert auto_queries(1_000_000, 768, requested=300) == 300


def test_cli_check(tmp_path):
    index = make_index()
    snap = snapshot_of(index, tmp_path)
    out = tmp_path / "r.json"
    result = CliRunner().invoke(
        cli.app,
        [
            "check",
            str(snap.path),
            "--json",
            str(out),
            "--sample-queries",
            "1500",
            "--full-dedup",
            "--out",
            str(tmp_path / "report"),
        ],
    )
    assert result.exit_code == 0, result.output
    for word in ("broken", "duplicates", "hubs", "mixed_model", "bad_hub"):
        assert word in result.output
    data = json.loads(out.read_text())
    assert data["context"]["queries"] == 1500
    dup = next(r for r in data["checks"] if r["check"] == "duplicates")
    assert dup["summary"]["mode"] == "full"
    assert dup["summary"]["groups_found"] == 10


def test_cli_check_unknown_snapshot(tmp_path):
    result = CliRunner().invoke(cli.app, ["check", "nope", "--root", str(tmp_path)])
    assert result.exit_code == 2


def test_cli_asks_before_long_check(tmp_path, monkeypatch):
    snap = snapshot_of(make_index(plant=False), tmp_path)
    monkeypatch.setattr(service, "estimate_check_seconds", lambda *a: 10_000.0)
    result = CliRunner().invoke(cli.app, ["check", str(snap.path)], input="n\n")
    assert result.exit_code == 0 and "Cancelled" in result.output
    assert np.isfinite(1.0)
