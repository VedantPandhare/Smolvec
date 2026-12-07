import dataclasses

import numpy as np
import pytest

from smolvec.checks.run import VectorCheckOptions
from smolvec.diff import (
    GateThresholds,
    changes,
    evaluate_gate,
    markdown,
    match_snapshots,
    neighbour_overlap,
    run_diff,
)
from tests.checks.helpers import snapshot_of
from tests.fixtures.synthetic import make_index

OPTS = VectorCheckOptions(queries=1500)


def _pair(tmp_path, a_index, b_index):
    return snapshot_of(a_index, tmp_path, "a"), snapshot_of(b_index, tmp_path, "b")


def test_identical_snapshots_show_no_changes(tmp_path):
    index = make_index()
    a, b = _pair(tmp_path, index, index)
    res = run_diff(a, b, vector_opts=OPTS)
    s = res.summary
    assert s["matching"] == {"method": "id", "matched": len(index.ids), "rate": 1.0}
    assert (s["added"], s["removed"], s["changed"]) == (0, 0, 0)
    assert s["neighbour_overlap"]["mean"] == 1.0 and not s["model_changed"]
    assert s["checks"]["bad_hubs"]["new"] == 0
    assert s["checks"]["duplicate_rate"]["change"] == 0
    assert not res.gate_failed
    status = {g["threshold"]: g["status"] for g in res.gate}
    assert status["own-question hit-rate drop"] == "not measured"
    assert "smolvec diff" in markdown(res)


def test_reided_copy_matched_by_content_hash(tmp_path):
    index = make_index()
    reided = dataclasses.replace(index, ids=[f"new-{i}" for i in range(len(index.ids))])
    a, b = _pair(tmp_path, index, reided)
    m = match_snapshots(a.ids, b.ids, a.texts(), b.texts())
    assert m.method == "content hash" and m.rate >= 0.99
    s, model_changed, _ = changes(a, b, m)
    assert not model_changed and s["added"] == len(index.ids) - m.matched


def test_planted_edits_counted(tmp_path):
    index = make_index(plant=False)
    texts = list(index.texts)
    vecs = index.vectors.copy()
    rng = np.random.default_rng(1)
    for r in range(5):
        texts[r] = "edited " + texts[r]
    for r in range(5, 12):
        vecs[r] = vecs[r] + 0.3 * rng.standard_normal(vecs.shape[1]).astype(np.float32)
    keep = list(range(10, len(index.ids)))  # rows 0-9 removed... except edits above
    b_index = dataclasses.replace(index, texts=texts, vectors=vecs)
    b_index = dataclasses.replace(
        b_index,
        ids=[b_index.ids[i] for i in keep] + ["extra-1", "extra-2"],
        vectors=np.vstack([b_index.vectors[keep], index.vectors[:2]]),
        texts=[b_index.texts[i] for i in keep] + ["x one", "x two"],
        sources=[b_index.sources[i] for i in keep] + ["s", "s"],
        questions=np.vstack([index.questions[keep], index.questions[:2]]),
        indexed_hashes=[],
    )
    a, b = _pair(tmp_path, index, b_index)
    m = match_snapshots(a.ids, b.ids, a.texts(), b.texts())
    s, _, _ = changes(a, b, m)
    assert (s["added"], s["removed"], s["changed"]) == (2, 10, 2)  # rows 10, 11 changed


def test_perturbation_lowers_overlap_and_rotation_is_model_change(tmp_path):
    index = make_index(plant=False)
    rng = np.random.default_rng(2)
    noisy = index.vectors + 0.5 * rng.standard_normal(index.vectors.shape).astype(np.float32)
    a, b = _pair(tmp_path, index, dataclasses.replace(index, vectors=noisy))
    m = match_snapshots(a.ids, b.ids, None, None)
    ov = neighbour_overlap(a, b, m)
    assert ov["mean"] < 0.9 and ov["share_below_0_5"] > 0
    q, _ = np.linalg.qr(rng.standard_normal((index.vectors.shape[1],) * 2))
    rotated = (index.vectors @ q).astype(np.float32)
    a, c = (
        snapshot_of(index, tmp_path, "a2"),
        snapshot_of(dataclasses.replace(index, vectors=rotated), tmp_path, "c"),
    )
    res = run_diff(a, c, run_checks=False)
    assert res.summary["model_changed"] and res.summary["neighbour_overlap"] is None
    assert any("model changed" in n for n in res.notes)
    status = {g["threshold"]: g["status"] for g in res.gate}
    assert status["mean neighbour overlap"] == "not measured" and not res.gate_failed


def test_gate_fails_on_planted_regression(tmp_path):
    planted = make_index(plant=True)
    a, b = _pair(tmp_path, make_index(plant=False), planted)
    res = run_diff(a, b, vector_opts=OPTS, thresholds=GateThresholds(max_new_hubs=2))
    failed = {g["threshold"] for g in res.gate if g["status"] == "fail"}
    assert {"new bad hubs", "new broken vectors", "duplicate-rate increase"} <= failed
    assert res.summary["checks"]["broken"]["change"] == len(planted.planted.broken)
    assert res.gate_failed


@pytest.mark.parametrize("strict", [False, True])
def test_unmeasured_thresholds(strict):
    rows = evaluate_gate({}, GateThresholds(), strict=strict)
    assert {r["status"] for r in rows} == {"fail" if strict else "not measured"}
    rows = evaluate_gate({"own_question_hit_rate": {"a": 0.9, "b": 0.85}}, GateThresholds())
    assert rows[0]["status"] == "fail" and rows[0]["value"] == 0.05
