import numpy as np
import pytest

from smolvec.checks.reachability import (
    check_reachability,
    non_latin_share,
    reach_sample,
    reachability_estimate,
)
from smolvec.engine.neighbours import exact_search
from smolvec.sampling import pick_queries
from tests.fixtures.stub_models import StubEmbedder, StubWriter
from tests.fixtures.synthetic import METRICS, make_index


def _run(index, rows=None, **kw):
    valid = np.isfinite(index.vectors).all(axis=1) & (np.linalg.norm(index.vectors, axis=1) > 0)
    if rows is None:
        rows = reach_sample(index.ids, valid, index.texts, 10_000)
    texts = [index.texts[r] for r in rows]
    qs = StubWriter().write(texts)
    qv = StubEmbedder(index).embed_queries(qs)
    res = check_reachability(
        index.ids, index.vectors, valid, index.metric, index.texts, rows, qv, questions=qs, **kw
    )
    return res, rows


def _labelled(res, kind):
    return {f.chunk_ids[0] for f in res.findings if f.kind == kind}


@pytest.mark.parametrize("metric", METRICS)
def test_planted_unreachable_and_crowded_out(metric):
    index = make_index(metric=metric)
    res, rows = _run(index)
    p = index.planted
    assert set(p.unreachable) <= _labelled(res, "unreachable_chunk")
    assert set(p.crowded_out) <= _labelled(res, "crowded_out_chunk")
    for f in res.findings:
        if f.chunk_ids[0] in p.crowded_out:
            crowders = set(p.crowded_out[f.chunk_ids[0]])
            assert crowders & set(f.evidence["ranked_above"])
            assert set(f.evidence["ranked_above"]) <= crowders | set(p.hubs) | set(p.norm_outliers)
    # clean chunks: at least 99% reachable
    special = p.special_chunk_ids
    clean = [index.ids[r] for r in rows if index.ids[r] not in special]
    flagged = _labelled(res, "unreachable_chunk") | _labelled(res, "crowded_out_chunk")
    assert len(set(clean) & flagged) <= 0.01 * len(clean)
    assert res.summary["usage"] == "unknown (no query log)"


def test_clean_index_has_no_findings():
    index = make_index(plant=False)
    res, _ = _run(index)
    assert len(res.findings) <= 0.01 * res.summary["sampled"]


def test_sentence_source_is_low_confidence_and_labelled():
    index = make_index()
    res, _ = _run(index, query_source="sentence", labels=["optimistic lower bound"])
    assert res.findings and {f.confidence for f in res.findings} == {"low"}
    assert res.notes[0] == "optimistic lower bound"


def test_cause_tags():
    index = make_index()
    rows = index.rows(list(index.planted.crowded_out))
    crowders = [c for cs in index.planted.crowded_out.values() for c in cs]
    hub_rows = {int(r) for r in index.rows(crowders)}  # pretend the crowders are bad hubs
    res, _ = _run(index, rows=rows, bad_hub_rows=hub_rows)
    for f in res.findings:
        assert any(c.startswith("hub:") for c in f.evidence["likely_causes"])
    # duplicate: a planted duplicate copy with a question of its original ranks below it
    group = index.planted.duplicate_groups[0]
    res, _ = _run(index, rows=index.rows(group), k=1)
    tags = [c for f in res.findings for c in f.evidence["likely_causes"]]
    assert any(t.startswith("duplicate:") for t in tags)
    # boilerplate and too-long text
    texts = list(index.texts)
    r = int(index.rows(index.planted.unreachable[:1])[0])
    texts[r] = "Cookie policy. " + "word " * 5000
    valid = np.isfinite(index.vectors).all(axis=1)
    qv = StubEmbedder(index).embed_queries(StubWriter().write([index.texts[r]]))
    res = check_reachability(
        index.ids, index.vectors, valid, index.metric, texts, np.array([r]), qv
    )
    # single row: median length is its own; boilerplate still tagged
    assert any(c.startswith("boilerplate") for c in res.findings[0].evidence["likely_causes"])


def test_top_k_configuration_tag():
    index = make_index()
    res, _ = _run(index, rows=index.rows(list(index.planted.crowded_out)))
    ranks = [f.evidence["rank"] for f in res.findings]
    tagged = [any(c.startswith("top-k") for c in f.evidence["likely_causes"]) for f in res.findings]
    assert tagged == [r <= 15 for r in ranks]


def test_unused_with_query_log():
    index = make_index(n=300, plant=False)
    hits = np.zeros(len(index.ids), np.int64)
    hits[::2] = 3
    res, rows = _run(index, log_hits=hits)
    unused = [f for f in res.findings if f.kind == "unused_chunks"]
    assert unused and set(unused[0].chunk_ids) == {
        index.ids[r]
        for r in rows
        if hits[r] == 0
        and index.ids[r]
        not in _labelled(res, "unreachable_chunk") | _labelled(res, "crowded_out_chunk")
    }
    assert res.summary["usage"] == "from query log"


def test_missing_questions_are_skipped():
    index = make_index(n=300, plant=False)
    valid = np.ones(len(index.ids), bool)
    rows = np.arange(10)
    qv = StubEmbedder(index).embed_queries(StubWriter().write([index.texts[r] for r in rows]))
    qv[3] = np.nan
    res = check_reachability(index.ids, index.vectors, valid, "cosine", index.texts, rows, qv)
    assert res.summary["sampled"] == 9


def test_language_mismatch_helper():
    assert non_latin_share("Привет мир") > 0.9 and non_latin_share("hello") == 0.0


def test_geometry_estimate_and_not_measurable():
    index = make_index()
    valid = np.isfinite(index.vectors).all(axis=1) & (np.linalg.norm(index.vectors, axis=1) > 0)
    rows = np.flatnonzero(valid)
    q = rows[pick_queries([index.ids[r] for r in rows], 2000)]
    ns = exact_search(index.vectors, index.vectors[q], 10, index.metric, query_rows=q, valid=valid)
    res = reachability_estimate(index.ids, ns, valid)
    assert res.summary["status"] == "estimate" and "estimate" in res.notes[0]
    small = rows[pick_queries([index.ids[r] for r in rows], 50)]
    ns = exact_search(
        index.vectors, index.vectors[small], 10, index.metric, query_rows=small, valid=valid
    )
    res = reachability_estimate(index.ids, ns, valid)
    assert res.summary["status"] == "not measurable at this sample size" and not res.findings
