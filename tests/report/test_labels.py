"""Each label from SPEC §5.5 appears when its condition is planted, and only then."""

from __future__ import annotations

from smolvec.embedders.verify import FAILED, UNVERIFIED
from smolvec.questions.base import OPTIMISTIC
from smolvec.report.labels import NOT_MEASURABLE, PSEUDO, labels_for


def _ctx(**kw):
    return {"mode": "full", "sample_p": 1.0, "query_source": "pseudo", **kw}


def _res(check, **summary):
    return {"check": check, "summary": summary, "findings": [], "notes": []}


def test_within_label_on_every_check():
    ctx = _ctx(mode="within", sample_p=0.05)
    for check in ("broken", "duplicates", "staleness", "shrink"):
        assert "within-sample estimate (p = 5.0%)" in labels_for(_res(check), ctx)
    assert not any("within" in x for x in labels_for(_res("broken"), _ctx()))


def test_query_source_labels():
    assert labels_for(_res("hubs"), _ctx()) == ["query source: pseudo", PSEUDO]
    assert labels_for(_res("hubs"), _ctx(query_source="log")) == ["query source: log"]
    assert labels_for(_res("shrink", query_source="generated"), _ctx()) == [
        "query source: generated"
    ]
    assert PSEUDO in labels_for(_res("shrink", query_source="pseudo"), _ctx(query_source="log"))
    assert labels_for(_res("broken"), _ctx()) == []  # no queries involved


def test_reachability_labels():
    r = _res("reachability", query_source="sentence", labels=[UNVERIFIED, OPTIMISTIC])
    got = labels_for(r, _ctx())
    assert got == ["query source: sentence", UNVERIFIED, OPTIMISTIC]
    assert labels_for(_res("reachability", status=FAILED), _ctx()) == [FAILED]
    assert labels_for(_res("reachability", status=NOT_MEASURABLE), _ctx()) == [NOT_MEASURABLE]
    assert labels_for(_res("reachability", query_source="generated"), _ctx()) == [
        "query source: generated"
    ]
