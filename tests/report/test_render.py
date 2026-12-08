from __future__ import annotations

import copy
import re
from html.parser import HTMLParser

from smolvec.report.build import build_report
from smolvec.report.chart import shrink_chart
from smolvec.report.render import MAX_FINDINGS_SHOWN, render_html


class _Collect(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags: list[tuple[str, dict]] = []
        self.text: list[str] = []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def handle_data(self, data):
        self.text.append(data)


def _parse(html: str) -> _Collect:
    p = _Collect()
    p.feed(html)
    p.close()
    return p


def _report(planted, texts=True):
    _, snap, checkup, _ = planted
    t = dict(zip(snap.ids, snap.texts(), strict=True)) if texts else None
    return build_report(checkup, snap.meta, texts=t)


def test_offline_and_self_contained(planted):
    html = render_html(_report(planted))
    p = _parse(html)
    for tag, attrs in p.tags:
        for key in ("src", "href"):
            value = attrs.get(key)
            if value is not None:
                assert value.startswith("#"), f"<{tag} {key}={value!r}> is not inline"
        assert tag not in ("link", "img", "iframe", "object", "embed")
    assert "@import" not in html and "url(" not in html


def test_one_tab_and_one_card_per_check(planted):
    report = _report(planted)
    html = render_html(report)
    p = _parse(html)
    tabs = [a for t, a in p.tags if t == "input" and a.get("name") == "tab"]
    assert len(tabs) == len(report["checks"])
    cards = [a for t, a in p.tags if "card" in (a.get("class") or "").split()]
    assert len(cards) == len(report["checks"])
    text = " ".join(p.text)
    for c in report["checks"]:
        assert c["headline"] in text
    assert "Needs attention" in text and "OK" in text


def test_untrusted_text_is_escaped(planted):
    report = _report(planted)
    finding = report["checks"][1]["findings"][0]
    cid = finding["chunk_ids"][0]
    finding["previews"][cid] = '<script>alert("x")</script><img src=x onerror=alert(1)>'
    finding["chunk_ids"][0] = '"><script>bad()</script>'
    report["snapshot"]["name"] = "<b>name</b>"
    html = render_html(report)
    assert "<script>alert" not in html and "<script>bad" not in html
    assert "<img src=x" not in html and "<b>name</b>" not in html
    assert "&lt;script&gt;alert" in html


def test_text_banner_only_with_text(planted):
    assert "contains text from your chunks" in render_html(_report(planted))
    bare = render_html(_report(planted, texts=False))
    assert "contains text from your chunks" not in bare


def test_long_finding_lists_are_cut(planted):
    report = copy.deepcopy(_report(planted))
    hubs = next(c for c in report["checks"] if c["check"] == "hubs")
    template = hubs["findings"][0]
    hubs["findings"] = [{**template, "chunk_ids": [f"c{i}"]} for i in range(MAX_FINDINGS_SHOWN + 7)]
    html = render_html(report)
    assert "7 more findings in report.json" in html
    assert html.count(">c0<") == 1 and f">c{MAX_FINDINGS_SHOWN}<" not in html


def test_shrink_chart_marks_settings(planted):
    report = _report(planted)
    summary = next(c for c in report["checks"] if c["check"] == "shrink")["summary"]
    svg = shrink_chart(summary)
    assert svg.startswith("<svg") and svg.rstrip().endswith("</svg>")
    points = re.findall(r'class="pt[^"]*"', svg)
    assert len(points) == len(summary["grid"])
    assert svg.count('class="pt rec"') == 1
    assert "target" in svg
    html = render_html(report)
    assert "<svg" in html and "Every setting measured" in html


def test_shrink_chart_without_grid():
    assert shrink_chart({}) == ""
