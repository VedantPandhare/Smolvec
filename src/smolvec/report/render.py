"""report.html from the report.json dict. Self-contained: inline CSS, no scripts or fetches."""

from __future__ import annotations

from typing import Any

from jinja2 import Environment, PackageLoader, select_autoescape

from smolvec.report.chart import shrink_chart

MAX_FINDINGS_SHOWN = 200  # per check; report.json keeps them all
MAX_IDS_SHOWN = 10  # per finding
TITLES = {
    "broken": "Broken vectors",
    "duplicates": "Duplicates",
    "hubs": "Hubs",
    "mixed_model": "Mixed models",
    "reachability": "Reachability",
    "staleness": "Staleness",
    "shrink": "Shrink",
}
STATUS = {
    "ok": ("✓", "OK"),
    "attention": ("!", "Needs attention"),
    "not_measured": ("–", "Not measured"),
}


def _env() -> Environment:
    env = Environment(
        loader=PackageLoader("smolvec.report", "templates"),
        autoescape=select_autoescape(default=True, default_for_string=True),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["scalar"] = _scalar
    return env


def _scalar(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, int) and not isinstance(v, bool):
        return f"{v:,}"
    if isinstance(v, list):
        return ", ".join(_scalar(x) for x in v)
    return str(v)


def render_html(report: dict[str, Any]) -> str:
    checks = []
    for c in report["checks"]:
        scalars = {
            k: v
            for k, v in c["summary"].items()
            if not isinstance(v, dict)
            and k not in ("grid", "pareto", "labels")
            and not (isinstance(v, list) and v and isinstance(v[0], (dict, list)))
        }
        nested = {k: v for k, v in c["summary"].items() if isinstance(v, dict)}
        checks.append(
            {
                **c,
                "title": TITLES.get(c["check"], c["check"].replace("_", " ").capitalize()),
                "icon": STATUS[c["status"]][0],
                "status_text": STATUS[c["status"]][1],
                "scalars": scalars,
                "nested": nested,
                "shown": c["findings"][:MAX_FINDINGS_SHOWN],
                "more": max(0, len(c["findings"]) - MAX_FINDINGS_SHOWN),
                "chart": shrink_chart(c["summary"]) if c["check"] == "shrink" else "",
            }
        )
    template = _env().get_template("report.html.j2")
    return template.render(
        report=report,
        checks=checks,
        max_ids=MAX_IDS_SHOWN,
    )
