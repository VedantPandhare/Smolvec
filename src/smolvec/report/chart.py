"""The Shrink chart: memory against overlap@10 for every measured setting, as inline SVG.

Built in Python so the report needs no JavaScript or chart library. Colours are CSS roles
(--series-1 for the Pareto set, --muted for the rest), so light and dark themes come from the
page's stylesheet. Each point has a native <title> tooltip; the table under the chart lists
every value too.
"""

from __future__ import annotations

import math
from html import escape
from typing import Any

W, H = 640, 340
PAD_L, PAD_R, PAD_T, PAD_B = 56, 24, 52, 48


def _label(row: dict[str, Any]) -> str:
    return f"{row['dims']}d {row['precision']} x{row['oversample']}"


def _fmt_size(rel: float) -> str:
    if rel >= 1:
        return "1×"
    return f"1/{round(1 / rel)}"


def shrink_chart(summary: dict[str, Any]) -> str:
    grid = summary.get("grid") or []
    if not grid:
        return ""
    pareto = set(summary.get("pareto") or [])
    rec = summary.get("recommended") or {}
    rec_label = _label(rec) if rec.get("met_target") and "dims" in rec else None
    target = summary.get("target_overlap")

    sizes = [max(float(r["relative_size"]), 1e-6) for r in grid]
    x_lo = math.floor(math.log2(min(sizes)))
    x_hi = max(0, math.ceil(math.log2(max(sizes))))
    if x_hi == x_lo:
        x_lo -= 1
    overlaps = [float(r["overlap_at_10"]) for r in grid]
    y_lo = min([*overlaps, float(target or 1)])
    y_lo = max(0.0, math.floor(y_lo * 10 - 0.5) / 10)
    y_hi = 1.0

    def sx(rel: float) -> float:
        t = (math.log2(max(rel, 1e-6)) - x_lo) / (x_hi - x_lo)
        return PAD_L + t * (W - PAD_L - PAD_R)

    def sy(v: float) -> float:
        t = (v - y_lo) / (y_hi - y_lo) if y_hi > y_lo else 1.0
        return H - PAD_B - t * (H - PAD_T - PAD_B)

    parts = [
        f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" '
        'aria-labelledby="chart-title" xmlns="http://www.w3.org/2000/svg">',
        '<title id="chart-title">Shrink: memory against overlap@10 for each setting</title>',
    ]
    # gridlines and y ticks
    steps = round((y_hi - y_lo) * 10)
    for i in range(steps + 1):
        v = y_lo + i * (y_hi - y_lo) / max(steps, 1)
        y = sy(v)
        parts.append(
            f'<line class="grid" x1="{PAD_L}" x2="{W - PAD_R}" y1="{y:.1f}" y2="{y:.1f}"/>'
        )
        parts.append(
            f'<text class="tick" x="{PAD_L - 8}" y="{y + 4:.1f}" text-anchor="end">{v:.0%}</text>'
        )
    # x ticks: powers of two of the original size
    for e in range(x_lo, x_hi + 1):
        x = sx(2.0**e)
        parts.append(
            f'<text class="tick" x="{x:.1f}" y="{H - PAD_B + 18}" text-anchor="middle">'
            f"{_fmt_size(2.0**e)}</text>"
        )
    parts.append(
        f'<line class="axis" x1="{PAD_L}" x2="{W - PAD_R}" y1="{H - PAD_B}" y2="{H - PAD_B}"/>'
    )
    parts.append(
        f'<text class="axis-title" x="{(PAD_L + W - PAD_R) / 2:.0f}" y="{H - 8}" '
        'text-anchor="middle">Memory, relative to the current vectors (log scale)</text>'
    )
    parts.append(
        f'<text class="axis-title" x="14" y="{(PAD_T + H - PAD_B) / 2:.0f}" '
        f'text-anchor="middle" transform="rotate(-90 14 {(PAD_T + H - PAD_B) / 2:.0f})">'
        "Overlap@10</text>"
    )
    if target:
        y = sy(float(target))
        parts.append(
            f'<line class="target" x1="{PAD_L}" x2="{W - PAD_R}" y1="{y:.1f}" y2="{y:.1f}"/>'
        )
        parts.append(
            f'<text class="tick" x="{PAD_L + 6}" y="{y + 14:.1f}" text-anchor="start">'
            f"target {float(target):.0%}</text>"
        )

    # points: others first, then the Pareto set, then the recommended one on top
    def order(row: dict[str, Any]) -> int:
        lab = _label(row)
        return 2 if lab == rec_label else 1 if lab in pareto else 0

    for row in sorted(grid, key=order):
        lab = _label(row)
        cls = "pt rec" if lab == rec_label else "pt pareto" if lab in pareto else "pt"
        x, y = sx(float(row["relative_size"])), sy(float(row["overlap_at_10"]))
        tip = escape(
            f"{lab}: overlap@10 {float(row['overlap_at_10']):.1%}, "
            f"memory {_fmt_size(float(row['relative_size']))} "
            f"({float(row['relative_size']):.1%} of now)"
            + (" — recommended" if lab == rec_label else "")
        )
        r = 6 if lab == rec_label else 4
        parts.append(
            f'<g class="{cls}"><title>{tip}</title>'
            f'<circle class="hit" cx="{x:.1f}" cy="{y:.1f}" r="12"/>'
            f'<circle class="dot" cx="{x:.1f}" cy="{y:.1f}" r="{r}"/></g>'
        )
        if lab == rec_label:
            anchor = "end" if x > W / 2 else "start"
            dx = -12 if anchor == "end" else 12
            parts.append(
                f'<text class="label" x="{x + dx:.1f}" y="{y - 10:.1f}" '
                f'text-anchor="{anchor}">Recommended: {escape(lab)}</text>'
            )
    # legend (two series)
    lx, ly = PAD_L, 16
    parts.append(
        f'<circle class="key pareto" cx="{lx + 4}" cy="{ly - 4}" r="4"/>'
        f'<text class="legend" x="{lx + 14}" y="{ly}">Pareto set (nothing smaller is better)'
        "</text>"
        f'<circle class="key" cx="{lx + 284}" cy="{ly - 4}" r="4"/>'
        f'<text class="legend" x="{lx + 294}" y="{ly}">Other settings</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)
