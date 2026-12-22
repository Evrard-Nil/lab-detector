"""Render an embeddable GitHub-Languages-style SVG authorship bar card."""

from __future__ import annotations

from html import escape
from typing import Any


def render_svg_card(
    summary: dict[str, Any],
    *,
    title: str = "AI Labs",
    subtitle: str = "",
    theme: str = "dark",
    width: int = 380,
) -> str:
    """Generate a crisp GitHub-style stacked-bar SVG widget."""
    dark = theme != "light"
    bg = "#0d1117" if dark else "#ffffff"
    border = "#30363d" if dark else "#d0d7de"
    fg = "#f0f6fc" if dark else "#1f2328"
    muted = "#8b949e" if dark else "#656d76"
    track_bg = "#21262d" if dark else "#eaeef2"

    labs = [e for e in summary["labs"] if e["percent"] > 0.0]
    if not labs:
        labs = [{"lab": "other", "label": "Other", "color": "#8B949E", "percent": 100.0}]

    pad_x = 20
    bar_w = width - 2 * pad_x
    bar_y = 54 if not subtitle else 66
    bar_h = 10

    # Compute legend rows (2 columns)
    n_rows = (len(labs) + 1) // 2
    legend_y0 = bar_y + 28
    row_h = 24
    height = legend_y0 + n_rows * row_h + 14

    # Build bar segments with subtle 1.5px gaps
    gap = 1.5
    n_seg = len(labs)
    usable_w = max(10.0, bar_w - gap * max(0, n_seg - 1))
    seg_rects = []
    cur_x = float(pad_x)
    for i, e in enumerate(labs):
        w = max(2.0, usable_w * (e["percent"] / 100.0))
        if i == n_seg - 1:
            w = max(2.0, pad_x + bar_w - cur_x)
        seg_rects.append(
            f'<rect x="{cur_x:.2f}" y="{bar_y}" width="{w:.2f}" height="{bar_h}" fill="{e["color"]}" />'
        )
        cur_x += w + gap

    # Build 2-column legend
    col_w = bar_w / 2.0
    legend_items = []
    for idx, e in enumerate(labs):
        col = idx % 2
        row = idx // 2
        x = pad_x + col * col_w
        y = legend_y0 + row * row_h
        label = escape(e["label"])
        pct = f"{e['percent']:.1f}%"
        legend_items.append(
            f'<circle cx="{x + 5:.1f}" cy="{y - 4:.1f}" r="4.5" fill="{e["color"]}" />'
            f'<text x="{x + 16:.1f}" y="{y:.1f}" font-size="13" font-weight="600" fill="{fg}">{label}'
            f'<tspan dx="6" font-weight="400" fill="{muted}">{pct}</tspan></text>'
        )

    sub_svg = (
        f'<text x="{pad_x}" y="48" font-size="11.5" fill="{muted}">{escape(subtitle)}</text>'
        if subtitle
        else ""
    )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">
  <defs>
    <clipPath id="bar-clip">
      <rect x="{pad_x}" y="{bar_y}" width="{bar_w}" height="{bar_h}" rx="5" ry="5" />
    </clipPath>
  </defs>
  <style>
    text {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }}
  </style>
  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="10" ry="10" fill="{bg}" stroke="{border}" />
  <text x="{pad_x}" y="34" font-size="16" font-weight="600" fill="{fg}">{escape(title)}</text>
  {sub_svg}
  <rect x="{pad_x}" y="{bar_y}" width="{bar_w}" height="{bar_h}" rx="5" ry="5" fill="{track_bg}" />
  <g clip-path="url(#bar-clip)">
    {"".join(seg_rects)}
  </g>
  {"".join(legend_items)}
</svg>
"""
