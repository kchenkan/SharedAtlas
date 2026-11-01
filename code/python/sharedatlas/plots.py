"""Dependency-free SVG plots for M5 benchmark outputs."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any


COLORS = (
    "#2563eb",
    "#dc2626",
    "#059669",
    "#7c3aed",
    "#d97706",
    "#0891b2",
    "#4b5563",
    "#db2777",
    "#65a30d",
)


def _svg_scatter(
    rows: list[dict[str, Any]],
    x_field: str,
    y_field: str,
    x_label: str,
    y_label: str,
    title: str,
) -> str:
    valid = [
        row
        for row in rows
        if row.get("status") == "ok" and row.get("valid")
    ]
    width, height = 900, 560
    left, right, top, bottom = 90, 240, 55, 75
    plot_width = width - left - right
    plot_height = height - top - bottom
    x_values = [float(row[x_field]) for row in valid] or [0.0, 1.0]
    y_values = [float(row[y_field]) for row in valid] or [0.0, 1.0]
    x_min, x_max = min(x_values), max(x_values)
    y_min, y_max = min(y_values), max(y_values)
    if x_max <= x_min:
        x_max = x_min + 1.0
    if y_max <= y_min:
        y_max = y_min + 1.0
    x_pad = 0.05 * (x_max - x_min)
    y_pad = 0.05 * (y_max - y_min)
    x_min, x_max = x_min - x_pad, x_max + x_pad
    y_min, y_max = y_min - y_pad, y_max + y_pad

    methods = sorted({row["method_id"] for row in valid})
    color = {method: COLORS[index % len(COLORS)] for index, method in enumerate(methods)}

    def x_position(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * plot_width

    def y_position(value: float) -> float:
        return top + (y_max - value) / (y_max - y_min) * plot_height

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="28" text-anchor="middle" font-family="sans-serif" font-size="19" font-weight="600">{html.escape(title)}</text>',
        f'<line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" y2="{top + plot_height}" stroke="#111827"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" stroke="#111827"/>',
    ]
    for tick in range(6):
        fraction = tick / 5
        x_value = x_min + fraction * (x_max - x_min)
        y_value = y_min + fraction * (y_max - y_min)
        x = left + fraction * plot_width
        y = top + (1.0 - fraction) * plot_height
        elements.extend(
            [
                f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + plot_height}" stroke="#e5e7eb"/>',
                f'<text x="{x:.2f}" y="{top + plot_height + 22}" text-anchor="middle" font-family="sans-serif" font-size="11">{x_value:.3g}</text>',
                f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" y2="{y:.2f}" stroke="#e5e7eb"/>',
                f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end" font-family="sans-serif" font-size="11">{y_value:.3g}</text>',
            ]
        )
    for row in valid:
        x = x_position(float(row[x_field]))
        y = y_position(float(row[y_field]))
        tooltip = html.escape(
            f"{row['asset_id']} | {row['method_id']} | "
            f"{x_field}={row[x_field]} | {y_field}={row[y_field]}"
        )
        elements.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="{color[row["method_id"]]}" fill-opacity="0.78"><title>{tooltip}</title></circle>'
        )
    elements.extend(
        [
            f'<text x="{left + plot_width / 2}" y="{height - 18}" text-anchor="middle" font-family="sans-serif" font-size="14">{html.escape(x_label)}</text>',
            f'<text x="22" y="{top + plot_height / 2}" text-anchor="middle" transform="rotate(-90 22 {top + plot_height / 2})" font-family="sans-serif" font-size="14">{html.escape(y_label)}</text>',
        ]
    )
    legend_x = left + plot_width + 25
    for index, method in enumerate(methods):
        y = top + 20 + index * 24
        elements.append(
            f'<circle cx="{legend_x}" cy="{y}" r="5" fill="{color[method]}"/>'
        )
        elements.append(
            f'<text x="{legend_x + 12}" y="{y + 4}" font-family="sans-serif" font-size="11">{html.escape(method)}</text>'
        )
    elements.append("</svg>")
    return "\n".join(elements) + "\n"


def write_benchmark_plots(rows: list[dict[str, Any]], output_directory: Path) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / "scale_vs_seam.svg").write_text(
        _svg_scatter(
            rows,
            "seam_length_normalized",
            "max_common_texel_scale",
            "Normalized physical seam length",
            "Maximum common texel scale",
            "Common texel scale versus physical seams",
        ),
        encoding="utf-8",
    )
    (output_directory / "scale_vs_conformal.svg").write_text(
        _svg_scatter(
            rows,
            "conformal_p95",
            "max_common_texel_scale",
            "Conformal stretch p95",
            "Maximum common texel scale",
            "Common texel scale versus conformal distortion",
        ),
        encoding="utf-8",
    )
