"""Render the matched fixed-quality repeat15 comparison sheet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    names = ["arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else [
        "arial.ttf",
        "DejaVuSans.ttf",
    ]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    methods = [
        (
            "baselines/chameleon_reference",
            "Chameleon paper CPU port",
            (142, 108, 60),
        ),
        (
            "baselines/fastatlas_official_shader_port",
            "FastAtlas official-shader CPU port",
            (95, 85, 186),
        ),
        (
            "baselines/sharedatlas_uniform",
            "SharedAtlas uniform density",
            (47, 139, 112),
        ),
        (".", "SharedAtlas adaptive reuse", (20, 116, 92)),
    ]
    rows: list[dict[str, Any]] = []
    for relative, label, color in methods:
        directory = (root / relative).resolve()
        metrics = load_json(directory / "metrics.json")
        rows.append(
            {
                "label": label,
                "color": color,
                "metrics": metrics,
                "atlas": directory / "atlas.png",
            }
        )

    panel_width, panel_height = 410, 510
    margin, gap, top = 34, 22, 112
    width = 2 * margin + 4 * panel_width + 3 * gap
    height = top + panel_height + 48
    canvas = Image.new("RGB", (width, height), (242, 245, 249))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin, 22),
        "repeat15 - fixed quality, minimum texture",
        fill=(25, 34, 52),
        font=font(31, True),
    )
    draw.text(
        (margin, 67),
        "Input 1024^2, gutter 4 px, L2 <= 1.55, Linf <= 3.0; lower texel ratio is better",
        fill=(73, 84, 104),
        font=font(18),
    )
    for index, row in enumerate(rows):
        x = margin + index * (panel_width + gap)
        y = top
        draw.rounded_rectangle(
            (x, y, x + panel_width, y + panel_height),
            radius=12,
            fill=(255, 255, 255),
            outline=row["color"],
            width=4,
        )
        draw.text(
            (x + 14, y + 14),
            row["label"],
            fill=(28, 36, 53),
            font=font(17, True),
        )
        atlas = Image.open(row["atlas"]).convert("RGB")
        atlas.thumbnail((360, 340), Image.Resampling.LANCZOS)
        canvas.paste(
            atlas,
            (x + (panel_width - atlas.width) // 2, y + 58),
        )
        metrics = row["metrics"]
        ratio = 100.0 * float(metrics["output_to_input_texel_ratio"])
        draw.text(
            (x + 14, y + 410),
            f"{metrics['atlas_width']} x {metrics['atlas_height']} = {metrics['allocated_atlas_pixels']:,} texels",
            fill=(43, 54, 73),
            font=font(15, True),
        )
        draw.text(
            (x + 14, y + 440),
            f"Ratio {ratio:.2f}%   L2 {metrics['paper_l2_stretch']:.4f}   Linf {metrics['paper_linf_stretch']:.4f}",
            fill=(43, 54, 73),
            font=font(15),
        )
        draw.text(
            (x + 14, y + 470),
            f"Occupancy {100.0 * metrics['gutter_aware_occupancy']:.2f}%   Charts {metrics['canonical_chart_count']}/{metrics['physical_chart_count']}",
            fill=(76, 87, 105),
            font=font(14),
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
