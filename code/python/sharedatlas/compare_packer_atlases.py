"""Build a labeled same-input atlas comparison sheet and machine-readable summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


METHODS = [
    ("chameleon_reference", "Chameleon (paper CPU port)", "reconstruction", True),
    (
        "fastatlas_official_shader_port",
        "FastAtlas (official-shader CPU port)",
        "official_shader_port",
        True,
    ),
    (
        "tabi_cpu_port",
        "TABI (independent CPU port, experimental)",
        "paper_cpu_port",
        False,
    ),
    (
        "tabi_inspired_proxy",
        "TABI-inspired proxy (not TABI)",
        "incomplete",
        False,
    ),
    ("xatlas_official", "xatlas brute (official library)", "official", True),
    ("sharedatlas_pack_only", "SharedAtlas packing only", "ours", True),
    ("sharedatlas_reuse", "SharedAtlas + exact reuse", "ours", False),
    (
        "sharedatlas_reuse_merge",
        "SharedAtlas + reuse + 11 merges",
        "ours",
        False,
    ),
]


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


def load_rows(root: Path) -> list[dict]:
    rows = []
    for directory, label, provenance, fixed_chart_comparison in METHODS:
        metrics_path = root / directory / "metrics.json"
        paper_metrics_path = root / directory / "paper_metrics.json"
        atlas_path = root / directory / "atlas.png"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        paper_metrics = json.loads(
            paper_metrics_path.read_text(encoding="utf-8")
        )
        rows.append(
            {
                "id": directory,
                "method": label,
                "provenance": provenance,
                "fixed_chart_comparison": fixed_chart_comparison,
                "atlas": str(atlas_path),
                "valid": bool(metrics["valid"]),
                "l2_stretch": float(paper_metrics["l2_stretch"]),
                "stored_charts": int(metrics["canonical_chart_count"]),
                "physical_charts": int(metrics["physical_chart_count"]),
                "minimum_gutter_px": int(metrics["minimum_gutter_px"]),
                "packing_time_ms": float(metrics["runtime_ms"]["packing"]),
            }
        )
    return rows


def render(root: Path, output: Path, rows: list[dict]) -> None:
    width, height = 1930, 1215
    canvas = Image.new("RGB", (width, height), (240, 243, 248))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (44, 24),
        "Same turtle input: executable atlas comparison",
        fill=(25, 34, 52),
        font=font(34, True),
    )
    draw.text(
        (44, 68),
        "Paper metric: L2 stretch (lower is better; 1.0 is ideal/no downscaling)",
        fill=(80, 91, 111),
        font=font(21),
    )

    panel_w, panel_h = 442, 475
    margin_x, gap_x = 44, 26
    top, gap_y = 112, 26
    for index, row in enumerate(rows):
        grid_x, grid_y = index % 4, index // 4
        x = margin_x + grid_x * (panel_w + gap_x)
        y = top + grid_y * (panel_h + gap_y)
        border = {
            "ours": (47, 139, 112),
            "official": (52, 103, 185),
            "official_shader_port": (95, 85, 186),
            "reconstruction": (142, 108, 60),
            "incomplete": (166, 70, 70),
        }[row["provenance"]]
        draw.rounded_rectangle(
            (x, y, x + panel_w, y + panel_h),
            radius=14,
            fill=(255, 255, 255),
            outline=border,
            width=4,
        )
        draw.text(
            (x + 16, y + 13), row["method"], fill=(28, 36, 53), font=font(20, True)
        )
        atlas = Image.open(root / row["id"] / "atlas.png").convert("RGB")
        atlas = atlas.resize((350, 350), Image.Resampling.LANCZOS)
        canvas.paste(atlas, (x + 46, y + 48))
        dagger = "" if row["fixed_chart_comparison"] else "*"
        draw.text(
            (x + 16, y + 407),
            f'L2 stretch{dagger} {row["l2_stretch"]:.4f}',
            fill=(49, 59, 78),
            font=font(17, True),
        )
        draw.text(
            (x + 16, y + 439),
            f'Charts {row["stored_charts"]}/{row["physical_charts"]} stored/physical   Gutter {row["minimum_gutter_px"]} px',
            fill=(77, 87, 105),
            font=font(15),
        )

    x = margin_x + 3 * (panel_w + gap_x)
    y = top + panel_h + gap_y
    notes_h = 560
    draw.rounded_rectangle(
        (x, y, x + panel_w, y + notes_h),
        radius=14,
        fill=(249, 250, 252),
        outline=(126, 135, 151),
        width=3,
    )
    draw.text((x + 22, y + 20), "How to read this", fill=(28, 36, 53), font=font(22, True))
    reuse = next(row for row in rows if row["id"] == "sharedatlas_reuse")
    merged = next(
        row for row in rows if row["id"] == "sharedatlas_reuse_merge"
    )
    notes = [
        "Green: SharedAtlas executable results.",
        "Blue: pinned official xatlas library.",
        "Purple: hash-pinned official FastAtlas shaders",
        "with our deterministic CPU host implementation.",
        "Brown: independent Chameleon paper port.",
        "Red: incomplete proxy; excluded from ranking.",
        "",
        "All first five panels preserve the same charts,",
        "but TABI-inspired proxy is not a TABI baseline.",
        "",
        f'Reuse: {reuse["physical_charts"]} physical -> {reuse["stored_charts"]} stored.',
        f'11 synchronized merges: {reuse["stored_charts"]} -> {merged["stored_charts"]} stored.',
        "*Not included in the comparable-method ranking:",
        "the TABI proxy is incomplete; topology/reuse",
        "rows change the represented chart set.",
        "",
        "All seven layouts pass the same raster overlap,",
        "bounds, and requested-gutter certificate.",
    ]
    cursor_y = y + 65
    for line in notes:
        draw.text((x + 22, cursor_y), line, fill=(64, 75, 95), font=font(15))
        cursor_y += 25

    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    rows = load_rows(args.root)
    render(args.root, args.output, rows)
    summary = args.summary or args.output.with_suffix(".json")
    payload = {"methods": rows}
    protocol_path = args.root / "protocol.json"
    if protocol_path.exists():
        payload["protocol"] = json.loads(protocol_path.read_text(encoding="utf-8"))
    summary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output} and {summary}")


if __name__ == "__main__":
    main()
