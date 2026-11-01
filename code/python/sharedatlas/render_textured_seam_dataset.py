"""Summarize the complex-dataset textured seam audit as JSON and one image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


METHOD_PRIORITY = (
    "sharedatlas_joint_beam",
    "sharedatlas_selective_reuse",
    "sharedatlas_8start",
)


def font(size: int, bold: bool = False):
    names = (
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    )
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def selected_method(asset_root: Path) -> tuple[str, Path] | None:
    for method in METHOD_PRIORITY:
        path = asset_root / method / "seam_sampling_metrics_complex.json"
        if path.exists():
            return method, path
    return None


def rating(p95: float) -> tuple[str, tuple[int, int, int]]:
    if p95 <= 0.05:
        return "clean", (39, 157, 105)
    if p95 <= 0.10:
        return "watch", (220, 145, 20)
    return "fail", (210, 55, 70)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_json", type=Path)
    parser.add_argument("output_image", type=Path)
    parser.add_argument("output_json", type=Path)
    args = parser.parse_args()

    dataset = json.loads(args.dataset_json.read_text(encoding="utf-8"))
    assets_root = args.dataset_json.parent / "assets"
    rows = []
    for asset in dataset["assets"]:
        selection = selected_method(assets_root / asset["id"])
        if selection is None:
            continue
        method, metrics_path = selection
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        levels = metrics["mip_levels"]
        base = levels[0]
        mip2 = next((level for level in levels if level["level"] == 2), levels[-1])
        status, color = rating(float(base["p95_seam_rgb_rmse"]))
        rows.append(
            {
                "id": asset["id"],
                "label": asset["label"],
                "faces": int(asset["faces"]),
                "components": int(asset["components"]),
                "repeat_groups": int(asset["repeat_groups"]),
                "method": method,
                "review_image": str(
                    assets_root
                    / asset["id"]
                    / method
                    / "textured_model_seam_review_complex.png"
                ),
                "reuse_mapped_member_components": int(
                    metrics.get("reuse_mapped_member_components", 0)
                ),
                "seam_edge_count": int(base["seam_edge_count"]),
                "base_mean_rmse": float(base["mean_seam_rgb_rmse"]),
                "base_p95_rmse": float(base["p95_seam_rgb_rmse"]),
                "base_edges_over_0_05": int(base["edges_over_0_05"]),
                "mip2_mean_rmse": float(mip2["mean_seam_rgb_rmse"]),
                "mip2_p95_rmse": float(mip2["p95_seam_rgb_rmse"]),
                "mip2_edges_over_0_05": int(mip2["edges_over_0_05"]),
                "rating": status,
                "_color": color,
            }
        )

    serializable = [{key: value for key, value in row.items() if key != "_color"} for row in rows]
    aggregate = {
        "protocol": {
            "texture": "continuous correspondence-aware object-space diagnostic albedo",
            "sampling": "19 bilinear samples per internal UV seam side",
            "extrusion_pixels": 2,
            "mip_filter": "ordinary 2x box filter",
            "rating": "clean when mip-0 p95 RGB RMSE <= 0.05; watch <= 0.10",
        },
        "assets": serializable,
        "summary": {
            "asset_count": len(rows),
            "clean_count": sum(row["rating"] == "clean" for row in rows),
            "watch_count": sum(row["rating"] == "watch" for row in rows),
            "fail_count": sum(row["rating"] == "fail" for row in rows),
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")

    width, height = 1800, 1120
    canvas = Image.new("RGB", (width, height), (244, 246, 249))
    draw = ImageDraw.Draw(canvas)
    draw.text((34, 24), "SharedAtlas complex textured-seam audit", fill=(20, 30, 50), font=font(30, True))
    draw.text(
        (34, 66),
        "Clean render thumbnails; classification uses full seam sampling, not screenshot inspection",
        fill=(76, 88, 108),
        font=font(18),
    )

    thumb = 270
    gap = 18
    origin_y = 112
    for index, row in enumerate(rows):
        column = index % 3
        line = index // 3
        x = 34 + column * (thumb + gap)
        y = origin_y + line * (thumb + 72)
        review = Image.open(row["review_image"]).convert("RGB")
        panel_size = (review.width - 54) // 2
        panel = review.crop((18, 102, 18 + panel_size, 102 + panel_size))
        panel.thumbnail((thumb, thumb), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (thumb, thumb), (235, 238, 243))
        tile.paste(panel, ((thumb - panel.width) // 2, (thumb - panel.height) // 2))
        canvas.paste(tile, (x, y))
        draw.rectangle((x, y, x + thumb, y + thumb), outline=row["_color"], width=5)
        draw.text((x, y + thumb + 8), row["label"], fill=(25, 35, 55), font=font(18, True))
        draw.text(
            (x, y + thumb + 32),
            f"p95 {row['base_p95_rmse']:.3f} | mip2 {row['mip2_p95_rmse']:.3f} | {row['rating']}",
            fill=row["_color"],
            font=font(15),
        )

    table_x = 930
    draw.text((table_x, 120), "Measured continuity", fill=(20, 30, 50), font=font(24, True))
    headers = ("asset", "faces", "seams", "base mean", "base p95", "mip2 p95")
    columns = (table_x, table_x + 185, table_x + 280, table_x + 380, table_x + 500, table_x + 610)
    for x, header in zip(columns, headers):
        draw.text((x, 165), header, fill=(76, 88, 108), font=font(14, True))
    y = 202
    for row in rows:
        values = (
            row["label"],
            f"{row['faces']:,}",
            f"{row['seam_edge_count']:,}",
            f"{row['base_mean_rmse']:.3f}",
            f"{row['base_p95_rmse']:.3f}",
            f"{row['mip2_p95_rmse']:.3f}",
        )
        draw.rounded_rectangle(
            (table_x - 10, y - 8, width - 34, y + 31),
            radius=8,
            fill=(255, 255, 255),
        )
        for x, value in zip(columns, values):
            draw.text((x, y), value, fill=(25, 35, 55), font=font(15))
        draw.ellipse((width - 59, y + 3, width - 43, y + 19), fill=row["_color"])
        y += 48

    y += 26
    clean = aggregate["summary"]["clean_count"]
    draw.text((table_x, y), f"Mip 0: {clean}/{len(rows)} assets have p95 <= 0.05", fill=(20, 30, 50), font=font(21, True))
    draw.text((table_x, y + 42), "Main failure: subpixel or thin chart regions", fill=(210, 55, 70), font=font(18, True))
    draw.text((table_x, y + 73), "Worst case contains 6,712 gutter-dominated microcharts.", fill=(76, 88, 108), font=font(17))
    draw.text((table_x, y + 104), "Mip 2 needs mip-aware gutters and a chart texel floor.", fill=(76, 88, 108), font=font(17))

    args.output_image.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output_image)
    print(f"wrote {args.output_image} and {args.output_json} for {len(rows)} assets")


if __name__ == "__main__":
    main()
