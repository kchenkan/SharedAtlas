"""Render per-asset atlas sheets and an aggregate L2/occupancy matrix."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from sharedatlas.run_sota_dataset import (
    FLIP_EQUIVALENCE_TOLERANCE,
    SANDER_REPORTING_EQUALITY_TOLERANCE,
    fixed_budget_quality_selection,
    quality_guarded_selection,
    reported_storage_metrics,
)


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


def classification_color(classification: str) -> tuple[int, int, int]:
    return {
        "paper_cpu_port": (142, 108, 60),
        "official_shader_cpu_port": (95, 85, 186),
        "incomplete_proxy": (166, 70, 70),
        "official_library": (52, 103, 185),
        "ours_baseline": (47, 139, 112),
        "ours_improved": (20, 116, 92),
        "ours_topology": (35, 145, 116),
    }.get(classification, (120, 128, 143))


def refresh_generated_artifacts(document: dict[str, Any], output: Path) -> None:
    """Refresh method rows after a targeted benchmark rerun.

    The full dataset runner deliberately preserves failures and timeouts. This
    helper lets a corrected method be rerun in isolation and then folds its
    audited metric, paper-L2, and atlas artifacts back into both result files.
    """
    for asset in document["assets"]:
        protocol = str(
            asset.get(
                "protocol",
                document.get("experiment", {}).get(
                    "protocol", "paper-max-quality"
                ),
            )
        )
        asset["methods"] = [
            method
            for method in asset["methods"]
            if not (
                protocol == "texture-size"
                and not method.get("id")
                and method.get("quality_guard") is not None
            )
        ]
        input_resolution = int(
            asset.get(
                "input_resolution",
                document.get("experiment", {}).get("input_resolution", 0),
            )
        )
        input_texture_texels = int(
            asset.get(
                "input_texture_texels",
                input_resolution * input_resolution,
            )
        )
        for method in asset["methods"]:
            directory = output / "assets" / asset["id"] / method["id"]
            metrics_path = directory / "metrics.json"
            paper_path = directory / "paper_metrics.json"
            atlas_path = directory / "atlas.png"
            quality_path = directory / "quality_metrics.json"
            validity_path = directory / "validity.json"
            if not (metrics_path.is_file() and paper_path.is_file() and atlas_path.is_file()):
                continue
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            paper = json.loads(paper_path.read_text(encoding="utf-8"))
            method.update(
                {
                    "status": "ok" if metrics.get("valid") else "invalid",
                    "l2_stretch": float(paper["l2_stretch"]),
                    "linf_stretch": float(paper.get("linf_stretch", float("nan"))),
                    "occupancy": float(metrics["gutter_aware_occupancy"]),
                    "atlas_width": int(metrics["atlas_width"]),
                    "atlas_height": int(metrics["atlas_height"]),
                    "stored_charts": int(metrics["canonical_chart_count"]),
                    "physical_charts": int(metrics["physical_chart_count"]),
                    "minimum_gutter_px": int(metrics["minimum_gutter_px"]),
                    "packing_time_ms": float(metrics["runtime_ms"]["packing"]),
                    "total_time_ms": float(metrics["runtime_ms"]["total"]),
                    "runtime_seconds": float(metrics["runtime_ms"]["total"])
                    / 1000.0,
                    "peak_memory_mb": float(metrics["peak_memory_mb"]),
                    "atlas": str(atlas_path.resolve()),
                }
            )
            if quality_path.is_file():
                quality = json.loads(quality_path.read_text(encoding="utf-8"))
                storage = reported_storage_metrics(
                    protocol,
                    metrics,
                    quality,
                    input_resolution=input_resolution,
                    input_texture_texels=input_texture_texels,
                )
                method.update(
                    {
                        "texture_texels": storage["texture_texels"],
                        "texture_texel_ratio": storage[
                            "texture_texel_ratio"
                        ],
                        "compression_ratio": storage["compression_ratio"],
                        "occupancy": storage["occupancy"],
                        "atlas_width": storage["atlas_width"],
                        "atlas_height": storage["atlas_height"],
                        "cropped_texture_texels": storage[
                            "cropped_texture_texels"
                        ],
                        "cropped_texture_texel_ratio": storage[
                            "cropped_texture_texel_ratio"
                        ],
                        "cropped_occupancy": storage["cropped_occupancy"],
                        "cropped_atlas_width": storage[
                            "cropped_atlas_width"
                        ],
                        "cropped_atlas_height": storage[
                            "cropped_atlas_height"
                        ],
                        "texture_uncompressed_rgb8_bytes": int(
                            quality["storage"]["output_uncompressed_rgb8_bytes"]
                        ),
                        "texture_png_bytes": int(
                            quality["storage"]["encoded_png_bytes"]
                        ),
                        "sae_rgb255": float(quality["sae"]["sae_rgb255"]),
                        "flip_mean": float(quality["flip"]["mean"]),
                        "quality_metrics": str(quality_path.resolve()),
                    }
                )
            if validity_path.is_file():
                validity = json.loads(validity_path.read_text(encoding="utf-8"))
                method.update(
                    {
                        "flip_count": int(metrics["flip_count"]),
                        "degenerate_3d_count": int(
                            validity["degenerate_3d_count"]
                        ),
                        "degenerate_uv_count": int(
                            validity["degenerate_uv_count"]
                        ),
                        "geometric_self_overlap_pair_count": int(
                            validity["geometric_self_overlap_pair_count"]
                        ),
                        "inter_chart_overlap_pixels": int(
                            metrics["inter_chart_overlap_pixels"]
                        ),
                        "out_of_bounds_pixels": int(
                            metrics["out_of_bounds_pixels"]
                        ),
                    }
                )
            method.pop("error", None)
        if protocol == "texture-size":
            guarded = quality_guarded_selection(asset["methods"])
            if guarded is not None:
                by_id = {
                    method["id"]: index
                    for index, method in enumerate(asset["methods"])
                }
                index = by_id.get("sharedatlas_quality_guarded")
                if index is None:
                    asset["methods"].append(guarded)
                else:
                    asset["methods"][index] = guarded
                asset["primary_sharedatlas_method_id"] = (
                    "sharedatlas_quality_guarded"
                )
        else:
            guarded = fixed_budget_quality_selection(asset["methods"])
            if guarded is not None:
                by_id = {
                    method["id"]: index
                    for index, method in enumerate(asset["methods"])
                }
                index = by_id.get("sharedatlas_fixed_quality_guarded")
                if index is None:
                    asset["methods"].append(guarded)
                else:
                    asset["methods"][index] = guarded
                asset["primary_sharedatlas_method_id"] = (
                    "sharedatlas_fixed_quality_guarded"
                )
        comparison = output / "assets" / asset["id"] / "comparison.json"
        comparison.write_text(json.dumps(asset, indent=2), encoding="utf-8")


def render_asset(asset: dict[str, Any], output: Path) -> None:
    methods = asset["methods"]
    columns = 4
    panel_w, panel_h = 410, 425
    margin, gap, top = 34, 20, 92
    rows = (len(methods) + columns - 1) // columns
    width = 2 * margin + columns * panel_w + (columns - 1) * gap
    height = top + rows * panel_h + (rows - 1) * gap + 34
    canvas = Image.new("RGB", (width, height), (240, 243, 248))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin, 20),
        f"{asset['label']} — {asset['faces']:,} faces, {asset['components']} components",
        fill=(25, 34, 52),
        font=font(28, True),
    )
    draw.text(
        (margin, 58),
        "L2 lower is better; occupancy higher is better; * changes topology or is excluded from ranking",
        fill=(75, 87, 108),
        font=font(17),
    )
    for index, method in enumerate(methods):
        grid_x, grid_y = index % columns, index // columns
        x = margin + grid_x * (panel_w + gap)
        y = top + grid_y * (panel_h + gap)
        color = classification_color(method["classification"])
        draw.rounded_rectangle(
            (x, y, x + panel_w, y + panel_h),
            radius=12,
            fill=(255, 255, 255),
            outline=color,
            width=4,
        )
        draw.text((x + 14, y + 12), method["label"], fill=(28, 36, 53), font=font(17, True))
        if method["status"] == "ok" and Path(method["atlas"]).is_file():
            atlas = Image.open(method["atlas"]).convert("RGB").resize(
                (310, 310), Image.Resampling.LANCZOS
            )
            canvas.paste(atlas, (x + 50, y + 48))
            marker = "" if method["ranking_comparable"] else "*"
            draw.text(
                (x + 14, y + 367),
                f"L2{marker} {method['l2_stretch']:.4f}    Occupancy {100.0 * method['occupancy']:.2f}%",
                fill=(45, 56, 75),
                font=font(16, True),
            )
            draw.text(
                (x + 14, y + 396),
                f"Charts {method['stored_charts']}/{method['physical_charts']} stored/physical",
                fill=(76, 87, 105),
                font=font(14),
            )
        else:
            draw.text(
                (x + 20, y + 86),
                f"{method['status'].upper()}: {method.get('error', 'invalid metric')[:120]}",
                fill=(166, 70, 70),
                font=font(16, True),
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


SANDER_METRIC_KEYS = frozenset({"l2_stretch", "linf_stretch"})


def paper_metric_value(row: dict[str, Any], key: str) -> float:
    """Return the value used in paper tables and winner decisions."""
    value = float(row[key])
    return max(1.0, value) if key in SANDER_METRIC_KEYS else value


def paper_metric_tolerance(key: str) -> float:
    if key in SANDER_METRIC_KEYS:
        return SANDER_REPORTING_EQUALITY_TOLERANCE
    if key == "sae_rgb255":
        return 1e-6
    if key == "flip_mean":
        return FLIP_EQUIVALENCE_TOLERANCE
    return 1e-12


def source_valid_assets(document: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        asset
        for asset in document["assets"]
        if asset.get("input_validity", {}).get("status") != "invalid"
    ]


def render_aggregate(document: dict[str, Any], output: Path) -> None:
    assets = source_valid_assets(document)
    dataset_name = str(
        document.get("config", {}).get(
            "name",
            document.get("experiment", {}).get(
                "dataset_name", "Configured dataset"
            ),
        )
    )
    completeness = document.get("completeness", {})
    completed = int(completeness.get("completed_asset_count", len(assets)))
    configured = int(completeness.get("configured_asset_count", len(assets)))
    coverage = "complete" if completed == configured else f"PARTIAL {completed}/{configured}"
    if document.get("experiment", {}).get("mixed_implementation_results", False):
        coverage += ", mixed builds (development only)"
    texture_mode = any(
        asset.get("protocol") == "texture-size" for asset in assets
    )
    fixed_ids = [
        "chameleon_reference",
        "fastatlas_official_shader_port",
        "xatlas_official",
        "sharedatlas_selected",
    ]
    labels = {
        "chameleon_reference": "Chameleon",
        "fastatlas_official_shader_port": "FastAtlas",
        "tabi_cpu_port": "TABI CPU*",
        "tabi_inspired_proxy": "TABI proxy*",
        "xatlas_official": "xatlas",
        "sharedatlas_4start": "Ours 4-start",
        "sharedatlas_8start": "Ours uniform",
        "sharedatlas_8start_adaptive": "Ours adaptive density",
        "sharedatlas_fixed_quality_guarded": "Ours quality-safe rotation",
        "sharedatlas_selected": "Ours predeclared method",
    }
    width, row_h = 1860, 78
    left, top, header_h = 300, 104, 72
    column_w = (width - left - 30) // len(fixed_ids)
    height = top + header_h + len(assets) * row_h + 70
    canvas = Image.new("RGB", (width, height), (245, 247, 250))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (32, 22),
        f"{dataset_name} atlas benchmark ({coverage})",
        fill=(25, 34, 52),
        font=font(32, True),
    )
    draw.text(
        (32, 64),
        (
            "Each cell: output texel ratio ↓ / Linf stretch ↓. All outputs use matched quality limits."
            if texture_mode
            else "Each cell: L2 stretch ↓ / occupied chart pixels ↑. All rows use the same declared canvas."
        ),
        fill=(75, 87, 108),
        font=font(18),
    )
    for column, method_id in enumerate(fixed_ids):
        x = left + column * column_w
        draw.text((x + 10, top), labels[method_id], fill=(39, 49, 68), font=font(17, True))
    for row, asset in enumerate(assets):
        y = top + header_h + row * row_h
        fill = (255, 255, 255) if row % 2 == 0 else (238, 242, 247)
        draw.rectangle((20, y, width - 20, y + row_h - 4), fill=fill)
        draw.text((32, y + 11), asset["label"], fill=(34, 44, 62), font=font(17, True))
        draw.text(
            (32, y + 40),
            f"{asset['faces']:,} faces · {asset['components']} components · {asset['repeat_groups']} repeat groups",
            fill=(90, 100, 118),
            font=font(13),
        )
        by_id = {method["id"]: method for method in asset["methods"]}
        primary = selected_ours(asset)
        if primary is not None:
            by_id["sharedatlas_selected"] = primary
        comparable = [
            by_id[method_id]
            for method_id in fixed_ids
            if method_id in by_id
            and by_id[method_id]["status"] == "ok"
            and by_id[method_id]["ranking_comparable"]
        ]
        best_l2 = min(
            (paper_metric_value(method, "l2_stretch") for method in comparable),
            default=None,
        )
        best_occ = max((method["occupancy"] for method in comparable), default=None)
        valid_texture = [
            by_id[method_id]
            for method_id in fixed_ids
            if method_id in by_id and by_id[method_id].get("status") == "ok"
        ]
        best_texels = min(
            (method["texture_texel_ratio"] for method in valid_texture),
            default=None,
        )
        best_linf = min(
            (
                paper_metric_value(method, "linf_stretch")
                for method in valid_texture
            ),
            default=None,
        )
        for column, method_id in enumerate(fixed_ids):
            x = left + column * column_w
            method = by_id.get(method_id)
            if method is None or method["status"] != "ok":
                value = method["status"].upper() if method is not None else "MISSING"
                value_color = (166, 70, 70)
            else:
                if texture_mode:
                    texel_mark = (
                        "●"
                        if best_texels is not None
                        and abs(float(method["texture_texel_ratio"]) - best_texels)
                        <= 1e-12
                        else ""
                    )
                    paper_linf = paper_metric_value(method, "linf_stretch")
                    linf_mark = (
                        "●"
                        if best_linf is not None
                        and abs(paper_linf - best_linf)
                        <= SANDER_REPORTING_EQUALITY_TOLERANCE
                        else ""
                    )
                    value = f"{texel_mark}{100.0 * method['texture_texel_ratio']:.1f}% / {linf_mark}{paper_linf:.3f}"
                    value_color = (27, 105, 82) if texel_mark or linf_mark else (55, 65, 83)
                    l2_mark = texel_mark
                else:
                    paper_l2 = paper_metric_value(method, "l2_stretch")
                    l2_mark = (
                        "●"
                        if method["ranking_comparable"]
                        and best_l2 is not None
                        and abs(paper_l2 - best_l2)
                        <= SANDER_REPORTING_EQUALITY_TOLERANCE
                        else ""
                    )
                    occ_mark = (
                        "●"
                        if method["ranking_comparable"]
                        and best_occ is not None
                        and abs(float(method["occupancy"]) - best_occ) <= 1e-12
                        else ""
                    )
                    value = f"{l2_mark}{paper_l2:.3f} / {occ_mark}{100.0 * method['occupancy']:.1f}%"
                    value_color = (27, 105, 82) if l2_mark or occ_mark else (55, 65, 83)
            draw.text((x + 10, y + 25), value, fill=value_color, font=font(16, bool(value.startswith("●"))))
    draw.text(
        (32, height - 44),
        (
            "● best source-valid value in each row. Ratios use cropped W×H relative to each configured input."
            if texture_mode
            else "● best source-valid comparable value in each row. Occupancy is unique covered pixels / declared canvas."
        ),
        fill=(75, 87, 108),
        font=font(15),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


PAPER_METRICS = (
    ("l2_stretch", "Sander L2", "lower"),
    ("linf_stretch", "Sander Linf", "lower"),
    ("texture_texel_ratio", "output texel ratio", "lower"),
    ("texture_texels", "output texels", "lower"),
    ("sae_rgb255", "SAE", "lower"),
    ("flip_mean", "FLIP", "lower"),
    ("occupancy", "occupancy", "higher"),
    ("runtime_seconds", "runtime s", "lower"),
    ("peak_memory_mb", "peak memory MB", "lower"),
    # Width and height depend on a harmless quarter-turn of the whole atlas.
    # Report their means but never declare a winner from either axis alone.
    ("atlas_width", "atlas width", "descriptive"),
    ("atlas_height", "atlas height", "descriptive"),
    ("stored_charts", "canonical charts", "descriptive"),
)


def selected_ours(asset: dict[str, Any]) -> dict[str, Any] | None:
    by_id = {method["id"]: method for method in asset["methods"]}
    method_id = asset.get("primary_sharedatlas_method_id")
    if method_id is None:
        # Legacy result files did not record the predeclared method. Infer it
        # from available capabilities, never from which row happened to pass.
        for candidate in (
            "sharedatlas_quality_guarded",
            "sharedatlas_fixed_quality_guarded",
            "sharedatlas_joint_beam_adaptive",
            "sharedatlas_selective_reuse_adaptive",
            "sharedatlas_8start_adaptive",
            "sharedatlas_joint_beam",
            "sharedatlas_selective_reuse",
            "sharedatlas_8start",
        ):
            if candidate in by_id:
                method_id = candidate
                break
    method = by_id.get(method_id) if method_id is not None else None
    return method if method is not None and method.get("status") == "ok" else None


def selected_ours_with_failure(asset: dict[str, Any]) -> dict[str, Any] | None:
    selected = selected_ours(asset)
    if selected is not None:
        return selected
    by_id = {method["id"]: method for method in asset["methods"]}
    method_id = asset.get("primary_sharedatlas_method_id")
    if method_id is None:
        for candidate in (
            "sharedatlas_quality_guarded",
            "sharedatlas_fixed_quality_guarded",
            "sharedatlas_joint_beam_adaptive",
            "sharedatlas_selective_reuse_adaptive",
            "sharedatlas_8start_adaptive",
            "sharedatlas_joint_beam",
            "sharedatlas_selective_reuse",
            "sharedatlas_8start",
        ):
            if candidate in by_id:
                method_id = candidate
                break
    return by_id.get(method_id) if method_id is not None else None


def mean(rows: list[dict[str, Any]], key: str) -> float:
    return sum(paper_metric_value(row, key) for row in rows) / len(rows)


def build_paper_summary(document: dict[str, Any]) -> dict[str, Any]:
    texture_mode = any(
        asset.get("protocol") == "texture-size" for asset in document["assets"]
    )
    controlled_id = (
        "sharedatlas_8start_adaptive" if texture_mode else "sharedatlas_8start"
    )
    baselines: list[tuple[str, str, bool, str]] = [
        (
            controlled_id,
            "Controlled fixed charts + same packing/density oracle",
            True,
            "controlled_ablation",
        ),
        ("chameleon_reference", "Chameleon paper CPU port", True, "sota_context"),
        (
            "fastatlas_official_shader_port",
            "FastAtlas shader CPU port",
            True,
            "sota_context",
        ),
        ("xatlas_official", "xatlas official library", True, "sota_context"),
    ]
    present_method_ids = {
        method.get("id")
        for asset in document["assets"]
        for method in asset.get("methods", [])
    }
    comparisons = []
    required = {key for key, _, _ in PAPER_METRICS}
    for baseline_id, label, ranking_comparable, comparison_scope in baselines:
        pairs = []
        for asset in document["assets"]:
            if asset.get("input_validity", {}).get("status") == "invalid":
                continue
            ours = selected_ours(asset)
            baseline = next(
                (method for method in asset["methods"] if method["id"] == baseline_id),
                None,
            )
            if (
                ours is None
                or baseline is None
                or baseline.get("status") != "ok"
                or not required.issubset(ours)
                or not required.issubset(baseline)
            ):
                continue
            pairs.append(
                {
                    "asset_id": asset["id"],
                    "asset_label": asset["label"],
                    "ours_method": ours["id"],
                    "baseline": baseline,
                    "ours": ours,
                }
            )
        metric_rows = {}
        for key, metric_label, direction in PAPER_METRICS:
            baseline_rows = [pair["baseline"] for pair in pairs]
            ours_rows = [pair["ours"] for pair in pairs]
            tolerance = paper_metric_tolerance(key)
            wins = ties = losses = None
            if direction in {"lower", "higher"}:
                wins = ties = losses = 0
                for pair in pairs:
                    ours_value = paper_metric_value(pair["ours"], key)
                    baseline_value = paper_metric_value(pair["baseline"], key)
                    signed_improvement = (
                        baseline_value - ours_value
                        if direction == "lower"
                        else ours_value - baseline_value
                    )
                    if signed_improvement > tolerance:
                        wins += 1
                    elif signed_improvement < -tolerance:
                        losses += 1
                    else:
                        ties += 1
            metric_rows[key] = {
                "label": metric_label,
                "direction": direction,
                "baseline_mean": mean(baseline_rows, key) if pairs else None,
                "ours_mean": mean(ours_rows, key) if pairs else None,
                "ours_win_count": wins,
                "tie_count": ties,
                "ours_loss_count": losses,
                "comparison_tolerance": (
                    tolerance if direction in {"lower", "higher"} else None
                ),
            }
        comparisons.append(
            {
                "baseline_id": baseline_id,
                "baseline_label": label,
                "ranking_comparable": ranking_comparable,
                "comparison_scope": comparison_scope,
                "paired_valid_asset_count": len(pairs),
                "asset_ids": [pair["asset_id"] for pair in pairs],
                "ours_methods": sorted({pair["ours_method"] for pair in pairs}),
                "paired_rows": [
                    {
                        "asset_id": pair["asset_id"],
                        "asset_label": pair["asset_label"],
                        "ours_method": pair["ours_method"],
                        "baseline": {
                            key: paper_metric_value(pair["baseline"], key)
                            for key, _, _ in PAPER_METRICS
                        },
                        "ours": {
                            key: paper_metric_value(pair["ours"], key)
                            for key, _, _ in PAPER_METRICS
                        },
                        "baseline_atlas_dimensions": (
                            f"{pair['baseline']['atlas_width']}x"
                            f"{pair['baseline']['atlas_height']}"
                        ),
                        "ours_atlas_dimensions": (
                            f"{pair['ours']['atlas_width']}x"
                            f"{pair['ours']['atlas_height']}"
                        ),
                    }
                    for pair in pairs
                ],
                "metrics": metric_rows,
            }
        )
    validity_methods = [
        (baseline_id, label)
        for baseline_id, label, _, _ in baselines
    ]
    validity = []
    for method_id, label in validity_methods:
        rows = [
            next(
                (method for method in asset["methods"] if method["id"] == method_id),
                None,
            )
            for asset in document["assets"]
        ]
        rows = [row for row in rows if row is not None]
        validity.append(
            {
                "method_id": method_id,
                "method_label": label,
                "attempted_asset_count": sum(
                    row.get("status") != "skipped_invalid_input" for row in rows
                ),
                "skipped_invalid_input_count": sum(
                    row.get("status") == "skipped_invalid_input" for row in rows
                ),
                "valid_count": sum(row.get("status") == "ok" for row in rows),
                "invalid_count": sum(row.get("status") == "invalid" for row in rows),
                "failed_count": sum(row.get("status") == "failed" for row in rows),
                "reported_flip_count": sum(int(row.get("flip_count", 0)) for row in rows),
                "reported_inter_chart_overlap_pixels": sum(
                    int(row.get("inter_chart_overlap_pixels", 0)) for row in rows
                ),
                "reported_out_of_bounds_pixels": sum(
                    int(row.get("out_of_bounds_pixels", 0)) for row in rows
                ),
            }
        )
    ours_rows = [
        selected_ours_with_failure(asset) for asset in document["assets"]
    ]
    ours_rows = [row for row in ours_rows if row is not None]
    validity.append(
        {
            "method_id": "sharedatlas_selected",
            "method_label": "SharedAtlas selected certified variant",
            "attempted_asset_count": sum(
                row.get("status") != "skipped_invalid_input" for row in ours_rows
            ),
            "skipped_invalid_input_count": sum(
                row.get("status") == "skipped_invalid_input" for row in ours_rows
            ),
            "valid_count": sum(row.get("status") == "ok" for row in ours_rows),
            "invalid_count": sum(row.get("status") == "invalid" for row in ours_rows),
            "failed_count": sum(row.get("status") == "failed" for row in ours_rows),
            "reported_flip_count": sum(int(row.get("flip_count", 0)) for row in ours_rows),
            "reported_inter_chart_overlap_pixels": sum(
                int(row.get("inter_chart_overlap_pixels", 0)) for row in ours_rows
            ),
            "reported_out_of_bounds_pixels": sum(
                int(row.get("out_of_bounds_pixels", 0)) for row in ours_rows
            ),
        }
    )
    configured_count = int(
        document.get("completeness", {}).get(
            "configured_asset_count", len(document["assets"])
        )
    )
    completed_count = int(
        document.get("completeness", {}).get(
            "completed_asset_count", len(document["assets"])
        )
    )
    dataset_complete = bool(
        document.get("completeness", {}).get(
            "complete", completed_count == configured_count
        )
    )
    primary_method_predeclared = all(
        bool(asset.get("primary_sharedatlas_method_id"))
        for asset in document["assets"]
    )
    source_invalid_asset_ids = [
        str(asset.get("id", "<unknown>"))
        for asset in document["assets"]
        if asset.get("input_validity", {}).get("status") == "invalid"
    ]
    source_invalid_ids = set(source_invalid_asset_ids)
    primary_invalid_asset_ids: list[str] = []
    for asset in document["assets"]:
        if str(asset.get("id", "<unknown>")) in source_invalid_ids:
            continue
        method_id = asset.get("primary_sharedatlas_method_id")
        method = next(
            (
                row
                for row in asset.get("methods", [])
                if row.get("id") == method_id
            ),
            None,
        )
        if (
            not method_id
            or method is None
            or method.get("status") != "ok"
            or not required.issubset(method)
        ):
            primary_invalid_asset_ids.append(str(asset.get("id", "<unknown>")))
    missing_asset_ids = [
        str(asset_id)
        for asset_id in document.get("completeness", {}).get(
            "missing_asset_ids", []
        )
    ]
    primary_method_complete = (
        len(document["assets"]) == configured_count
        and not primary_invalid_asset_ids
        and not missing_asset_ids
    )
    primary_required_asset_count = (
        len(document["assets"]) - len(source_invalid_asset_ids)
    )
    primary_valid_asset_count = (
        primary_required_asset_count - len(primary_invalid_asset_ids)
    )
    provenance_recorded = "experiment" in document
    implementation_consistent = not bool(
        document.get("experiment", {}).get("mixed_implementation_results", False)
    )
    topology_assets = []
    for asset in document["assets"]:
        ours = selected_ours(asset)
        if ours is None or int(asset.get("repeat_groups", 0)) <= 0:
            continue
        control = next(
            (
                method
                for method in asset.get("methods", [])
                if method.get("id") == controlled_id
                and method.get("status") == "ok"
            ),
            None,
        )
        shared_groups = [
            group.get("id", "<unknown>")
            for group in ours.get("shared_repeat_groups", [])
            if group.get("shared", False)
        ]
        merged_orbits = list(ours.get("merged_boundary_orbits", []))
        topology_assets.append(
            {
                "asset_id": asset["id"],
                "asset_label": asset["label"],
                "detected_repeat_group_count": int(asset.get("repeat_groups", 0)),
                "selected_shared_group_ids": shared_groups,
                "selected_merge_orbit_ids": merged_orbits,
                "physical_chart_count": int(ours.get("physical_charts", 0)),
                "stored_chart_count": int(ours.get("stored_charts", 0)),
                "stored_chart_reduction": int(ours.get("physical_charts", 0))
                - int(ours.get("stored_charts", 0)),
                "fixed_texel_ratio": (
                    float(control["texture_texel_ratio"])
                    if control is not None
                    else None
                ),
                "ours_texel_ratio": float(ours["texture_texel_ratio"]),
                "relative_texel_reduction_vs_fixed": (
                    1.0
                    - float(ours["texture_texel_ratio"])
                    / float(control["texture_texel_ratio"])
                    if control is not None
                    and float(control["texture_texel_ratio"]) > 0.0
                    else None
                ),
            }
        )
    carving_assets = []
    for asset in document["assets"]:
        ours = selected_ours(asset)
        if ours is None or not ours.get("packing_aware_carving"):
            continue
        source_charts = int(
            ours.get("source_canonical_charts", ours.get("stored_charts", 0))
        )
        stored_charts = int(ours.get("stored_charts", 0))
        carving_assets.append(
            {
                "asset_id": asset["id"],
                "asset_label": asset["label"],
                "selected_candidate_id": ours.get("selected_candidate_id"),
                "source_canonical_charts": source_charts,
                "carved_canonical_charts": stored_charts,
                "introduced_piece_count": stored_charts - source_charts,
                "introduced_cut_edge_count": int(
                    ours.get("introduced_cut_edge_count", 0)
                ),
                "quarter_turned_piece_count": int(
                    ours.get("quarter_turned_piece_count", 0)
                ),
                "output_texels": int(ours["texture_texels"]),
                "occupancy": float(ours["occupancy"]),
            }
        )
    config = document.get("config", {})
    experiment = document.get("experiment", {})
    dataset_name = str(
        config.get(
            "name",
            experiment.get("dataset_name", config.get("id", "configured dataset")),
        )
    )
    input_resolutions = sorted(
        {
            int(asset.get("input_resolution", experiment.get("input_resolution", 0)))
            for asset in document["assets"]
            if int(asset.get("input_resolution", experiment.get("input_resolution", 0)))
            > 0
        }
    )
    return {
        "protocol": {
            "dataset": dataset_name,
            "mode": (
                "texture-size reduction" if texture_mode else "fixed-budget packing"
            ),
            "dataset_complete": dataset_complete,
            "completed_asset_count": completed_count,
            "configured_asset_count": configured_count,
            "primary_method_predeclared": primary_method_predeclared,
            "primary_method_complete": primary_method_complete,
            "primary_valid_asset_count": primary_valid_asset_count,
            "primary_required_asset_count": primary_required_asset_count,
            "primary_invalid_asset_ids": primary_invalid_asset_ids,
            "source_invalid_skipped_asset_count": len(source_invalid_asset_ids),
            "source_invalid_skipped_asset_ids": source_invalid_asset_ids,
            "missing_asset_ids": missing_asset_ids,
            "provenance_recorded": provenance_recorded,
            "implementation_consistent": implementation_consistent,
            "publication_eligible": (
                dataset_complete
                and primary_method_predeclared
                and primary_method_complete
                and provenance_recorded
                and implementation_consistent
            ),
            "validity_gate": "only paired rows with valid certified UV artifacts",
            "ours_selection": (
                "texture-size: minimum-output SharedAtlas frontier candidate "
                "subject to the component-wise best executable-baseline L2, Linf, "
                "SAE, and FLIP guards, no more output texels, and no lower "
                "occupancy; fixed-budget: maximum-occupancy certified candidate "
                "from the frozen rotation and slack-axis frontier subject to the "
                "same full-metric baseline envelope in the common fixed canvas"
            ),
            "quality_signal": (
                config.get(
                    "quality_signal",
                    "continuous correspondence-aware diagnostic RGB; not source albedo",
                )
            ),
            "sae": "Sander-style area-uniform surface RMS RGB error",
            "flip": "official NVIDIA LDR-FLIP 1.7, two frozen views, 67 PPD",
            "input_resolutions": input_resolutions,
            "compression_ratio": (
                "1 - output allocated texels / configured input texture texels"
            ),
            "fixed_budget_storage": (
                "the declared input-resolution square canvas; cropped extents are "
                "retained only as diagnostics"
            ),
            "method_availability": [
                {
                    "method_id": "chameleon_reference",
                    "label": "Chameleon paper CPU port",
                    "status": (
                        "executed" if "chameleon_reference" in present_method_ids else "not executed"
                    ),
                },
                {
                    "method_id": "fastatlas_official_shader_port",
                    "label": "FastAtlas official-shader CPU port",
                    "status": (
                        "executed"
                        if "fastatlas_official_shader_port" in present_method_ids
                        else "not executed"
                    ),
                },
                {
                    "method_id": "xatlas_official",
                    "label": "xatlas official library",
                    "status": (
                        "executed" if "xatlas_official" in present_method_ids else "not executed"
                    ),
                },
                {
                    "method_id": "tabi_official",
                    "label": "TABI official implementation",
                    "status": "unavailable: official source is not published",
                },
            ],
            "warning": (
                "No TABI proxy is admitted as an official TABI result; FastAtlas "
                "and Chameleon are CPU ports; the same-oracle row is a controlled "
                "ablation, and datasets without repeat metadata do not measure "
                "reuse or synchronized merging"
            ),
        },
        "topology_evidence": {
            "repeat_capable_asset_count": len(topology_assets),
            "reuse_selected_asset_count": sum(
                bool(asset["selected_shared_group_ids"])
                for asset in topology_assets
            ),
            "merge_selected_asset_count": sum(
                bool(asset["selected_merge_orbit_ids"])
                for asset in topology_assets
            ),
            "total_stored_chart_reduction": sum(
                asset["stored_chart_reduction"] for asset in topology_assets
            ),
            "assets": topology_assets,
        },
        "carving_evidence": {
            "selected_asset_count": len(carving_assets),
            "total_introduced_piece_count": sum(
                asset["introduced_piece_count"] for asset in carving_assets
            ),
            "total_introduced_cut_edge_count": sum(
                asset["introduced_cut_edge_count"] for asset in carving_assets
            ),
            "total_quarter_turned_piece_count": sum(
                asset["quarter_turned_piece_count"] for asset in carving_assets
            ),
            "assets": carving_assets,
        },
        "validity": validity,
        "comparisons": comparisons,
    }


def render_paper_summary(
    summary: dict[str, Any], output: Path, json_output: Path, csv_output: Path
) -> None:
    json_output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with csv_output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["baseline", "paired_n", "metric", "direction", "baseline_mean", "ours_mean", "ours_wins"]
        )
        for comparison in summary["comparisons"]:
            for metric in comparison["metrics"].values():
                writer.writerow(
                    [
                        comparison["baseline_label"],
                        comparison["paired_valid_asset_count"],
                        metric["label"],
                        metric["direction"],
                        metric["baseline_mean"],
                        metric["ours_mean"],
                        metric["ours_win_count"],
                    ]
                )
    pair_csv = csv_output.with_name("paper_metric_pairs.csv")
    metric_keys = tuple(key for key, _, _ in PAPER_METRICS)
    with pair_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["baseline", "asset_id", "asset_label", "ours_method"]
            + [f"baseline_{key}" for key in metric_keys]
            + [f"ours_{key}" for key in metric_keys]
            + ["baseline_atlas_dimensions", "ours_atlas_dimensions"]
        )
        for comparison in summary["comparisons"]:
            for pair in comparison["paired_rows"]:
                writer.writerow(
                    [
                        comparison["baseline_label"],
                        pair["asset_id"],
                        pair["asset_label"],
                        pair["ours_method"],
                    ]
                    + [pair["baseline"][key] for key in metric_keys]
                    + [pair["ours"][key] for key in metric_keys]
                    + [
                        pair["baseline_atlas_dimensions"],
                        pair["ours_atlas_dimensions"],
                    ]
                )

    comparisons = summary["comparisons"]
    columns = tuple(label for _, label, _ in PAPER_METRICS)
    keys = tuple(key for key, _, _ in PAPER_METRICS)
    column_width = 230
    width, height = 410 + column_width * len(columns), 230 + 138 * len(comparisons)
    canvas = Image.new("RGB", (width, height), (245, 247, 250))
    draw = ImageDraw.Draw(canvas)
    protocol = summary["protocol"]
    coverage = (
        "complete"
        if protocol["dataset_complete"]
        else f"PARTIAL {protocol['completed_asset_count']}/{protocol['configured_asset_count']}"
    )
    if not protocol["implementation_consistent"]:
        coverage += ", mixed builds (development only)"
    draw.text(
        (34, 24),
        f"{protocol['dataset']} — {protocol['mode']} ({coverage})",
        fill=(25, 34, 52),
        font=font(32, True),
    )
    draw.text(
        (34, 69),
        "Paired source-valid means: baseline / selected SharedAtlas. Lower is better except occupancy. Quality uses the configured frozen signal or albedo.",
        fill=(75, 87, 108),
        font=font(18),
    )
    left, top = 390, 128
    for column, label in enumerate(columns):
        draw.text((left + column * column_width, top), label, fill=(45, 56, 75), font=font(18, True))
    for row, comparison in enumerate(comparisons):
        y = top + 54 + row * 138
        draw.rounded_rectangle((24, y - 10, width - 24, y + 112), radius=12, fill=(255, 255, 255))
        suffix = "" if comparison["ranking_comparable"] else "*"
        draw.text((42, y + 2), comparison["baseline_label"] + suffix, fill=(30, 40, 58), font=font(18, True))
        draw.text((42, y + 36), f"paired n={comparison['paired_valid_asset_count']}", fill=(88, 98, 116), font=font(15))
        for column, key in enumerate(keys):
            metric = comparison["metrics"][key]
            baseline = metric["baseline_mean"]
            ours = metric["ours_mean"]
            if baseline is None or ours is None:
                value = "n/a"
            elif key in {"texture_texel_ratio", "occupancy"}:
                value = f"{100.0 * baseline:.1f}% / {100.0 * ours:.1f}%"
            elif key in {"texture_texels", "atlas_width", "atlas_height", "stored_charts"}:
                value = f"{baseline:,.1f} / {ours:,.1f}"
            elif key in {"runtime_seconds", "peak_memory_mb"}:
                value = f"{baseline:.1f} / {ours:.1f}"
            else:
                value = f"{baseline:.4f} / {ours:.4f}"
            draw.text((left + column * column_width, y + 16), value, fill=(38, 60, 80), font=font(15, True))
            if metric["ours_win_count"] is not None:
                draw.text(
                    (left + column * column_width, y + 49),
                    f"ours wins {metric['ours_win_count']}/{comparison['paired_valid_asset_count']}",
                    fill=(27, 105, 82),
                    font=font(13),
                )
    draw.text(
        (34, height - 48),
        "Official TABI is unavailable; no proxy is included in the ranking.",
        fill=(166, 70, 70),
        font=font(16),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def render_topology_evidence(summary: dict[str, Any], output: Path) -> None:
    evidence = summary["topology_evidence"]
    rows = evidence["assets"]
    width = 1680
    top = 140
    row_height = 90
    height = top + row_height * len(rows) + 70
    canvas = Image.new("RGB", (width, height), (245, 247, 250))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (32, 22),
        f"{summary['protocol']['dataset']} topology and reuse evidence",
        fill=(25, 34, 52),
        font=font(31, True),
    )
    draw.text(
        (32, 66),
        (
            f"Reuse selected on {evidence['reuse_selected_asset_count']}/"
            f"{evidence['repeat_capable_asset_count']} repeat-capable assets; "
            f"merge selected on {evidence['merge_selected_asset_count']}; "
            f"{evidence['total_stored_chart_reduction']} stored charts removed."
        ),
        fill=(75, 87, 108),
        font=font(18),
    )
    headers = (
        ("asset", 32),
        ("repeat groups", 300),
        ("selected reuse", 500),
        ("selected merges", 790),
        ("charts stored / physical", 1030),
        ("texel ratio fixed -> ours", 1320),
    )
    for label, x in headers:
        draw.text((x, 110), label, fill=(39, 49, 68), font=font(16, True))
    for index, row in enumerate(rows):
        y = top + index * row_height
        fill = (255, 255, 255) if index % 2 == 0 else (238, 242, 247)
        draw.rectangle((20, y, width - 20, y + row_height - 5), fill=fill)
        shared = row["selected_shared_group_ids"]
        merged = row["selected_merge_orbit_ids"]
        reduction = row["relative_texel_reduction_vs_fixed"]
        fixed_ratio = row["fixed_texel_ratio"]
        ours_ratio = row["ours_texel_ratio"]
        ratio_text = (
            f"{fixed_ratio:.4f} -> {ours_ratio:.4f}"
            if fixed_ratio is not None and ours_ratio is not None
            else "n/a"
        )
        values = (
            (row["asset_label"], 32),
            (str(row["detected_repeat_group_count"]), 300),
            ((", ".join(shared) if shared else "none"), 500),
            ((", ".join(map(str, merged)) if merged else "none"), 790),
            (
                f"{row['stored_chart_count']} / {row['physical_chart_count']} "
                f"(-{row['stored_chart_reduction']})",
                1030,
            ),
            (
                ratio_text
                + (f"  (-{100.0 * reduction:.2f}%)" if reduction else ""),
                1320,
            ),
        )
        for value, x in values:
            active = (x == 500 and bool(shared)) or (
                x == 790 and bool(merged)
            )
            draw.text(
                (x, y + 29),
                value,
                fill=(20, 116, 92) if active else (45, 56, 75),
                font=font(16, active),
            )
    draw.text(
        (32, height - 40),
        (
            "No merge orbit was selected; this report supports reuse, not an empirical merge gain."
            if evidence["merge_selected_asset_count"] == 0
            else "Selected merge and reuse decisions are listed above."
        ),
        fill=(166, 70, 70),
        font=font(16, True),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--refresh-artifacts", action="store_true")
    args = parser.parse_args()
    document = json.loads(args.results.read_text(encoding="utf-8"))
    if args.refresh_artifacts:
        refresh_generated_artifacts(document, args.output)
        args.results.write_text(json.dumps(document, indent=2), encoding="utf-8")
    for asset in document["assets"]:
        render_asset(
            asset,
            args.output / "assets" / asset["id"] / "comparison_atlases.png",
        )
    render_aggregate(document, args.output / "aggregate_comparison.png")
    summary = build_paper_summary(document)
    render_paper_summary(
        summary,
        args.output / "paper_metric_comparison.png",
        args.output / "paper_metric_summary.json",
        args.output / "paper_metric_summary.csv",
    )
    render_topology_evidence(
        summary, args.output / "topology_reuse_evidence.png"
    )
    print(f"wrote {args.output / 'aggregate_comparison.png'}")


if __name__ == "__main__":
    main()
