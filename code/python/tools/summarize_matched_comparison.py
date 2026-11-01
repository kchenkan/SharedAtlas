"""Create a compact report from matched baseline/candidate metric JSON files."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def percentage(candidate: float, baseline: float) -> float:
    return 100.0 * (candidate / baseline - 1.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        action="append",
        nargs=3,
        metavar=("ASSET_ID", "BASELINE_JSON", "CANDIDATE_JSON"),
        required=True,
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    args = parser.parse_args()

    cases = []
    for asset_id, baseline_path, candidate_path in args.case:
        baseline = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
        candidate = json.loads(Path(candidate_path).read_text(encoding="utf-8"))
        if baseline["resolution"] != candidate["resolution"]:
            raise ValueError(f"{asset_id}: resolution mismatch")
        if baseline["gutter_px"] != candidate["gutter_px"]:
            raise ValueError(f"{asset_id}: gutter mismatch")
        if not baseline["valid"] or not candidate["valid"]:
            raise ValueError(
                f"{asset_id}: matched report requires two valid certified results"
            )
        cases.append(
            {
                "asset_id": asset_id,
                "resolution": baseline["resolution"],
                "gutter_px": baseline["gutter_px"],
                "baseline_valid": baseline["valid"],
                "candidate_valid": candidate["valid"],
                "baseline_scale": baseline["max_common_texel_scale"],
                "candidate_scale": candidate["max_common_texel_scale"],
                "scale_gain_percent": percentage(
                    candidate["max_common_texel_scale"],
                    baseline["max_common_texel_scale"],
                ),
                "density_gain_percent": percentage(
                    candidate["effective_texel_density"],
                    baseline["effective_texel_density"],
                ),
                "baseline_canonical_charts": baseline["canonical_chart_count"],
                "candidate_canonical_charts": candidate["canonical_chart_count"],
                "canonical_chart_reduction_percent": 100.0
                * (
                    1.0
                    - candidate["canonical_chart_count"]
                    / baseline["canonical_chart_count"]
                ),
                "baseline_seam": baseline["seam_length_normalized"],
                "candidate_seam": candidate["seam_length_normalized"],
                "occupancy_delta_points": 100.0
                * (
                    candidate["gutter_aware_occupancy"]
                    - baseline["gutter_aware_occupancy"]
                ),
                "baseline_runtime_ms": baseline["runtime_ms"]["total"],
                "candidate_runtime_ms": candidate["runtime_ms"]["total"],
            }
        )

    document = {
        "comparison": "UVAtlas topology + common pack versus synchronized exact reuse + common pack",
        "case_count": len(cases),
        "median_scale_gain_percent": statistics.median(
            case["scale_gain_percent"] for case in cases
        ),
        "median_density_gain_percent": statistics.median(
            case["density_gain_percent"] for case in cases
        ),
        "cases": cases,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Matched external comparison",
        "",
        "UVAtlas supplies the chart topology. Both columns then use the same "
        "SharedAtlas fixed-resolution packing search, resolution, and gutter.",
        "",
        "| Asset | Scale baseline | Scale reuse | Scale gain | Density gain | Canonical charts | Occupancy Δ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for case in cases:
        lines.append(
            f"| {case['asset_id']} | {case['baseline_scale']:.3f} | "
            f"{case['candidate_scale']:.3f} | {case['scale_gain_percent']:.2f}% | "
            f"{case['density_gain_percent']:.2f}% | "
            f"{case['baseline_canonical_charts']} → {case['candidate_canonical_charts']} | "
            f"{case['occupancy_delta_points']:+.2f} pp |"
        )
    lines.extend(
        [
            "",
            f"Median scale gain: {document['median_scale_gain_percent']:.2f}%.",
            f"Median effective-density gain: {document['median_density_gain_percent']:.2f}%.",
            "",
        ]
    )
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
