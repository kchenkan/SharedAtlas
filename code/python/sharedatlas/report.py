"""Deterministic paired statistics and tabular M5 reports."""

from __future__ import annotations

import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


METRIC_FIELDS = (
    "valid",
    "atlas_width",
    "atlas_height",
    "allocated_atlas_pixels",
    "max_common_texel_scale",
    "effective_texel_density",
    "unique_stored_pixels",
    "gutter_aware_occupancy",
    "reuse_factor",
    "physical_chart_count",
    "canonical_chart_count",
    "seam_length_raw",
    "seam_length_normalized",
    "conformal_p95",
    "conformal_max",
    "area_stretch_p95",
    "area_stretch_max",
    "flip_count",
    "self_overlap_pixels",
    "inter_chart_overlap_pixels",
    "out_of_bounds_pixels",
    "minimum_gutter_px",
    "peak_memory_mb",
)


def median(values: Iterable[float]) -> float | None:
    data = list(values)
    return statistics.median(data) if data else None


def bootstrap_median_interval(
    values: Iterable[float], samples: int = 2000, seed: int = 1729
) -> tuple[float | None, float | None]:
    data = list(values)
    if not data:
        return None, None
    generator = random.Random(seed)
    bootstrapped = sorted(
        statistics.median(generator.choices(data, k=len(data)))
        for _ in range(max(1, samples))
    )
    low = bootstrapped[int(0.025 * (len(bootstrapped) - 1))]
    high = bootstrapped[int(0.975 * (len(bootstrapped) - 1))]
    return low, high


def exact_sign_test_pvalue(wins: int, losses: int) -> float | None:
    count = wins + losses
    if count == 0:
        return None
    extreme = min(wins, losses)
    cumulative = sum(math.comb(count, value) for value in range(extreme + 1))
    return min(1.0, 2.0 * cumulative / (2**count))


def _pair_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["asset_id"],
        row["resolution"],
        row["gutter_px"],
        row["max_conformal"],
        row["max_area_stretch"],
    )


def paired_comparison(
    rows: list[dict[str, Any]],
    method_id: str,
    baseline_id: str,
    bootstrap_samples: int,
) -> dict[str, Any]:
    method_rows = {
        _pair_key(row): row
        for row in rows
        if row["method_id"] == method_id
        and row.get("status") == "ok"
        and row.get("valid")
    }
    baseline_rows = {
        _pair_key(row): row
        for row in rows
        if row["method_id"] == baseline_id
        and row.get("status") == "ok"
        and row.get("valid")
    }
    gains: list[float] = []
    wins = losses = ties = 0
    for key in sorted(method_rows.keys() & baseline_rows.keys()):
        candidate = float(method_rows[key]["max_common_texel_scale"])
        baseline = float(baseline_rows[key]["max_common_texel_scale"])
        if baseline <= 0.0:
            continue
        gain = 100.0 * (candidate / baseline - 1.0)
        gains.append(gain)
        if gain > 1e-9:
            wins += 1
        elif gain < -1e-9:
            losses += 1
        else:
            ties += 1
    low, high = bootstrap_median_interval(gains, bootstrap_samples)
    return {
        "method_id": method_id,
        "baseline_id": baseline_id,
        "paired_count": len(gains),
        "median_linear_scale_gain_percent": median(gains),
        "bootstrap_95_percent_interval": [low, high],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_rate": wins / len(gains) if gains else None,
        "two_sided_sign_test_pvalue": exact_sign_test_pvalue(wins, losses),
    }


def strongest_sequential_comparison(
    rows: list[dict[str, Any]], bootstrap_samples: int
) -> dict[str, Any]:
    identifiers = {
        "full": "sharedatlas_full",
        "merge_then_share": "merge_then_share",
        "share_then_merge": "share_then_synchronized_merge",
    }
    indexed: dict[str, dict[tuple[Any, ...], dict[str, Any]]] = {}
    for label, method_id in identifiers.items():
        indexed[label] = {
            _pair_key(row): row
            for row in rows
            if row["method_id"] == method_id
            and row.get("status") == "ok"
            and row.get("valid")
        }
    keys = set(indexed["full"])
    keys &= set(indexed["merge_then_share"])
    keys &= set(indexed["share_then_merge"])
    gains: list[float] = []
    wins = losses = ties = 0
    for key in sorted(keys):
        full = float(indexed["full"][key]["max_common_texel_scale"])
        strongest = max(
            float(indexed["merge_then_share"][key]["max_common_texel_scale"]),
            float(indexed["share_then_merge"][key]["max_common_texel_scale"]),
        )
        if strongest <= 0.0:
            continue
        gain = 100.0 * (full / strongest - 1.0)
        gains.append(gain)
        if gain > 1e-9:
            wins += 1
        elif gain < -1e-9:
            losses += 1
        else:
            ties += 1
    low, high = bootstrap_median_interval(gains, bootstrap_samples)
    return {
        "method_id": "sharedatlas_full",
        "baseline_id": "strongest_sequential_per_pair",
        "paired_count": len(gains),
        "median_linear_scale_gain_percent": median(gains),
        "bootstrap_95_percent_interval": [low, high],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_rate": wins / len(gains) if gains else None,
        "two_sided_sign_test_pvalue": exact_sign_test_pvalue(wins, losses),
    }


def write_results_csv(rows: list[dict[str, Any]], path: Path) -> None:
    metadata = (
        "dataset_id",
        "asset_id",
        "repeat_bin",
        "method_id",
        "method_label",
        "method_family",
        "resolution",
        "gutter_px",
        "max_conformal",
        "max_area_stretch",
        "status",
        "failure_reason",
    )
    runtime_fields = tuple(f"runtime_ms_{name}" for name in (
        "preprocess", "matching", "parameterization", "search", "packing", "total"
    ))
    fields = metadata + METRIC_FIELDS + runtime_fields
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_summary(
    rows: list[dict[str, Any]],
    method_ids: list[str],
    bootstrap_samples: int,
    native_coverage: dict[str, str],
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["method_id"]].append(row)
    methods: list[dict[str, Any]] = []
    for method_id in method_ids:
        values = grouped.get(method_id, [])
        attempted = [row for row in values if row.get("status") != "skipped"]
        skipped = [row for row in values if row.get("status") == "skipped"]
        failed = [row for row in attempted if row.get("status") == "failed"]
        valid = [
            row
            for row in attempted
            if row.get("status") == "ok" and row.get("valid")
        ]
        methods.append(
            {
                "method_id": method_id,
                "attempted": len(attempted),
                "skipped": len(skipped),
                "failed": len(failed),
                "valid": len(valid),
                "valid_rate": len(valid) / len(attempted) if attempted else None,
                "median_max_common_texel_scale": median(
                    float(row["max_common_texel_scale"]) for row in valid
                ),
                "median_seam_length_normalized": median(
                    float(row["seam_length_normalized"]) for row in valid
                ),
                "median_conformal_p95": median(
                    float(row["conformal_p95"]) for row in valid
                ),
            }
        )
    paired: list[dict[str, Any]] = []
    if "sharedatlas_full" in method_ids:
        for baseline in method_ids:
            if baseline != "sharedatlas_full":
                paired.append(
                    paired_comparison(
                        rows, "sharedatlas_full", baseline, bootstrap_samples
                    )
                )
        if {
            "merge_then_share",
            "share_then_synchronized_merge",
        }.issubset(method_ids):
            paired.append(strongest_sequential_comparison(rows, bootstrap_samples))
    repeat_bins: list[dict[str, Any]] = []
    for repeat_bin in sorted({row["repeat_bin"] for row in rows}):
        for method_id in method_ids:
            bin_rows = [
                row
                for row in rows
                if row["repeat_bin"] == repeat_bin
                and row["method_id"] == method_id
                and row.get("status") == "ok"
                and row.get("valid")
            ]
            if bin_rows:
                repeat_bins.append(
                    {
                        "repeat_bin": repeat_bin,
                        "method_id": method_id,
                        "valid_count": len(bin_rows),
                        "median_max_common_texel_scale": median(
                            float(row["max_common_texel_scale"])
                            for row in bin_rows
                        ),
                    }
                )
    return {
        "version": 1,
        "method_summaries": methods,
        "paired_comparisons": paired,
        "repeat_bin_summaries": repeat_bins,
        "native_pipeline_coverage": native_coverage,
        "limitations": [
            "Native third-party pipelines are never substituted with controlled wrappers.",
            "No-repair-cut and average-distortion ablations remain unavailable until those objectives exist.",
        ],
    }


def write_summary_markdown(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# SharedAtlas benchmark summary",
        "",
        "## Method validity and medians",
        "",
        "| Method | Valid / Attempted | Valid rate | Median s* | Median seam | Median conformal p95 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in summary["method_summaries"]:
        rate = item["valid_rate"]
        rate_text = f"{rate:.1%}" if rate is not None else "n/a"
        scale = item["median_max_common_texel_scale"]
        seam = item["median_seam_length_normalized"]
        conformal = item["median_conformal_p95"]
        lines.append(
            f"| {item['method_id']} | {item['valid']} / {item['attempted']} | "
            f"{rate_text} | {f'{scale:.6g}' if scale is not None else 'n/a'} | "
            f"{f'{seam:.6g}' if seam is not None else 'n/a'} | "
            f"{f'{conformal:.6g}' if conformal is not None else 'n/a'} |"
        )
    lines.extend(
        [
            "",
            "## Paired linear-scale comparisons",
            "",
            "| Method | Baseline | Pairs | Median gain | 95% bootstrap CI | W/L/T | Sign-test p |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for item in summary["paired_comparisons"]:
        interval = item["bootstrap_95_percent_interval"]
        median_gain = item["median_linear_scale_gain_percent"]
        pvalue = item["two_sided_sign_test_pvalue"]
        gain_text = f"{median_gain:.3f}%" if median_gain is not None else "n/a"
        interval_text = (
            f"[{interval[0]:.3f}, {interval[1]:.3f}]"
            if interval[0] is not None and interval[1] is not None
            else "n/a"
        )
        pvalue_text = f"{pvalue:.4g}" if pvalue is not None else "n/a"
        lines.append(
            f"| {item['method_id']} | {item['baseline_id']} | {item['paired_count']} | "
            f"{gain_text} | {interval_text} | "
            f"{item['wins']}/{item['losses']}/{item['ties']} | "
            f"{pvalue_text} |"
        )
    lines.extend(
        [
            "",
            "## Native pipeline coverage",
            "",
        ]
    )
    for method, reason in summary["native_pipeline_coverage"].items():
        lines.append(f"- `{method}`: {reason}")
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {text}" for text in summary["limitations"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_summary_json(summary: dict[str, Any], path: Path) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
