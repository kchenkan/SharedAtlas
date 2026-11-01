"""Baseline-independent Pareto analysis for atlas benchmark outputs.

The packers are run and frozen before this module is invoked.  In particular,
external method values never participate in SharedAtlas candidate generation or
Pareto pruning.  Baseline rows are used only by the post-hoc matched-budget and
matched-quality reports.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


EXTERNAL_METHOD_FAMILIES = {
    "chameleon_reference": "chameleon",
    "fastatlas_official_shader_port": "fastatlas",
    "xatlas_official": "xatlas",
}

FAMILY_LABELS = {
    "chameleon": "Chameleon CPU port",
    "fastatlas": "FastAtlas shader CPU port",
    "xatlas": "xatlas official",
    "sharedatlas": "SharedAtlas",
}

STANDARD_COLUMNS = (
    "Dataset",
    "Method",
    "n",
    "L2",
    "Linf",
    "Texel ratio",
    "Mean texels",
    "SAE",
    "FLIP",
    "Occupancy",
    "Runtime",
    "Peak MB",
)

# These rows were selected, generated, or repaired using an executable
# baseline's measured output.  They are useful diagnostics, but admitting them
# to the independent SharedAtlas frontier would reintroduce the circularity
# that this report is designed to remove.
BASELINE_CONDITIONED_SHAREDATLAS_TOKENS = (
    "quality_guarded",
    "fixed_quality_guarded",
    "full_quality_fallback",
    "quality_frontier",
    "axis_density",
    "similarity_density",
    "packing_aware_carving",
    "quality_target_xatlas",
    "xatlas_quality_source",
)

QUALITY_KEYS = ("l2_stretch", "linf_stretch", "sae_rgb255", "flip_mean")
BUDGET_COMPARE_KEYS = QUALITY_KEYS + (
    "occupancy",
    "runtime_seconds",
    "peak_memory_mb",
)
CORE_KEYS = (
    "texture_texels",
    "l2_stretch",
    "linf_stretch",
    "sae_rgb255",
    "flip_mean",
    "occupancy",
)
FULL_KEYS = CORE_KEYS + ("runtime_seconds", "peak_memory_mb")

# Descriptive paper fields.  These are exported with every frozen point, but
# are not all Pareto objectives: atlas width/height are a representation of
# texture_texels, and fewer stored charts is evidence of reuse rather than an
# unconditional quality improvement.
OPTIONAL_REPORT_KEYS = (
    "texture_texel_ratio",
    "atlas_width",
    "atlas_height",
    "cropped_atlas_width",
    "cropped_atlas_height",
    "stored_charts",
    "physical_charts",
    "texture_png_bytes",
    "compression_ratio",
)

DIRECTIONS = {
    "texture_texels": "lower",
    "l2_stretch": "lower",
    "linf_stretch": "lower",
    "sae_rgb255": "lower",
    "flip_mean": "lower",
    "occupancy": "higher",
    "runtime_seconds": "lower",
    "peak_memory_mb": "lower",
}

TOLERANCES = {
    "texture_texels": 0.0,
    "l2_stretch": 5e-5,
    "linf_stretch": 5e-5,
    "sae_rgb255": 1e-6,
    "flip_mean": 5e-7,
    "occupancy": 1e-12,
    "runtime_seconds": 1e-9,
    "peak_memory_mb": 1e-9,
}


@dataclass(frozen=True)
class AtlasPoint:
    asset_id: str
    asset_label: str
    family: str
    method_id: str
    method_label: str
    run_id: str
    protocol: str
    source: str
    input_identity: str
    input_texture_texels: int
    metrics: dict[str, float]
    is_primary: bool = True

    @property
    def point_id(self) -> str:
        return f"{self.run_id}:{self.method_id}"


def method_family(
    method_id: str, *, standalone_no_external_oracle: bool = False
) -> str | None:
    if method_id in EXTERNAL_METHOD_FAMILIES:
        return EXTERNAL_METHOD_FAMILIES[method_id]
    if not method_id.startswith("sharedatlas_"):
        return None
    if (
        not standalone_no_external_oracle
        and any(
            token in method_id
            for token in BASELINE_CONDITIONED_SHAREDATLAS_TOKENS
        )
    ):
        return None
    return "sharedatlas"


def _finite_metrics(method: dict[str, Any]) -> dict[str, float] | None:
    required = tuple(key for key in FULL_KEYS if key != "runtime_seconds")
    if not all(key in method for key in required):
        return None
    runtime = method.get("runtime_seconds", method.get("elapsed_seconds"))
    if runtime is None and "total_time_ms" in method:
        runtime = float(method["total_time_ms"]) / 1000.0
    if runtime is None:
        return None
    metrics = {key: float(method[key]) for key in required}
    metrics["runtime_seconds"] = float(runtime)
    if not all(math.isfinite(value) for value in metrics.values()):
        return None
    if metrics["texture_texels"] <= 0.0:
        return None
    # Sander stretch is reported with 1 as the ideal value.  A raw value
    # below 1 denotes magnification, not quality better than the ideal, so
    # clamp it exactly as the paper-metric path in run_sota_dataset does.
    metrics["l2_stretch"] = max(1.0, metrics["l2_stretch"])
    metrics["linf_stretch"] = max(1.0, metrics["linf_stretch"])
    for key in OPTIONAL_REPORT_KEYS:
        if key in method:
            value = float(method[key])
            if math.isfinite(value):
                metrics[key] = value
    return metrics


def load_points(
    inputs: Sequence[tuple[str, Path]],
    *,
    texture_primary_reuse: str | None = None,
    texture_primary_control: str | None = None,
) -> tuple[list[AtlasPoint], list[dict[str, str]]]:
    points: list[AtlasPoint] = []
    exclusions: list[dict[str, str]] = []
    for run_id, source in inputs:
        document = json.loads(source.read_text(encoding="utf-8"))
        for asset in document.get("assets", []):
            asset_id = str(asset["id"])
            asset_label = str(asset.get("label", asset_id))
            protocol = str(asset.get("protocol") or document.get("experiment", {}).get("protocol") or "unspecified")
            common_input = asset.get("common_input", {})
            input_identity = str(
                common_input.get("physical_obj_sha256")
                or common_input.get("native_obj_sha256")
                or ""
            )
            declared_input_texels = int(asset.get("input_texture_texels") or 0)
            primary_method_id = str(asset.get("primary_sharedatlas_method_id") or "")
            method_ids = {str(method.get("id", "")) for method in asset.get("methods", [])}
            if protocol == "texture-size":
                has_repeats = int(asset.get("repeat_groups") or 0) > 0
                if texture_primary_reuse and has_repeats:
                    # Keep the primary absent when its predeclared candidate
                    # was not executed or failed.  Never silently replace a
                    # missing reuse result with the fixed-chart control.
                    primary_method_id = texture_primary_reuse
                elif texture_primary_control and texture_primary_control in method_ids:
                    primary_method_id = texture_primary_control
            for method in asset.get("methods", []):
                method_id = str(method.get("id", ""))
                family = method_family(
                    method_id,
                    standalone_no_external_oracle=(
                        method.get("standalone_no_external_oracle") is True
                    ),
                )
                reason = ""
                if method.get("status") != "ok":
                    reason = f"status={method.get('status', 'missing')}"
                elif family is None:
                    reason = "not an independent ranked family/candidate"
                metrics = _finite_metrics(method) if not reason else None
                if not reason and metrics is None:
                    reason = "missing or non-finite Pareto metric"
                if reason:
                    exclusions.append(
                        {
                            "run_id": run_id,
                            "asset_id": asset_id,
                            "method_id": method_id,
                            "reason": reason,
                        }
                    )
                    continue
                assert family is not None and metrics is not None
                input_texels = declared_input_texels
                if input_texels <= 0:
                    ratio = float(method.get("texture_texel_ratio") or 0.0)
                    if ratio > 0.0:
                        input_texels = int(round(metrics["texture_texels"] / ratio))
                points.append(
                    AtlasPoint(
                        asset_id=asset_id,
                        asset_label=asset_label,
                        family=family,
                        method_id=method_id,
                        method_label=str(method.get("label", method_id)),
                        run_id=run_id,
                        protocol=protocol,
                        source=str(source.resolve()),
                        input_identity=input_identity,
                        input_texture_texels=input_texels,
                        metrics=metrics,
                        is_primary=(
                            family != "sharedatlas"
                            or method_id == primary_method_id
                        ),
                    )
                )
    identities: dict[str, set[str]] = {}
    for point in points:
        if point.input_identity:
            identities.setdefault(point.asset_id, set()).add(point.input_identity)
    mismatches = {
        asset_id: values for asset_id, values in identities.items() if len(values) > 1
    }
    if mismatches:
        details = "; ".join(
            f"{asset_id}: {sorted(values)}"
            for asset_id, values in sorted(mismatches.items())
        )
        raise ValueError(f"Pareto inputs do not use identical asset UV inputs: {details}")
    return deduplicate_points(points), exclusions


def _equivalent(left: AtlasPoint, right: AtlasPoint, keys: Sequence[str]) -> bool:
    return all(
        abs(left.metrics[key] - right.metrics[key]) <= TOLERANCES[key]
        for key in keys
    )


def deduplicate_points(points: Iterable[AtlasPoint]) -> list[AtlasPoint]:
    unique: list[AtlasPoint] = []
    for point in sorted(
        points,
        key=lambda item: (
            item.asset_id,
            item.family,
            item.run_id,
            item.method_id,
        ),
    ):
        if any(
            point.asset_id == existing.asset_id
            and point.family == existing.family
            and _equivalent(point, existing, FULL_KEYS)
            for existing in unique
        ):
            continue
        unique.append(point)
    return unique


def dominates(left: AtlasPoint, right: AtlasPoint, keys: Sequence[str]) -> bool:
    """Return whether left is no worse in all keys and better in at least one."""
    no_worse = True
    strictly_better = False
    for key in keys:
        tolerance = TOLERANCES[key]
        a = left.metrics[key]
        b = right.metrics[key]
        if DIRECTIONS[key] == "lower":
            no_worse &= a <= b + tolerance
            strictly_better |= a < b - tolerance
        else:
            no_worse &= a + tolerance >= b
            strictly_better |= a > b + tolerance
    return bool(no_worse and strictly_better)


def pareto_front(points: Sequence[AtlasPoint], keys: Sequence[str]) -> list[AtlasPoint]:
    frontier = [
        point
        for point in points
        if not any(
            other is not point and dominates(other, point, keys)
            for other in points
        )
    ]
    unique: list[AtlasPoint] = []
    # Repeated runs can produce the same atlas with different wall-time noise.
    # Count a quality/storage operating point once. The full frontier retains
    # distinct points only when a full reported metric actually differs.
    for point in sorted(
        frontier,
        key=lambda item: (
            item.metrics["runtime_seconds"],
            item.metrics["peak_memory_mb"],
            item.point_id,
        ),
    ):
        if any(_equivalent(point, existing, keys) for existing in unique):
            continue
        unique.append(point)
    return unique


def build_frontiers(points: Sequence[AtlasPoint], keys: Sequence[str]) -> list[AtlasPoint]:
    grouped: dict[tuple[str, str], list[AtlasPoint]] = {}
    for point in points:
        grouped.setdefault((point.asset_id, point.family), []).append(point)
    result: list[AtlasPoint] = []
    for group in grouped.values():
        result.extend(pareto_front(group, keys))
    return sorted(result, key=lambda point: (point.asset_id, point.family, point.point_id))


def best_point(points: Sequence[AtlasPoint], metric: str) -> AtlasPoint:
    sign = 1.0 if DIRECTIONS[metric] == "lower" else -1.0
    return min(
        points,
        key=lambda point: (
            sign * point.metrics[metric],
            point.metrics["texture_texels"],
            -point.metrics["occupancy"],
            point.point_id,
        ),
    )


def equal_budget_rows(
    points: Sequence[AtlasPoint], budgets: dict[str, int]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    assets = sorted({point.asset_id for point in points})
    families = sorted({point.family for point in points})
    for asset_id in assets:
        budget = budgets[asset_id]
        for family in families:
            feasible = [
                point
                for point in points
                if point.asset_id == asset_id
                and point.family == family
                and point.metrics["texture_texels"] <= budget
            ]
            for metric in BUDGET_COMPARE_KEYS:
                if not feasible:
                    rows.append(
                        {
                            "asset_id": asset_id,
                            "budget_texels": budget,
                            "family": family,
                            "metric": metric,
                            "direction": DIRECTIONS[metric],
                            "status": "no_feasible_point",
                        }
                    )
                    continue
                selected = best_point(feasible, metric)
                rows.append(
                    {
                        "asset_id": asset_id,
                        "budget_texels": budget,
                        "family": family,
                        "metric": metric,
                        "direction": DIRECTIONS[metric],
                        "status": "ok",
                        "best_value": selected.metrics[metric],
                        "selected_texels": int(selected.metrics["texture_texels"]),
                        "selected_point_id": selected.point_id,
                    }
                )
    return rows


def _comparison(left: float, right: float, metric: str) -> int:
    """Return 1 when left wins, 0 on tie, and -1 when left loses."""
    tolerance = TOLERANCES[metric]
    delta = left - right
    if abs(delta) <= tolerance:
        return 0
    if DIRECTIONS[metric] == "lower":
        return 1 if delta < 0.0 else -1
    return 1 if delta > 0.0 else -1


def equal_budget_summary(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    baselines = sorted(
        {
            str(row["family"])
            for row in rows
            if row["family"] != "sharedatlas"
        }
    )
    metrics = sorted({str(row["metric"]) for row in rows})
    for baseline in baselines:
        for metric in metrics:
            ours_by_asset = {
                str(row["asset_id"]): row
                for row in rows
                if row["family"] == "sharedatlas"
                and row["metric"] == metric
                and row["status"] == "ok"
            }
            baseline_by_asset = {
                str(row["asset_id"]): row
                for row in rows
                if row["family"] == baseline
                and row["metric"] == metric
                and row["status"] == "ok"
            }
            paired_assets = sorted(ours_by_asset.keys() & baseline_by_asset.keys())
            comparisons = [
                _comparison(
                    float(ours_by_asset[asset]["best_value"]),
                    float(baseline_by_asset[asset]["best_value"]),
                    metric,
                )
                for asset in paired_assets
            ]
            result.append(
                {
                    "baseline_family": baseline,
                    "metric": metric,
                    "direction": DIRECTIONS[metric],
                    "paired_assets": len(paired_assets),
                    "sharedatlas_wins": comparisons.count(1),
                    "ties": comparisons.count(0),
                    "sharedatlas_losses": comparisons.count(-1),
                    "baseline_mean": (
                        sum(
                            float(baseline_by_asset[asset]["best_value"])
                            for asset in paired_assets
                        )
                        / len(paired_assets)
                        if paired_assets
                        else None
                    ),
                    "sharedatlas_mean": (
                        sum(
                            float(ours_by_asset[asset]["best_value"])
                            for asset in paired_assets
                        )
                        / len(paired_assets)
                        if paired_assets
                        else None
                    ),
                }
            )
    return result


def meets_quality(point: AtlasPoint, target: AtlasPoint) -> bool:
    return all(
        point.metrics[key] <= target.metrics[key] + TOLERANCES[key]
        for key in QUALITY_KEYS
    )


def equal_quality_rows(points: Sequence[AtlasPoint]) -> list[dict[str, Any]]:
    """Match frozen SharedAtlas points to every frozen external quality point."""
    rows: list[dict[str, Any]] = []
    external = [point for point in points if point.family != "sharedatlas"]
    for target in external:
        ours = [
            point
            for point in points
            if point.asset_id == target.asset_id
            and point.family == "sharedatlas"
            and meets_quality(point, target)
        ]
        if not ours:
            rows.append(
                {
                    "asset_id": target.asset_id,
                    "baseline_family": target.family,
                    "baseline_point_id": target.point_id,
                    "baseline_texels": int(target.metrics["texture_texels"]),
                    "status": "no_quality_match",
                }
            )
            continue
        selected = min(
            ours,
            key=lambda point: (
                point.metrics["texture_texels"],
                -point.metrics["occupancy"],
                point.metrics["linf_stretch"],
                point.point_id,
            ),
        )
        baseline_texels = int(target.metrics["texture_texels"])
        ours_texels = int(selected.metrics["texture_texels"])
        rows.append(
            {
                "asset_id": target.asset_id,
                "baseline_family": target.family,
                "baseline_point_id": target.point_id,
                "baseline_texels": baseline_texels,
                "input_texture_texels": target.input_texture_texels,
                "status": "ok",
                "sharedatlas_point_id": selected.point_id,
                "sharedatlas_texels": ours_texels,
                "texel_reduction": (baseline_texels - ours_texels)
                / baseline_texels,
                "sharedatlas_occupancy": selected.metrics["occupancy"],
                **{f"target_{key}": target.metrics[key] for key in QUALITY_KEYS},
                **{f"sharedatlas_{key}": selected.metrics[key] for key in QUALITY_KEYS},
                **{
                    f"target_{key}": target.metrics[key]
                    for key in ("occupancy", "runtime_seconds", "peak_memory_mb")
                },
                **{
                    f"sharedatlas_{key}": selected.metrics[key]
                    for key in ("occupancy", "runtime_seconds", "peak_memory_mb")
                },
            }
        )
    return rows


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty sequence")
    return sum(values) / len(values)


def _standard_row(
    dataset: str,
    method: str,
    points: Sequence[AtlasPoint],
) -> dict[str, Any]:
    return {
        "Dataset": dataset,
        "Method": method,
        "n": len(points),
        "L2": _mean([point.metrics["l2_stretch"] for point in points]),
        "Linf": _mean([point.metrics["linf_stretch"] for point in points]),
        "Texel ratio": _mean(
            [
                point.metrics["texture_texels"] / point.input_texture_texels
                for point in points
            ]
        ),
        "Mean texels": _mean(
            [point.metrics["texture_texels"] for point in points]
        ),
        "SAE": _mean([point.metrics["sae_rgb255"] for point in points]),
        "FLIP": _mean([point.metrics["flip_mean"] for point in points]),
        "Occupancy": _mean([point.metrics["occupancy"] for point in points]),
        "Runtime": _mean(
            [point.metrics["runtime_seconds"] for point in points]
        ),
        "Peak MB": _mean(
            [point.metrics["peak_memory_mb"] for point in points]
        ),
    }


def fixed_budget_standard_rows(
    points: Sequence[AtlasPoint], dataset: str
) -> list[dict[str, Any]]:
    """Report fixed-budget metrics on matched valid assets per baseline."""

    rows: list[dict[str, Any]] = []
    ours_by_asset = {
        point.asset_id: point
        for point in points
        if point.family == "sharedatlas" and point.is_primary
    }
    for family in ("chameleon", "fastatlas", "xatlas"):
        baseline_by_asset = {
            point.asset_id: point
            for point in points
            if point.family == family
        }
        paired_assets = sorted(ours_by_asset.keys() & baseline_by_asset.keys())
        if not paired_assets:
            continue
        baseline_label = FAMILY_LABELS[family]
        rows.append(
            _standard_row(
                dataset,
                baseline_label,
                [baseline_by_asset[asset] for asset in paired_assets],
            )
        )
        rows.append(
            _standard_row(
                dataset,
                f"SharedAtlas (matched to {baseline_label})",
                [ours_by_asset[asset] for asset in paired_assets],
            )
        )
    return rows


def fixed_budget_primary_pairs(
    points: Sequence[AtlasPoint],
) -> list[dict[str, Any]]:
    """Compare one preselected SharedAtlas atlas with each valid baseline atlas."""

    rows: list[dict[str, Any]] = []
    ours_by_asset = {
        point.asset_id: point
        for point in points
        if point.family == "sharedatlas" and point.is_primary
    }
    for family in ("chameleon", "fastatlas", "xatlas"):
        baseline_by_asset = {
            point.asset_id: point
            for point in points
            if point.family == family
        }
        for asset_id in sorted(ours_by_asset.keys() & baseline_by_asset.keys()):
            ours = ours_by_asset[asset_id]
            baseline = baseline_by_asset[asset_id]
            comparisons = {
                metric: _comparison(
                    ours.metrics[metric], baseline.metrics[metric], metric
                )
                for metric in (*QUALITY_KEYS, "occupancy")
            }
            row: dict[str, Any] = {
                "asset_id": asset_id,
                "asset_label": ours.asset_label,
                "baseline_family": family,
                "baseline_point_id": baseline.point_id,
                "sharedatlas_point_id": ours.point_id,
                "quality_no_worse": all(
                    comparisons[metric] >= 0 for metric in QUALITY_KEYS
                ),
                "occupancy_higher": comparisons["occupancy"] == 1,
                "all_required_metrics_pass": (
                    all(comparisons[metric] >= 0 for metric in QUALITY_KEYS)
                    and comparisons["occupancy"] == 1
                ),
            }
            for metric in (*QUALITY_KEYS, "occupancy", "texture_texels"):
                row[f"baseline_{metric}"] = baseline.metrics[metric]
                row[f"sharedatlas_{metric}"] = ours.metrics[metric]
            rows.append(row)
    return rows


def fixed_budget_primary_summary(
    rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for family in ("chameleon", "fastatlas", "xatlas"):
        family_rows = [row for row in rows if row["baseline_family"] == family]
        if not family_rows:
            continue
        result.append(
            {
                "baseline_family": family,
                "paired_assets": len(family_rows),
                "all_required_metrics_pass": sum(
                    bool(row["all_required_metrics_pass"])
                    for row in family_rows
                ),
                "failures": sum(
                    not bool(row["all_required_metrics_pass"])
                    for row in family_rows
                ),
            }
        )
    return result


def equal_quality_standard_rows(
    rows: Sequence[dict[str, Any]], dataset: str
) -> list[dict[str, Any]]:
    """Report each baseline and SharedAtlas on exactly the same matched rows."""
    output: list[dict[str, Any]] = []
    for family in ("chameleon", "fastatlas", "xatlas"):
        matched = [
            row
            for row in rows
            if row["baseline_family"] == family and row["status"] == "ok"
        ]
        if not matched:
            for method in (
                FAMILY_LABELS[family],
                f"SharedAtlas (matched to {FAMILY_LABELS[family]})",
            ):
                output.append(
                    {
                        "Dataset": dataset,
                        "Method": method,
                        "n": 0,
                        **{column: None for column in STANDARD_COLUMNS[3:]},
                    }
                )
            continue
        n = len(matched)
        input_texels = [float(row["input_texture_texels"]) for row in matched]
        baseline_texels = [float(row["baseline_texels"]) for row in matched]
        sharedatlas_texels = [float(row["sharedatlas_texels"]) for row in matched]

        def row_for(prefix: str, method: str, texels: Sequence[float]) -> dict[str, Any]:
            return {
                "Dataset": dataset,
                "Method": method,
                "n": n,
                "L2": _mean(
                    [float(row[f"{prefix}_l2_stretch"]) for row in matched]
                ),
                "Linf": _mean(
                    [float(row[f"{prefix}_linf_stretch"]) for row in matched]
                ),
                "Texel ratio": _mean(
                    [value / budget for value, budget in zip(texels, input_texels)]
                ),
                "Mean texels": _mean(list(texels)),
                "SAE": _mean(
                    [float(row[f"{prefix}_sae_rgb255"]) for row in matched]
                ),
                "FLIP": _mean(
                    [float(row[f"{prefix}_flip_mean"]) for row in matched]
                ),
                "Occupancy": _mean(
                    [float(row[f"{prefix}_occupancy"]) for row in matched]
                ),
                "Runtime": _mean(
                    [float(row[f"{prefix}_runtime_seconds"]) for row in matched]
                ),
                "Peak MB": _mean(
                    [float(row[f"{prefix}_peak_memory_mb"]) for row in matched]
                ),
            }

        baseline_label = FAMILY_LABELS[family]
        output.append(row_for("target", baseline_label, baseline_texels))
        output.append(
            row_for(
                "sharedatlas",
                f"SharedAtlas (matched to {baseline_label})",
                sharedatlas_texels,
            )
        )
    return output


def write_standard_markdown(
    path: Path,
    fixed_rows: Sequence[dict[str, Any]],
    quality_rows: Sequence[dict[str, Any]],
) -> None:
    def number(value: Any, pattern: str) -> str:
        return "N/A" if value is None else format(float(value), pattern)

    def bold_winners(
        rows: Sequence[dict[str, Any]], groups: Sequence[Sequence[int]]
    ) -> dict[tuple[int, str], bool]:
        directions = {
            "L2": "lower",
            "Linf": "lower",
            "Texel ratio": "lower",
            "Mean texels": "lower",
            "SAE": "lower",
            "FLIP": "lower",
            "Occupancy": "higher",
            "Runtime": "lower",
            "Peak MB": "lower",
        }
        winners: dict[tuple[int, str], bool] = {}
        for group in groups:
            for metric, direction in directions.items():
                valid = [
                    index for index in group if rows[index].get(metric) is not None
                ]
                if not valid:
                    continue
                values = [float(rows[index][metric]) for index in valid]
                best = min(values) if direction == "lower" else max(values)
                tolerance = 1e-12 * max(1.0, abs(best))
                for index in valid:
                    winners[index, metric] = (
                        abs(float(rows[index][metric]) - best) <= tolerance
                    )
        return winners

    def table(
        title: str,
        rows: Sequence[dict[str, Any]],
        groups: Sequence[Sequence[int]],
    ) -> list[str]:
        winners = bold_winners(rows, groups)

        def cell(index: int, metric: str, pattern: str) -> str:
            rendered = number(rows[index][metric], pattern)
            return f"**{rendered}**" if winners.get((index, metric)) else rendered

        result = [
            f"## {title}",
            "",
            "| Dataset | Method | n | $L^2$ | $L^\\infty$ | Texel ratio | Mean texels | SAE | FLIP | Occupancy | Runtime | Peak MB |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for index, row in enumerate(rows):
            result.append(
                f"| {row['Dataset']} | {row['Method']} | {row['n']} | "
                f"{cell(index, 'L2', '.4f')} | "
                f"{cell(index, 'Linf', '.4f')} | "
                f"{cell(index, 'Texel ratio', '.2%')} | "
                f"{cell(index, 'Mean texels', ',.0f')} | "
                f"{cell(index, 'SAE', '.4f')} | "
                f"{cell(index, 'FLIP', '.6f')} | "
                f"{cell(index, 'Occupancy', '.2%')} | "
                f"{cell(index, 'Runtime', '.2f')} | "
                f"{cell(index, 'Peak MB', '.2f')} |"
            )
        return result

    fixed_groups = [
        list(range(index, min(index + 2, len(fixed_rows))))
        for index in range(0, len(fixed_rows), 2)
    ]
    quality_groups = [
        list(range(index, min(index + 2, len(quality_rows))))
        for index in range(0, len(quality_rows), 2)
    ]

    lines = [
        "# Complex-10 standardized results",
        "",
        *table("Mode 2: equal texture budget", fixed_rows, fixed_groups),
        "",
        *table("Mode 3: equal quality", quality_rows, quality_groups),
        "",
        "For equal budget, `n` is the number of matched valid asset outputs; each baseline and its adjacent SharedAtlas row use exactly the same assets.",
        "For equal quality, `n` is the number of matched texture-size frontier targets; each baseline and its matched SharedAtlas row use exactly the same targets.",
        "An `n` of 0 means no valid four-metric quality match was found; `N/A` entries are not treated as measurements.",
        "Official TABI results are not shown because no executable official implementation or author-produced output is available in this experiment; the local proxy is not ranked as TABI.",
        "Bold indicates the best reported value within each matched baseline-SharedAtlas pair.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def equal_quality_summary(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for family in sorted({str(row["baseline_family"]) for row in rows}):
        family_rows = [row for row in rows if row["baseline_family"] == family]
        matched = [row for row in family_rows if row["status"] == "ok"]
        wins = sum(float(row["texel_reduction"]) > 0.0 for row in matched)
        ties = sum(abs(float(row["texel_reduction"])) <= 1e-15 for row in matched)
        losses = sum(float(row["texel_reduction"]) < 0.0 for row in matched)
        result.append(
            {
                "baseline_family": family,
                "targets": len(family_rows),
                "quality_matches": len(matched),
                "no_quality_match": len(family_rows) - len(matched),
                "texel_wins": wins,
                "texel_ties": ties,
                "texel_losses": losses,
                "mean_texel_reduction": (
                    sum(float(row["texel_reduction"]) for row in matched)
                    / len(matched)
                    if matched
                    else None
                ),
            }
        )
    return result


def _point_row(point: AtlasPoint, frontier: str) -> dict[str, Any]:
    return {
        "frontier": frontier,
        "asset_id": point.asset_id,
        "asset_label": point.asset_label,
        "family": point.family,
        "run_id": point.run_id,
        "protocol": point.protocol,
        "method_id": point.method_id,
        "method_label": point.method_label,
        "source": point.source,
        "input_identity": point.input_identity,
        "is_primary": point.is_primary,
        **point.metrics,
    }


def write_csv(
    path: Path,
    rows: Sequence[dict[str, Any]],
    fieldnames: Sequence[str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(fieldnames or sorted({key for row in rows for key in row}))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_figure(
    path: Path,
    budget_summary: Sequence[dict[str, Any]],
    quality_summary: Sequence[dict[str, Any]],
) -> None:
    """Render the two controlled comparisons without inventing a scalar score."""
    import matplotlib.pyplot as plt

    colors = {
        "wins": "#2e7d32",
        "ties": "#90a4ae",
        "losses": "#c62828",
        "unmatched": "#f9a825",
    }
    budget_rows = sorted(
        budget_summary,
        key=lambda row: (str(row["baseline_family"]), str(row["metric"])),
    )
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(15, max(5.5, 0.34 * len(budget_rows))),
        gridspec_kw={"width_ratios": (1.65, 1.0)},
    )

    labels = [
        f"{row['baseline_family']} / {row['metric']}" for row in budget_rows
    ]
    wins = [int(row["sharedatlas_wins"]) for row in budget_rows]
    ties = [int(row["ties"]) for row in budget_rows]
    losses = [int(row["sharedatlas_losses"]) for row in budget_rows]
    y = list(range(len(budget_rows)))
    axes[0].barh(y, wins, color=colors["wins"], label="SharedAtlas win")
    axes[0].barh(y, ties, left=wins, color=colors["ties"], label="tie")
    axes[0].barh(
        y,
        losses,
        left=[a + b for a, b in zip(wins, ties)],
        color=colors["losses"],
        label="SharedAtlas loss",
    )
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("paired Complex-10 assets")
    axes[0].set_title("Equal texture budget (1024²): pairwise W/T/L")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(axis="x", alpha=0.2)

    quality_rows = sorted(
        quality_summary, key=lambda row: str(row["baseline_family"])
    )
    labels = [str(row["baseline_family"]) for row in quality_rows]
    wins = [int(row["texel_wins"]) for row in quality_rows]
    ties = [int(row["texel_ties"]) for row in quality_rows]
    losses = [int(row["texel_losses"]) for row in quality_rows]
    unmatched = [int(row["no_quality_match"]) for row in quality_rows]
    y = list(range(len(quality_rows)))
    axes[1].barh(y, wins, color=colors["wins"], label="fewer texels")
    axes[1].barh(y, ties, left=wins, color=colors["ties"], label="same texels")
    axes[1].barh(
        y,
        losses,
        left=[a + b for a, b in zip(wins, ties)],
        color=colors["losses"],
        label="more texels",
    )
    axes[1].barh(
        y,
        unmatched,
        left=[a + b + c for a, b, c in zip(wins, ties, losses)],
        color=colors["unmatched"],
        label="no quality match",
    )
    axes[1].set_yticks(y, labels)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("frozen baseline frontier targets")
    axes[1].set_title("Equal quality: texel result after 4-metric matching")
    axes[1].legend(loc="lower right", fontsize=8)
    axes[1].grid(axis="x", alpha=0.2)
    for index, row in enumerate(quality_rows):
        reduction = row.get("mean_texel_reduction")
        if reduction is not None:
            total = wins[index] + ties[index] + losses[index] + unmatched[index]
            axes[1].text(
                total + 0.15,
                index,
                f"mean matched reduction {100.0 * float(reduction):+.1f}%",
                va="center",
                fontsize=8,
            )

    figure.suptitle(
        "SharedAtlas independent Complex-10 comparison\n"
        "No external baseline metric is used during SharedAtlas candidate selection",
        fontsize=12,
    )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def parse_input(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--input expects RUN_ID=dataset_results.json")
    run_id, path = value.split("=", 1)
    source = Path(path)
    if not run_id or not source.is_file():
        raise argparse.ArgumentTypeError(f"invalid Pareto input: {value}")
    return run_id, source


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", type=parse_input, required=True)
    parser.add_argument(
        "--budget-run",
        help=(
            "Run ID containing the fixed-budget outputs. Equal-budget rows "
            "are computed only from this run, so different operating points "
            "cannot be mixed into a synthetic per-metric atlas."
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-label", default="Complex-10")
    parser.add_argument(
        "--texture-primary-reuse",
        help=(
            "Predeclared texture-size primary for assets where this method "
            "exists (normally assets with repeat groups)."
        ),
    )
    parser.add_argument(
        "--texture-primary-control",
        help=(
            "Predeclared texture-size primary when the reuse method is absent."
        ),
    )
    parser.add_argument(
        "--use-all-independent-sharedatlas-points-for-quality",
        action="store_true",
        help=(
            "Match external quality points against the complete already-frozen "
            "independent SharedAtlas frontier. This changes only post-hoc "
            "comparison; it never generates or repairs a candidate."
        ),
    )
    args = parser.parse_args()

    points, exclusions = load_points(
        args.input,
        texture_primary_reuse=args.texture_primary_reuse,
        texture_primary_control=args.texture_primary_control,
    )
    if not points:
        parser.error("no valid independent Pareto points were found")
    core_front = build_frontiers(points, CORE_KEYS)
    full_front = build_frontiers(points, FULL_KEYS)
    comparison_points = (
        list(points)
        if args.use_all_independent_sharedatlas_points_for_quality
        else [
            point
            for point in points
            if point.family != "sharedatlas" or point.is_primary
        ]
    )
    quality_comparison_points = [
        point for point in comparison_points if point.protocol == "texture-size"
    ]
    quality_comparison_core_front = build_frontiers(
        quality_comparison_points, CORE_KEYS
    )
    budgets: dict[str, int] = {}
    for point in points:
        budgets[point.asset_id] = max(
            budgets.get(point.asset_id, 0), point.input_texture_texels
        )
    if any(value <= 0 for value in budgets.values()):
        parser.error("every asset needs a positive input_texture_texels budget")

    budget_source = (
        [point for point in comparison_points if point.run_id == args.budget_run]
        if args.budget_run
        else [
            point
            for point in comparison_points
            if point.protocol != "texture-size"
        ]
    )
    if not budget_source:
        parser.error("the selected fixed-budget run contains no valid points")
    budget_front = build_frontiers(budget_source, CORE_KEYS)
    budget_rows = equal_budget_rows(budget_front, budgets)
    budget_summary = equal_budget_summary(budget_rows)
    # Equal quality is a texture-size comparison. Fixed-budget atlases are
    # deliberately excluded from both the targets and candidate matches.
    quality_rows = equal_quality_rows(quality_comparison_core_front)
    quality_summary = equal_quality_summary(quality_rows)
    fixed_standard_rows = fixed_budget_standard_rows(
        budget_source, args.dataset_label
    )
    fixed_primary_pairs = fixed_budget_primary_pairs(budget_source)
    fixed_primary_summary = fixed_budget_primary_summary(fixed_primary_pairs)
    quality_standard_rows = equal_quality_standard_rows(
        quality_rows, args.dataset_label
    )

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.output / "pareto_points.csv",
        [
            *(_point_row(point, "quality_storage") for point in core_front),
            *(_point_row(point, "full_with_performance") for point in full_front),
        ],
    )
    write_csv(
        args.output / "all_independent_points.csv",
        [_point_row(point, "frozen_candidate") for point in points],
    )
    write_csv(args.output / "equal_budget.csv", budget_rows)
    write_csv(args.output / "equal_budget_summary.csv", budget_summary)
    write_csv(
        args.output / "equal_budget_primary_pairs.csv", fixed_primary_pairs
    )
    write_csv(
        args.output / "equal_budget_primary_summary.csv", fixed_primary_summary
    )
    write_csv(args.output / "equal_quality.csv", quality_rows)
    write_csv(args.output / "equal_quality_summary.csv", quality_summary)
    write_csv(
        args.output / "equal_texture_budget_table.csv",
        fixed_standard_rows,
        STANDARD_COLUMNS,
    )
    write_csv(
        args.output / "equal_quality_table.csv",
        quality_standard_rows,
        STANDARD_COLUMNS,
    )
    write_standard_markdown(
        args.output / "STANDARD_TABLES.md",
        fixed_standard_rows,
        quality_standard_rows,
    )
    write_csv(args.output / "excluded_points.csv", exclusions)

    report = {
        "schema_version": 1,
        "selection_policy": (
            "Each method family is Pareto-pruned independently. External "
            "outputs are consulted only after all candidate points are frozen."
        ),
        "inputs": [
            {"run_id": run_id, "path": str(path.resolve())}
            for run_id, path in args.input
        ],
        "fixed_budget_run": args.budget_run,
        "texture_primary_reuse": args.texture_primary_reuse,
        "texture_primary_control": args.texture_primary_control,
        "quality_uses_complete_frozen_sharedatlas_frontier": (
            args.use_all_independent_sharedatlas_points_for_quality
        ),
        "standard_result_columns": list(STANDARD_COLUMNS),
        "standard_result_tables": {
            "equal_texture_budget": "equal_texture_budget_table.csv",
            "equal_quality": "equal_quality_table.csv",
        },
        "directions": DIRECTIONS,
        "tolerances": TOLERANCES,
        "candidate_points": len(points),
        "controlled_comparison_points": len(comparison_points),
        "quality_storage_frontier_points": len(core_front),
        "full_frontier_points": len(full_front),
        "excluded_points": len(exclusions),
        "equal_quality_summary": quality_summary,
        "equal_budget_primary_summary": fixed_primary_summary,
    }
    (args.output / "pareto_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
