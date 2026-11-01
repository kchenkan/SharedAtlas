"""Post-hoc two-mode comparison of frozen standalone SharedAtlas results.

External results are read only after SharedAtlas candidate generation and
selection. Fixed-budget rows are reconstructed from the two original
standalone packing outputs so later texture-size refinements cannot leak into
the controlled comparison.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean
from typing import Any


BASELINES = (
    ("chameleon_reference", "Chameleon paper CPU port"),
    ("fastatlas_official_shader_port", "FastAtlas shader CPU port"),
    ("xatlas_official", "xatlas official library"),
)
FIXED_STANDALONE_METHODS = (
    "sharedatlas_standalone_integer",
    "sharedatlas_standalone_integer_free",
)
METRICS = (
    ("l2_stretch", "L2", "lower"),
    ("linf_stretch", "Linf", "lower"),
    ("texture_texel_ratio", "Texel ratio", "lower"),
    ("texture_texels", "Mean texels", "lower"),
    ("sae_rgb255", "SAE", "lower"),
    ("flip_mean", "FLIP", "lower"),
    ("occupancy", "Occupancy", "higher"),
    ("runtime_seconds", "Runtime", "lower"),
    ("peak_memory_mb", "Peak MB", "lower"),
)
TOLERANCES = {
    "l2_stretch": 5e-5,
    "linf_stretch": 5e-5,
    "texture_texel_ratio": 1e-12,
    "texture_texels": 1e-12,
    "sae_rgb255": 1e-6,
    "flip_mean": 5e-7,
    "occupancy": 1e-12,
    "runtime_seconds": 1e-12,
    "peak_memory_mb": 1e-12,
}


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def baseline_row(asset: dict[str, Any], method_id: str) -> dict[str, Any] | None:
    for method in asset.get("methods", []):
        if method.get("id") == method_id and method.get("status") == "ok":
            return method
    return None


def fixed_standalone_row(asset: dict[str, Any]) -> dict[str, Any] | None:
    """Apply the predeclared fixed-budget rule to only the original outputs."""

    candidates = [
        method
        for method in asset.get("methods", [])
        if method.get("id") in FIXED_STANDALONE_METHODS
        and method.get("status") == "ok"
        and method.get("standalone_no_external_oracle") is True
        and all(key in method for key, _, _ in METRICS)
    ]
    if not candidates:
        return None

    # This is exactly the paper-max-quality rule in
    # run_sota_dataset.standalone_primary_method_id. It is independent of all
    # compared methods and fixed before this post-hoc report is generated.
    selected = min(
        candidates,
        key=lambda method: (
            max(1.0, float(method["linf_stretch"])),
            max(1.0, float(method["l2_stretch"])),
            float(method["sae_rgb255"]),
            float(method["flip_mean"]),
            -float(method["occupancy"]),
            str(method["id"]),
        ),
    )
    result = dict(selected)
    # The standalone method evaluates both declared rotation families. Report
    # their total runtime and maximum simultaneous working set.
    result["runtime_seconds"] = sum(
        float(method["runtime_seconds"]) for method in candidates
    )
    result["peak_memory_mb"] = max(
        float(method["peak_memory_mb"]) for method in candidates
    )
    result["selected_method_id"] = selected["id"]
    result["source_obj_sha256"] = asset.get("common_input", {}).get(
        "source_obj_sha256"
    )
    result["asset_id"] = asset["id"]
    return result


def load_standalone_rows(
    standalone_root: Path, dataset_id: str, mode: str
) -> list[dict[str, Any]]:
    if mode == "texture-size":
        report_path = (
            standalone_root / dataset_id / "report" / "standalone_results.json"
        )
        report = load_json(report_path)
        if not report.get("audit_passed"):
            raise ValueError(
                f"{dataset_id}/{mode}: standalone provenance audit did not pass"
            )
        return [
            asset for asset in report["assets"] if asset.get("status") == "ok"
        ]

    fixed_path = standalone_root / dataset_id / "fixed_1024" / "dataset_results.json"
    fixed = load_json(fixed_path)
    experiment = fixed.get("experiment", {})
    if experiment.get("standalone_no_external_oracles") is not True:
        raise ValueError(f"{dataset_id}/{mode}: fixed run is not standalone")
    rows: list[dict[str, Any]] = []
    for asset in fixed.get("assets", []):
        if asset.get("input_validity", {}).get("valid") is not True:
            continue
        row = fixed_standalone_row(asset)
        if row is not None:
            rows.append(row)
    return rows


def ours_asset_id(row: dict[str, Any]) -> str:
    return str(row.get("asset_id", row.get("id")))


def ours_source_hash(row: dict[str, Any]) -> str | None:
    return row.get("source_obj_sha256")


def aggregate(label: str, method_id: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "method_id": method_id,
        "method": label,
        "n": len(rows),
    }
    for key, _, _ in METRICS:
        result[key] = fmean(float(row[key]) for row in rows)
    result["summed_texels"] = sum(int(row["texture_texels"]) for row in rows)
    return result


def paired_counts(
    ours: list[dict[str, Any]], baseline: list[dict[str, Any]], key: str, direction: str
) -> dict[str, int]:
    wins = ties = losses = 0
    tolerance = TOLERANCES[key]
    for ours_row, baseline_row_ in zip(ours, baseline, strict=True):
        delta = float(ours_row[key]) - float(baseline_row_[key])
        if abs(delta) <= tolerance:
            ties += 1
        elif (direction == "lower" and delta < 0) or (
            direction == "higher" and delta > 0
        ):
            wins += 1
        else:
            losses += 1
    return {"wins": wins, "ties": ties, "losses": losses}


def fmt(key: str, value: float) -> str:
    if key in {"texture_texel_ratio", "occupancy"}:
        return f"{100.0 * value:.2f}%"
    if key == "texture_texels":
        return f"{value:.0f}"
    if key == "flip_mean":
        return f"{value:.6f}"
    if key in {"runtime_seconds", "peak_memory_mb"}:
        return f"{value:.2f}"
    return f"{value:.4f}"


def is_best(rows: list[dict[str, Any]], row: dict[str, Any], key: str, direction: str) -> bool:
    values = [float(candidate[key]) for candidate in rows]
    target = min(values) if direction == "lower" else max(values)
    return abs(float(row[key]) - target) <= TOLERANCES[key]


def compare_dataset_mode(
    *,
    standalone_root: Path,
    baseline_root: Path,
    dataset_id: str,
    dataset_label: str,
    mode: str,
    baseline_run: str,
) -> dict[str, Any]:
    ours = load_standalone_rows(standalone_root, dataset_id, mode)
    baseline_path = baseline_root / dataset_id / baseline_run / "dataset_results.json"
    baseline = load_json(baseline_path)
    baseline_assets = {asset["id"]: asset for asset in baseline["assets"]}

    asset_ids = [ours_asset_id(asset) for asset in ours]
    if len(asset_ids) != len(set(asset_ids)):
        raise ValueError(f"{dataset_id}/{mode}: duplicate standalone asset id")

    paired_ours: list[dict[str, Any]] = []
    paired_baselines: dict[str, list[dict[str, Any]]] = {
        method_id: [] for method_id, _ in BASELINES
    }
    excluded: list[dict[str, Any]] = []
    hash_matches = 0
    for ours_asset in ours:
        asset_id = ours_asset_id(ours_asset)
        if asset_id not in baseline_assets:
            excluded.append({"asset_id": asset_id, "reason": "missing baseline asset"})
            continue
        baseline_asset = baseline_assets[asset_id]
        source_hash = baseline_asset.get("common_input", {}).get("native_obj_sha256")
        if source_hash != ours_source_hash(ours_asset):
            raise ValueError(f"{dataset_id}/{mode}/{asset_id}: source OBJ hash mismatch")
        hash_matches += 1
        rows = {
            method_id: baseline_row(baseline_asset, method_id)
            for method_id, _ in BASELINES
        }
        missing = [method_id for method_id, row in rows.items() if row is None]
        if missing:
            excluded.append(
                {
                    "asset_id": asset_id,
                    "reason": "missing valid compared method output",
                    "missing_method_ids": missing,
                }
            )
            continue
        paired_ours.append(ours_asset)
        for method_id, _ in BASELINES:
            paired_baselines[method_id].append(rows[method_id])

    if not paired_ours:
        raise ValueError(f"{dataset_id}/{mode}: common-valid subset is empty")

    method_rows = [
        aggregate("SharedAtlas standalone", "sharedatlas_standalone", paired_ours)
    ]
    for method_id, label in BASELINES:
        method_rows.append(aggregate(label, method_id, paired_baselines[method_id]))

    comparisons = {
        method_id: {
            key: paired_counts(paired_ours, paired_baselines[method_id], key, direction)
            for key, _, direction in METRICS
        }
        for method_id, _ in BASELINES
    }
    return {
        "mode": mode,
        "dataset_id": dataset_id,
        "dataset": dataset_label,
        "source_valid_n": len(ours),
        "n": len(paired_ours),
        "excluded_n": len(excluded),
        "excluded": excluded,
        "source_obj_hash_matches": hash_matches,
        "methods": method_rows,
        "ours_paired_wins_ties_losses": comparisons,
        "baseline_run": baseline_run,
    }


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--standalone-root",
        type=Path,
        default=repository / "build" / "experiments" / "standalone_corpora_v1",
    )
    parser.add_argument(
        "--baseline-root",
        type=Path,
        default=repository / "build" / "experiments" / "paper_corpora",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            repository
            / "build"
            / "experiments"
            / "standalone_corpora_v1"
            / "posthoc_comparison"
        ),
    )
    args = parser.parse_args()

    datasets = (
        ("boxcutter67", "BoxCutter-67"),
        ("sketchfab64", "Sketchfab-64"),
    )
    modes = (
        ("fixed-budget", "fixed-budget-final-v8"),
        ("texture-size", "texture-size-final-v10"),
    )
    result: dict[str, Any] = {
        "comparison_type": "posthoc_only_after_standalone_selection",
        "tabi": "unavailable: official source is not published; no proxy reported",
        "fixed_budget_selection": {
            "candidate_ids": list(FIXED_STANDALONE_METHODS),
            "policy": "predeclared standalone lexicographic quality rule",
            "external_baseline_inputs": [],
        },
        "modes": [],
    }
    csv_rows: list[dict[str, Any]] = []
    for mode, baseline_run in modes:
        mode_result: dict[str, Any] = {"mode": mode, "datasets": []}
        for dataset_id, dataset_label in datasets:
            dataset_result = compare_dataset_mode(
                standalone_root=args.standalone_root.resolve(),
                baseline_root=args.baseline_root.resolve(),
                dataset_id=dataset_id,
                dataset_label=dataset_label,
                mode=mode,
                baseline_run=baseline_run,
            )
            mode_result["datasets"].append(dataset_result)
            for row in dataset_result["methods"]:
                csv_rows.append({"mode": mode, "dataset": dataset_label, **row})
        result["modes"].append(mode_result)

    args.output.mkdir(parents=True, exist_ok=True)
    json_path = args.output / "comparison.json"
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    csv_path = args.output / "comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    lines = [
        "# Frozen standalone SharedAtlas: two-mode post-hoc comparison",
        "",
        "Baseline artifacts were read only after standalone candidate selection. "
        "They supplied no constraints, pivots, candidates, or tie-breaks.",
        "",
        "TABI is not included because an official implementation is unavailable; "
        "no local proxy is presented as an official TABI result.",
    ]
    for mode_result in result["modes"]:
        title = (
            "Fixed-budget packing"
            if mode_result["mode"] == "fixed-budget"
            else "Texture-size reduction"
        )
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| Dataset | Method | n | L2 | Linf | Texel ratio | Mean texels | SAE | FLIP | Occupancy | Runtime | Peak MB |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for dataset_result in mode_result["datasets"]:
            rows = dataset_result["methods"]
            for row in rows:
                values = []
                for key, _, direction in METRICS:
                    value = fmt(key, float(row[key]))
                    if is_best(rows, row, key, direction):
                        value = f"**{value}**"
                    values.append(value)
                lines.append(
                    f"| {dataset_result['dataset']} | {row['method']} | {row['n']} | "
                    + " | ".join(values)
                    + " |"
                )

    lines.extend(
        [
            "",
            "All means are arithmetic per-asset means on each mode's common-valid "
            "paired subset. An asset is included only when SharedAtlas and every "
            "reported baseline have a valid result for the identical source OBJ.",
            "",
            "Fixed-budget SharedAtlas selects only between its original integer and "
            "free-rotation outputs with the predeclared standalone quality rule; "
            "runtime is their summed search cost and peak MB is their maximum. "
            "Texture-size SharedAtlas runtime is the complete frozen candidate "
            "portfolio cost.",
        ]
    )
    for mode_result in result["modes"]:
        for dataset_result in mode_result["datasets"]:
            excluded_ids = ", ".join(
                str(item["asset_id"]) for item in dataset_result["excluded"]
            ) or "none"
            lines.append(
                f"- {mode_result['mode']} / {dataset_result['dataset']}: "
                f"source-valid {dataset_result['source_valid_n']}, common-valid "
                f"{dataset_result['n']}, excluded {dataset_result['excluded_n']} "
                f"({excluded_ids})."
            )
    report_path = args.output / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {json_path}")
    print(f"wrote {csv_path}")
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
