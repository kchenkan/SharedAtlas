"""Requirement-level completion audit for the baseline-independent Complex-10 goal."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
from typing import Any

from sharedatlas.pareto_analysis import QUALITY_KEYS, TOLERANCES
from sharedatlas.standalone_analysis import audit_standalone
from tools.register_standalone_candidate import balanced_fixed_score


BASELINES = (
    "chameleon_reference",
    "fastatlas_official_shader_port",
    "xatlas_official",
)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def method_by_id(asset: dict[str, Any], method_id: str) -> dict[str, Any] | None:
    return next(
        (method for method in asset.get("methods", []) if method.get("id") == method_id),
        None,
    )


def no_worse(ours: float, baseline: float, metric: str) -> bool:
    return ours <= baseline + TOLERANCES[metric]


def validate_uv(
    *,
    executable: Path,
    repository: Path,
    mesh: Path,
    uv: Path,
    gutter: int,
    diagnostic: Path,
) -> dict[str, Any]:
    completed = subprocess.run(
        [
            str(executable),
            "--mesh",
            str(mesh),
            "--gutter",
            str(gutter),
            "--validate-packed-uv",
            str(uv),
            "--diagnostic-output",
            str(diagnostic),
        ],
        cwd=repository,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if not diagnostic.is_file():
        return {
            "valid": False,
            "failure": completed.stderr or "validator produced no diagnostic",
        }
    result = load_json(diagnostic)
    result["returncode"] = completed.returncode
    return result


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--external-fixed", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-assets", type=int, default=10)
    parser.add_argument(
        "--executable",
        type=Path,
        default=repository / "build_fill" / "sharedatlas_eval.exe",
    )
    args = parser.parse_args()

    fixed_path = args.fixed.resolve()
    compact_path = args.compact.resolve()
    external_fixed_path = args.external_fixed.resolve()
    report_root = args.report.resolve()
    output_root = args.output.resolve()
    executable = args.executable.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    diagnostic_root = output_root / "validity"
    diagnostic_root.mkdir(parents=True, exist_ok=True)

    fixed = load_json(fixed_path)
    compact = load_json(compact_path)
    external_fixed = load_json(external_fixed_path)
    fixed_assets = {str(asset["id"]): asset for asset in fixed.get("assets", [])}
    compact_assets = {str(asset["id"]): asset for asset in compact.get("assets", [])}
    external_assets = {
        str(asset["id"]): asset for asset in external_fixed.get("assets", [])
    }
    errors: list[str] = []
    checks: dict[str, Any] = {}

    if len(fixed_assets) != args.expected_assets or len(compact_assets) != args.expected_assets:
        errors.append(
            f"expected {args.expected_assets} assets, found fixed={len(fixed_assets)} "
            f"compact={len(compact_assets)}"
        )
    if fixed_assets.keys() != compact_assets.keys():
        errors.append("fixed and compact asset identities differ")

    provenance_errors = [
        *(f"fixed: {error}" for error in audit_standalone(fixed)),
        *(f"compact: {error}" for error in audit_standalone(compact)),
    ]
    errors.extend(provenance_errors)
    checks["baseline_independent_provenance"] = {
        "passed": not provenance_errors,
        "errors": provenance_errors,
    }

    fixed_pairs: list[dict[str, Any]] = []
    fixed_primary_methods: dict[tuple[str, str], dict[str, Any]] = {}
    balanced_selection_errors: list[str] = []
    for asset_id, external_asset in external_assets.items():
        own_asset = fixed_assets.get(asset_id)
        if own_asset is None:
            continue
        primary_id = str(own_asset.get("primary_sharedatlas_method_id", ""))
        ours = method_by_id(own_asset, primary_id)
        if ours is None or ours.get("status") != "ok":
            errors.append(f"{asset_id}: missing successful fixed primary {primary_id}")
            continue
        fixed_primary_methods[(asset_id, primary_id)] = ours
        budget = int(own_asset.get("input_texture_texels", 0))
        selectable = [
            method
            for method in own_asset.get("methods", [])
            if method.get("status") == "ok"
            and method.get("standalone_no_external_oracle") is True
            and int(method.get("texture_texels", budget + 1)) <= budget
        ]
        balanced_primary = min(
            selectable,
            key=lambda method: (
                balanced_fixed_score(method, ours),
                int(method["texture_texels"]),
                str(method["id"]),
            ),
        ) if selectable else None
        if balanced_primary is None or balanced_primary.get("id") != primary_id:
            balanced_selection_errors.append(
                f"{asset_id}: stored primary is not the balanced fixed-budget optimum"
            )
        if int(ours["texture_texels"]) > budget:
            errors.append(f"{asset_id}: fixed primary exceeds the texture budget")
        for baseline_id in BASELINES:
            baseline = method_by_id(external_asset, baseline_id)
            if baseline is None or baseline.get("status") != "ok":
                continue
            metric_pass = {
                metric: no_worse(
                    float(ours[metric]), float(baseline[metric]), metric
                )
                for metric in QUALITY_KEYS
            }
            occupancy_pass = (
                float(ours["occupancy"])
                > float(baseline["occupancy"]) + TOLERANCES["occupancy"]
            )
            passed = all(metric_pass.values()) and occupancy_pass
            row = {
                "asset_id": asset_id,
                "baseline": baseline_id,
                "sharedatlas_method": primary_id,
                **{f"pass_{metric}": value for metric, value in metric_pass.items()},
                "pass_occupancy": occupancy_pass,
                "passed": passed,
            }
            fixed_pairs.append(row)
            if not passed:
                errors.append(
                    f"{asset_id}: fixed primary does not satisfy every requirement "
                    f"against {baseline_id}"
                )
    fixed_family_counts = {
        baseline: sum(row["baseline"] == baseline for row in fixed_pairs)
        for baseline in BASELINES
    }
    if any(count == 0 for count in fixed_family_counts.values()):
        errors.append("one or more fixed-budget baseline families have no valid pair")
    errors.extend(balanced_selection_errors)
    checks["baseline_independent_fixed_selection"] = {
        "passed": not balanced_selection_errors and len(fixed_primary_methods) == len(fixed_assets),
        "selected_assets": len(fixed_primary_methods),
        "errors": balanced_selection_errors,
    }
    checks["fixed_budget_primary_pairs"] = {
        "passed": bool(fixed_pairs) and all(row["passed"] for row in fixed_pairs),
        "valid_pairs": len(fixed_pairs),
        "family_counts": fixed_family_counts,
        "rows": fixed_pairs,
    }

    quality_rows = load_csv(report_root / "equal_quality.csv")
    quality_failures: list[str] = []
    selected_quality_methods: dict[tuple[str, str], dict[str, Any]] = {}
    for row in quality_rows:
        asset_id = row["asset_id"]
        family = row["baseline_family"]
        if row.get("status") != "ok":
            quality_failures.append(f"{asset_id}/{family}: no equal-quality match")
            continue
        if float(row["sharedatlas_texels"]) >= float(row["baseline_texels"]):
            quality_failures.append(f"{asset_id}/{family}: output texels are not lower")
        for metric in QUALITY_KEYS:
            report_key = {
                "l2_stretch": "l2_stretch",
                "linf_stretch": "linf_stretch",
                "sae_rgb255": "sae_rgb255",
                "flip_mean": "flip_mean",
            }[metric]
            if not no_worse(
                float(row[f"sharedatlas_{report_key}"]),
                float(row[f"target_{report_key}"]),
                metric,
            ):
                quality_failures.append(
                    f"{asset_id}/{family}: {metric} exceeds target"
                )
        point_id = row["sharedatlas_point_id"]
        run_id, method_id = point_id.split(":", 1)
        if run_id != "standalone_frontier":
            quality_failures.append(
                f"{asset_id}/{family}: selected point is not from standalone frontier"
            )
            continue
        asset = compact_assets.get(asset_id)
        method = method_by_id(asset, method_id) if asset is not None else None
        if method is None or method.get("status") != "ok":
            quality_failures.append(
                f"{asset_id}/{family}: selected standalone method is missing"
            )
            continue
        for metric, row_key in (
            ("l2_stretch", "sharedatlas_l2_stretch"),
            ("linf_stretch", "sharedatlas_linf_stretch"),
            ("sae_rgb255", "sharedatlas_sae_rgb255"),
            ("flip_mean", "sharedatlas_flip_mean"),
            ("texture_texels", "sharedatlas_texels"),
        ):
            if not math.isclose(
                float(method[metric]),
                float(row[row_key]),
                rel_tol=0.0,
                abs_tol=max(TOLERANCES.get(metric, 0.0), 1e-12),
            ):
                quality_failures.append(
                    f"{asset_id}/{family}: reported {metric} differs from artifact"
                )
        selected_quality_methods[(asset_id, method_id)] = method
    errors.extend(quality_failures)
    quality_family_counts = {
        family: sum(
            row["baseline_family"] == family and row.get("status") == "ok"
            for row in quality_rows
        )
        for family in ("chameleon", "fastatlas", "xatlas")
    }
    if any(count == 0 for count in quality_family_counts.values()):
        errors.append("one or more equal-quality baseline families have no match")
    checks["equal_quality"] = {
        "passed": not quality_failures and bool(quality_rows),
        "matched_targets": sum(row.get("status") == "ok" for row in quality_rows),
        "family_counts": quality_family_counts,
        "errors": quality_failures,
    }

    validation_records: list[dict[str, Any]] = []
    validation_targets: dict[tuple[str, str, str], tuple[dict[str, Any], Path]] = {}
    for (asset_id, method_id), method in fixed_primary_methods.items():
        validation_targets[("fixed", asset_id, method_id)] = (
            fixed_assets[asset_id],
            fixed_path.parent / "assets" / asset_id / method_id / "uv.json",
        )
    for (asset_id, method_id), method in selected_quality_methods.items():
        validation_targets[("quality", asset_id, method_id)] = (
            compact_assets[asset_id],
            compact_path.parent / "assets" / asset_id / method_id / "uv.json",
        )
    gutter = int(compact.get("experiment", {}).get("gutter_px", 4))
    for (mode, asset_id, method_id), (asset, uv) in validation_targets.items():
        token = hashlib.sha256(f"{mode}:{asset_id}:{method_id}".encode()).hexdigest()[:16]
        diagnostic = diagnostic_root / f"{token}.json"
        if not uv.is_file():
            errors.append(f"{mode}/{asset_id}/{method_id}: UV artifact is missing")
            validation_records.append(
                {"mode": mode, "asset_id": asset_id, "method_id": method_id, "valid": False}
            )
            continue
        result = validate_uv(
            executable=executable,
            repository=repository,
            mesh=Path(asset["mesh"]).resolve(),
            uv=uv,
            gutter=gutter,
            diagnostic=diagnostic,
        )
        valid = result.get("valid") is True
        validation_records.append(
            {
                "mode": mode,
                "asset_id": asset_id,
                "method_id": method_id,
                "valid": valid,
                "minimum_gutter_px": result.get("minimum_gutter_px"),
                "diagnostic": str(diagnostic),
            }
        )
        if not valid:
            errors.append(f"{mode}/{asset_id}/{method_id}: independent validity failed")
    checks["independent_atlas_validity"] = {
        "passed": bool(validation_records) and all(
            record["valid"] for record in validation_records
        ),
        "unique_atlases": len(validation_records),
        "rows": validation_records,
    }

    standard_rows = [
        *load_csv(report_root / "equal_texture_budget_table.csv"),
        *load_csv(report_root / "equal_quality_table.csv"),
    ]
    performance_errors: list[str] = []
    for row in standard_rows:
        for field in ("Runtime", "Peak MB"):
            value = row.get(field)
            if value in (None, "") or not math.isfinite(float(value)):
                performance_errors.append(f"{row.get('Method')}: missing {field}")
    errors.extend(performance_errors)
    checks["runtime_and_memory_reported"] = {
        "passed": not performance_errors and bool(standard_rows),
        "rows": len(standard_rows),
        "errors": performance_errors,
    }

    passed = not errors and all(check["passed"] for check in checks.values())
    result = {
        "schema_version": 1,
        "objective": (
            "baseline-independent Complex-10 fixed-budget and equal-quality target"
        ),
        "passed": passed,
        "asset_count": len(fixed_assets),
        "checks": checks,
        "errors": errors,
    }
    (output_root / "completion_audit.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    markdown = [
        "# Complex-10 goal completion audit",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**.",
        "",
        f"- Assets: {len(fixed_assets)}",
        f"- Fixed-budget valid primary pairs: {len(fixed_pairs)}",
        f"- Equal-quality matched targets: {checks['equal_quality']['matched_targets']}",
        f"- Independently revalidated SharedAtlas atlases: {len(validation_records)}",
        f"- Standalone provenance: {'PASS' if not provenance_errors else 'FAIL'}",
        f"- Runtime and peak memory fields: {'PASS' if not performance_errors else 'FAIL'}",
    ]
    if errors:
        markdown.extend(["", "## Errors", "", *[f"- {error}" for error in errors]])
    (output_root / "COMPLETION_AUDIT.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8"
    )
    print(json.dumps({"passed": passed, "errors": errors, "checks": checks}, indent=2))
    if not passed:
        raise RuntimeError("Complex-10 goal completion audit failed")


if __name__ == "__main__":
    main()
