"""Topology-aware clearance/density refinement with no external baseline input."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

from sharedatlas.run_sota_dataset import load_json, method_result, sha256
from tools.register_standalone_candidate import (
    balanced_fixed_score,
    quality_passes,
    successful,
)


def merge_method(methods: list[dict[str, Any]], candidate: dict[str, Any]) -> None:
    for index, method in enumerate(methods):
        if method.get("id") == candidate.get("id"):
            methods[index] = candidate
            return
    methods.append(candidate)


def scale_token(scale: float) -> str:
    return f"{scale:.6f}".replace(".", "d")


def topology_specs(
    compact_asset: dict[str, Any], repeat_manifest: Path | None
) -> list[tuple[str, bool, str | None]]:
    result: list[tuple[str, bool, str | None]] = [("unique", False, None)]
    if repeat_manifest is None:
        return result
    repeat_groups = load_json(repeat_manifest).get("repeat_groups", [])
    if not repeat_groups:
        return result
    has_reuse = any(
        successful(method)
        and (
            "_reuse" in str(method.get("id", ""))
            or int(method.get("stored_charts", 0) or 0)
            < int(method.get("physical_charts", 0) or 0)
        )
        for method in compact_asset.get("methods", [])
    )
    if has_reuse:
        result.append(("reuse", True, None))
    merge_template = next(
        (
            method
            for method in compact_asset.get("methods", [])
            if method.get("merge_orbits")
            and "reuse_merge" in str(method.get("id", ""))
        ),
        None,
    )
    if merge_template is not None:
        result.append(("reuse_merge", True, str(merge_template["merge_orbits"])))
    return result


def copy_candidate_artifacts(source: Path, destination: Path) -> None:
    source = source.resolve()
    destination = destination.resolve()
    if source == destination or source.parent == destination:
        raise ValueError("invalid candidate artifact copy target")
    destination.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if path.is_file():
            shutil.copy2(path, destination / path.name)


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument(
        "--executable",
        type=Path,
        default=repository / "build_fill" / "sharedatlas_eval.exe",
    )
    parser.add_argument(
        "--prepared-root",
        type=Path,
        default=repository / "data" / "external" / "partobjaverse_tiny" / "prepared",
    )
    parser.add_argument("--clearance-extra-px", type=int, default=1)
    parser.add_argument("--scale", type=float, action="append", default=[])
    parser.add_argument("--packing-starts", type=int, default=16)
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--sae-samples", type=int, default=200_000)
    parser.add_argument("--quality-render-size", type=int, default=512)
    parser.add_argument("--only-asset", action="append", default=[])
    parser.add_argument(
        "--only-topology",
        choices=("unique", "reuse", "reuse_merge"),
        action="append",
        default=[],
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    scales = tuple(
        dict.fromkeys(
            args.scale
            or [0.94, 0.96, 0.97, 0.98, 1.0, 1.01, 1.02, 1.03]
        )
    )
    if (
        args.clearance_extra_px <= 0
        or args.packing_starts <= 0
        or any(scale <= 0.0 for scale in scales)
    ):
        parser.error("clearance, starts, and scales must be positive")

    fixed_path = args.fixed.resolve()
    compact_path = args.compact.resolve()
    executable = args.executable.resolve()
    prepared_root = args.prepared_root.resolve()
    for path in (fixed_path, compact_path, executable, prepared_root):
        if not path.exists():
            raise FileNotFoundError(path)
    fixed = load_json(fixed_path)
    compact = load_json(compact_path)
    if (
        fixed.get("experiment", {}).get("standalone_no_external_oracles") is not True
        or compact.get("experiment", {}).get("standalone_no_external_oracles") is not True
    ):
        parser.error("both inputs must be standalone runs")

    compact_assets = {str(asset["id"]): asset for asset in compact.get("assets", [])}
    requested_assets = set(args.only_asset)
    requested_topologies = set(args.only_topology)
    fixed_experiment = fixed["experiment"]
    compact_experiment = compact["experiment"]
    base_gutter = int(compact_experiment.get("gutter_px", 4))
    clearance_gutter = base_gutter + args.clearance_extra_px
    maximum_l2 = float(compact_experiment.get("max_paper_l2", 1.55))
    maximum_linf = float(compact_experiment.get("max_paper_linf", 3.0))
    implementation_fingerprints = dict(
        compact_experiment.get("implementation_fingerprints", {})
    )
    implementation_fingerprints["clearance_density_refinement"] = sha256(
        Path(__file__).resolve()
    )
    implementation_fingerprints["sharedatlas_eval"] = sha256(executable)
    environment = dict(os.environ)
    python_root = str((repository / "python").resolve())
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in (python_root, environment.get("PYTHONPATH", "")) if value
    )
    denominator = 100_000

    for asset_index, fixed_asset in enumerate(fixed.get("assets", []), start=1):
        asset_id = str(fixed_asset["id"])
        if requested_assets and asset_id not in requested_assets:
            continue
        compact_asset = compact_assets.get(asset_id)
        if compact_asset is None:
            raise RuntimeError(f"{asset_id}: compact asset is missing")
        mesh = Path(fixed_asset["mesh"]).resolve()
        input_resolution = int(fixed_asset.get("input_resolution", 1024))
        input_texels = int(
            fixed_asset.get("input_texture_texels", input_resolution * input_resolution)
        )
        source_texture_value = fixed_asset.get("common_input", {}).get("source_texture")
        source_texture = Path(source_texture_value).resolve() if source_texture_value else None
        repeat_candidate = prepared_root / f"{asset_id}_repeats.json"
        repeat_manifest = repeat_candidate if repeat_candidate.is_file() else None
        specs = topology_specs(compact_asset, repeat_manifest)
        if requested_topologies:
            specs = [spec for spec in specs if spec[0] in requested_topologies]
        fixed_directory = fixed_path.parent / "assets" / asset_id
        compact_directory = compact_path.parent / "assets" / asset_id
        generated: list[dict[str, Any]] = []
        common = [
            str(executable),
            "--mesh",
            str(mesh),
            "--resolution",
            str(input_resolution),
            "--gutter",
            str(clearance_gutter),
            "--max-conformal",
            "1000000000",
            "--max-area-stretch",
            "1000000000",
            "--texture-size-protocol",
            "--input-resolution",
            str(input_resolution),
            "--texture-scale",
            f"{min(scales):.12g}",
            "--texture-scale-steps",
            str(denominator),
            "--max-paper-l2",
            str(maximum_l2),
            "--max-paper-linf",
            str(maximum_linf),
        ]
        print(
            f"[{asset_index}] {fixed_asset.get('label', asset_id)}: "
            f"gutter={clearance_gutter}, topologies="
            + ",".join(spec[0] for spec in specs),
            flush=True,
        )
        for topology, use_repeats, merge_orbits in specs:
            for scale in scales:
                method_id = (
                    f"sharedatlas_standalone_clearance_g{clearance_gutter}_"
                    f"free_{topology}_s{scale_token(scale)}"
                )
                arguments = [
                    "--packing-oracle",
                    "integer",
                    "--silhouette-compaction",
                    "--packing-starts",
                    str(args.packing_starts),
                    "--single-texture-scale",
                    "--texture-scale",
                    f"{scale:.12g}",
                    "--texture-scale-steps",
                    str(denominator),
                    "--free-rotation",
                ]
                if scale > 1.0:
                    arguments.append("--allow-density-increase")
                method: dict[str, Any] = {
                    "id": method_id,
                    "label": (
                        "SharedAtlas standalone clearance-aware free rotation "
                        f"({topology}, scale {scale:.6f})"
                    ),
                    "classification": "ours_standalone",
                    "ranking_comparable": True,
                    "comparison_scope": "standalone_end_to_end_atlas",
                    "standalone_no_external_oracle": True,
                    "standalone_clearance_density_candidate": True,
                    "standalone_topology_kind": topology,
                    "standalone_quality_scale": scale,
                    "standalone_clearance_gutter_px": clearance_gutter,
                    "arguments": arguments,
                }
                if use_repeats:
                    method["use_repeats"] = True
                if merge_orbits:
                    method["merge_orbits"] = merge_orbits
                candidate = method_result(
                    fixed_directory,
                    method,
                    mesh,
                    repeat_manifest,
                    common,
                    repository=repository,
                    environment=environment,
                    timeout=args.timeout,
                    force=args.force,
                    input_resolution=input_resolution,
                    input_texture_texels=input_texels,
                    source_texture=source_texture,
                    sae_samples=args.sae_samples,
                    quality_render_size=args.quality_render_size,
                    implementation_fingerprints=implementation_fingerprints,
                    protocol="texture-size",
                )
                candidate.update(
                    {
                        "standalone_no_external_oracle": True,
                        "standalone_clearance_density_candidate": True,
                        "standalone_topology_kind": topology,
                        "standalone_quality_scale": scale,
                        "standalone_clearance_gutter_px": clearance_gutter,
                    }
                )
                merge_method(fixed_asset.setdefault("methods", []), candidate)
                if candidate.get("status") == "ok":
                    source_artifacts = fixed_directory / method_id
                    destination_artifacts = compact_directory / method_id
                    copy_candidate_artifacts(source_artifacts, destination_artifacts)
                    compact_candidate = copy.deepcopy(candidate)
                    compact_candidate["comparison_scope"] = "standalone_end_to_end_atlas"
                    merge_method(compact_asset.setdefault("methods", []), compact_candidate)
                    generated.append(candidate)
                    print(
                        f"  {topology} {scale:.6f}: "
                        f"{candidate['texture_texels']} texels, "
                        f"SAE {candidate['sae_rgb255']:.6f}, "
                        f"FLIP {candidate['flip_mean']:.8f}",
                        flush=True,
                    )

        fixed_methods = [
            method
            for method in fixed_asset.get("methods", [])
            if successful(method) and int(method["texture_texels"]) <= input_texels
        ]
        if fixed_methods:
            reference = next(
                (
                    method
                    for method in fixed_methods
                    if method.get("id") == fixed_asset.get("primary_sharedatlas_method_id")
                ),
                fixed_methods[0],
            )
            selected_fixed = min(
                fixed_methods,
                key=lambda method: (
                    balanced_fixed_score(method, reference),
                    int(method["texture_texels"]),
                    str(method["id"]),
                ),
            )
            fixed_asset["primary_sharedatlas_method_id"] = str(selected_fixed["id"])
            selected_fixed["standalone_primary_selection_score"] = balanced_fixed_score(
                selected_fixed, reference
            )
            selected_fixed["standalone_primary_selection_policy"] = (
                "equal_weight_relative_geometric_mean_l2_linf_sae_flip_"
                "texels_inverse_occupancy"
            )
        fixed_target = next(
            (
                method
                for method in fixed_asset.get("methods", [])
                if method.get("id") == fixed_asset.get("primary_sharedatlas_method_id")
            ),
            None,
        )
        if fixed_target is not None:
            protected = [
                method
                for method in compact_asset.get("methods", [])
                if quality_passes(
                    method,
                    fixed_target,
                    maximum_l2=maximum_l2,
                    maximum_linf=maximum_linf,
                )
            ]
            if protected:
                selected_compact = min(
                    protected,
                    key=lambda method: (
                        int(method["texture_texels"]),
                        float(method["linf_stretch"]),
                        float(method["l2_stretch"]),
                        float(method["sae_rgb255"]),
                        float(method["flip_mean"]),
                        str(method["id"]),
                    ),
                )
                compact_asset["primary_sharedatlas_method_id"] = str(
                    selected_compact["id"]
                )
        (fixed_directory / "comparison.json").write_text(
            json.dumps(fixed_asset, indent=2) + "\n", encoding="utf-8"
        )
        (compact_directory / "comparison.json").write_text(
            json.dumps(compact_asset, indent=2) + "\n", encoding="utf-8"
        )

    configuration = {
        "clearance_extra_px": args.clearance_extra_px,
        "clearance_gutter_px": clearance_gutter,
        "scales": list(scales),
        "packing_starts": args.packing_starts,
        "free_rotation": True,
        "topology_policy": "all discovered unique/reuse/reuse-merge states",
        "external_baseline_inputs": [],
    }
    fixed_experiment["selection_policy"] = (
        "standalone_balanced_fixed_relative_geometric_mean"
    )
    fixed_experiment["standalone_clearance_density_refinement"] = configuration
    compact_experiment["standalone_clearance_density_refinement"] = configuration
    fixed_path.write_text(json.dumps(fixed, indent=2) + "\n", encoding="utf-8")
    compact_path.write_text(json.dumps(compact, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
