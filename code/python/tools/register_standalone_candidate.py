"""Certify and register a generated standalone UV candidate.

This tool is intentionally strict: it accepts only a SharedAtlas source method,
runs the independent packed-UV validator and the unchanged paper metrics, and
updates the compact result only when the declared own-fixed, source-preserving,
or intrinsic-frontier guard passes.  The intrinsic-frontier guard retains valid
baseline-independent trade-off points for later Pareto pruning; it never makes
such a point the compact run's primary method unless it also passes the fixed
quality guard.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np

from sharedatlas.paper_l2_stretch import load_obj_face_uvs, l2_stretch
from sharedatlas.paper_surface_metrics import (
    evaluate_surface_metrics,
    prepare_surface_reference,
    rasterized_covered_pixel_count,
)
from sharedatlas.run_sota_dataset import (
    FLIP_EQUIVALENCE_TOLERANCE,
    SANDER_REPORTING_EQUALITY_TOLERANCE,
    load_json,
    sha256,
)
from sharedatlas.stored_texture import load_stored_texture, stored_texture_descriptor
from sharedatlas.stored_texture_retile import GENERATOR as RETILE_GENERATOR, validate_retile_replay


SAE_TOLERANCE = 1e-6
DENSITY_GENERATOR = "standalone_content_adaptive_density"
RECONSTRUCTION_GENERATOR = "standalone_reconstruction_density"
BOUND_DENSITY_GENERATORS = {DENSITY_GENERATOR, RECONSTRUCTION_GENERATOR}


def measured_density_metadata(
    input_faces: list, source_document: dict[str, Any], candidate_document: dict[str, Any]
) -> dict[str, Any]:
    """Measure density from UV Jacobians; never inherit the source's old scales."""
    reference = np.asarray(input_faces, dtype=np.float64)

    def pixels(document: dict[str, Any]) -> np.ndarray:
        faces = sorted(document["faces"], key=lambda entry: int(entry["face"]))
        if [int(entry["face"]) for entry in faces] != list(range(len(reference))):
            raise ValueError("density candidate must preserve every input face")
        return np.asarray([entry["uv"] for entry in faces], dtype=np.float64) * [
            int(document["atlas_width"]), int(document["atlas_height"])
        ]

    def edges(triangles: np.ndarray) -> np.ndarray:
        if triangles.shape != reference.shape or not np.all(np.isfinite(triangles)):
            raise ValueError("nonfinite or mismatched density UVs")
        result = np.stack((triangles[:, 1] - triangles[:, 0],
                           triangles[:, 2] - triangles[:, 0]), axis=2)
        if np.any(np.linalg.det(result) == 0):
            raise ValueError("degenerate density UV triangle")
        return result

    input_edges = edges(reference)
    source_edges = edges(pixels(source_document))
    output_edges = edges(pixels(candidate_document))
    relative = output_edges @ np.linalg.inv(source_edges)
    if np.any(np.linalg.det(relative) <= 0):
        raise ValueError("density change reverses an input triangle")
    relative_scales = np.linalg.svd(relative, compute_uv=False)
    if float(relative_scales.max()) > 1.0 + 1e-7:
        raise ValueError("content density exceeds its source sampling scale")
    scales = np.linalg.svd(output_edges @ np.linalg.inv(input_edges), compute_uv=False)
    chart_ids = [int(entry["chart"]) for entry in sorted(
        candidate_document["faces"], key=lambda entry: int(entry["face"]))]
    chart_scales = []
    for chart in sorted(set(chart_ids)):
        values = scales[np.asarray(chart_ids) == chart]
        chart_scales.append({"chart": chart, "minimum": float(values.min()),
                             "maximum": float(values.max())})
    return {
        "minimum_chart_texel_scale": float(scales.min()),
        "maximum_chart_texel_scale": float(scales.max()),
        "adaptive_chart_scales": True,
        "standalone_density_kind": "content-adaptive",
        "chart_sampling_scales": chart_scales,
        "density_measurement": "singular values of original normalized UV to final texel UV",
        "maximum_source_relative_sampling_scale": float(relative_scales.max()),
        "stored_charts": len(chart_scales),
    }


def successful(method: dict[str, Any]) -> bool:
    return (
        method.get("status") == "ok"
        and method.get("standalone_no_external_oracle") is True
    )


def fixed_target(asset: dict[str, Any]) -> dict[str, Any] | None:
    methods = [method for method in asset.get("methods", []) if successful(method)]
    primary = str(asset.get("primary_sharedatlas_method_id", ""))
    return next(
        (method for method in methods if str(method.get("id")) == primary),
        methods[0] if methods else None,
    )


def quality_passes(
    method: dict[str, Any],
    target: dict[str, Any],
    *,
    maximum_l2: float,
    maximum_linf: float,
) -> bool:
    return (
        successful(method)
        and float(method["l2_stretch"])
        <= maximum_l2 + SANDER_REPORTING_EQUALITY_TOLERANCE
        and float(method["linf_stretch"])
        <= maximum_linf + SANDER_REPORTING_EQUALITY_TOLERANCE
        and float(method["sae_rgb255"])
        <= float(target["sae_rgb255"]) + SAE_TOLERANCE
        and float(method["flip_mean"])
        <= float(target["flip_mean"]) + FLIP_EQUIVALENCE_TOLERANCE
    )


def intrinsic_frontier_passes(
    method: dict[str, Any],
    *,
    maximum_l2: float,
    maximum_linf: float,
) -> bool:
    return (
        successful(method)
        and float(method["l2_stretch"])
        <= maximum_l2 + SANDER_REPORTING_EQUALITY_TOLERANCE
        and float(method["linf_stretch"])
        <= maximum_linf + SANDER_REPORTING_EQUALITY_TOLERANCE
    )


def balanced_fixed_score(
    method: dict[str, Any], target: dict[str, Any]
) -> float:
    """Equal-weight log geometric mean relative to our own fixed anchor."""

    ratios = (
        float(method["l2_stretch"]) / float(target["l2_stretch"]),
        float(method["linf_stretch"]) / float(target["linf_stretch"]),
        max(float(method["sae_rgb255"]), 1e-12)
        / max(float(target["sae_rgb255"]), 1e-12),
        max(float(method["flip_mean"]), 1e-12)
        / max(float(target["flip_mean"]), 1e-12),
        float(method["texture_texels"]) / float(target["texture_texels"]),
        max(float(target["occupancy"]), 1e-12)
        / max(float(method["occupancy"]), 1e-12),
    )
    if any(not math.isfinite(value) or value <= 0.0 for value in ratios):
        return math.inf
    return sum(math.log(value) for value in ratios) / len(ratios)


def merge_method(methods: list[dict[str, Any]], candidate: dict[str, Any]) -> None:
    for index, method in enumerate(methods):
        if method.get("id") == candidate.get("id"):
            methods[index] = candidate
            return
    methods.append(candidate)


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--asset", required=True)
    parser.add_argument("--source-method", required=True)
    parser.add_argument("--layout-parent-method", help="Required only for same-geometry stored-texture replay.")
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--candidate-label", required=True)
    parser.add_argument("--candidate-uv", type=Path, required=True)
    parser.add_argument(
        "--candidate-metadata",
        type=Path,
        help="Optional baseline-independent generator/search metadata to hash into provenance.",
    )
    parser.add_argument("--generator", required=True)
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
    parser.add_argument("--sae-samples", type=int, default=200_000)
    parser.add_argument("--quality-render-size", type=int, default=512)
    parser.add_argument(
        "--preserve-fixed-anchor", action="store_true",
        help="Read the fixed anchor without writing its JSON, artifacts, or selection.",
    )
    parser.add_argument(
        "--retain-only", action="store_true",
        help="Retain an own-fixed-feasible intermediate without replacing either primary.",
    )
    parser.add_argument("--search-seconds", type=float, default=0.0)
    parser.add_argument(
        "--quality-target",
        choices=("own-fixed", "source", "intrinsic-frontier"),
        default="own-fixed",
    )
    parser.add_argument(
        "--primary-selection",
        choices=("quality-guarded-texels", "balanced-fixed"),
        default="quality-guarded-texels",
        help=(
            "Primary-output policy. balanced-fixed uses only metrics relative "
            "to SharedAtlas's own frozen fixed anchor; it never reads an external baseline."
        ),
    )
    args = parser.parse_args()
    if args.generator in BOUND_DENSITY_GENERATORS | {RETILE_GENERATOR}:
        if args.quality_target != "own-fixed" or not args.preserve_fixed_anchor:
            parser.error("density/reconstruction requires own-fixed quality and a preserved fixed anchor")
        if args.candidate_metadata is None:
            parser.error("content density requires reproducible candidate metadata")
    if (args.generator == RETILE_GENERATOR) != bool(args.layout_parent_method):
        parser.error("--layout-parent-method is required exactly for stored-texture replay")
    if not math.isfinite(args.search_seconds) or args.search_seconds < 0.0:
        parser.error("--search-seconds must be finite and nonnegative")
    if args.retain_only:
        if args.quality_target != "own-fixed" or args.primary_selection != "quality-guarded-texels":
            parser.error("--retain-only requires the own-fixed quality guard and texel selection")
        args.preserve_fixed_anchor = True

    fixed_path = args.fixed.resolve()
    compact_path = args.compact.resolve()
    candidate_uv_path = args.candidate_uv.resolve()
    executable = args.executable.resolve()
    for path in (fixed_path, compact_path, candidate_uv_path, executable):
        if not path.is_file():
            raise FileNotFoundError(path)
    fixed_document = load_json(fixed_path)
    compact_document = load_json(compact_path)
    if compact_document.get("experiment", {}).get("standalone_no_external_oracles") is not True:
        parser.error("compact result is not standalone")
    asset = next(
        (item for item in compact_document.get("assets", []) if item.get("id") == args.asset),
        None,
    )
    fixed_asset = next(
        (item for item in fixed_document.get("assets", []) if item.get("id") == args.asset),
        None,
    )
    if asset is None or fixed_asset is None:
        parser.error("asset is missing from compact or fixed result")
    if args.preserve_fixed_anchor and fixed_path == compact_path:
        parser.error("a preserved fixed anchor must be separate from the compact result")
    if args.retain_only and args.candidate_id == asset.get("primary_sharedatlas_method_id"):
        parser.error("an intermediate cannot overwrite the incumbent primary")
    target = fixed_target(fixed_asset)
    if target is None:
        parser.error("asset has no fixed target")
    methods = asset.setdefault("methods", [])
    source = next(
        (method for method in methods if method.get("id") == args.source_method),
        None,
    )
    if source is None or not successful(source):
        parser.error("source method is not a successful standalone method")
    if args.generator in {RECONSTRUCTION_GENERATOR, RETILE_GENERATOR} and any(m["id"] == args.candidate_id for m in methods):
        raise FileExistsError("Refusing to replace an existing candidate ID")
    replay_lineage: dict[str, Any] = {}
    if args.generator == RETILE_GENERATOR:
        from sharedatlas.standalone_analysis import audit_provenance
        layout_parent = next((m for m in methods if m["id"] == args.layout_parent_method), None)
        if layout_parent is None or not successful(layout_parent):
            parser.error("layout parent must be a successful own candidate")
        for name, parent in (("source", source), ("layout_parent", layout_parent)):
            path = Path(parent["provenance"]).resolve()
            errors = audit_provenance(path, asset_id=args.asset, method_id=parent["id"])
            if errors:
                raise ValueError("; ".join(errors))
            parent_uv = path.parent / "uv.json"
            replay_lineage.update({f"{name}_provenance": str(path), f"{name}_provenance_sha256": sha256(path),
                                   f"{name}_uv": str(parent_uv), f"{name}_uv_sha256": sha256(parent_uv),
                                   f"{name}_method_id": parent["id"]})
        # Historical carving provenance omitted its source-provenance path.
        # Bind and audit that ancestor here without editing the old artifact.
        old_provenance = load_json(Path(replay_lineage["layout_parent_provenance"]))
        old_source = next((m for m in methods if m["id"] == old_provenance.get("source_method_id")), None)
        if old_source is None or not successful(old_source):
            raise ValueError("layout parent's original standalone source is missing")
        path = Path(old_source["provenance"]).resolve()
        errors = audit_provenance(path, asset_id=args.asset, method_id=old_source["id"])
        if errors:
            raise ValueError("; ".join(errors))
        old_source_uv = path.parent / "uv.json"
        if sha256(old_source_uv) != old_provenance.get("source_uv_sha256"):
            raise ValueError("layout parent's original source UV hash mismatch")
        replay_lineage.update({"layout_source_provenance": str(path), "layout_source_provenance_sha256": sha256(path),
                               "layout_source_uv": str(old_source_uv), "layout_source_uv_sha256": sha256(old_source_uv)})

    experiment = compact_document["experiment"]
    maximum_l2 = float(experiment.get("max_paper_l2", 1.55))
    maximum_linf = float(experiment.get("max_paper_linf", 3.0))
    gutter = int(experiment.get("gutter_px", 4))
    input_resolution = int(asset.get("input_resolution", 1024))
    input_texels = int(asset.get("input_texture_texels", input_resolution**2))
    mesh = Path(asset["mesh"]).resolve()
    source_texture_value = asset.get("common_input", {}).get("source_texture")
    source_texture = Path(source_texture_value).resolve() if source_texture_value else None
    repeat_candidate = args.prepared_root.resolve() / f"{args.asset}_repeats.json"
    repeat_manifest = repeat_candidate if repeat_candidate.is_file() else None
    asset_directory = compact_path.parent / "assets" / args.asset
    directory = asset_directory / args.candidate_id
    if args.generator in {RECONSTRUCTION_GENERATOR, RETILE_GENERATOR} and directory.exists():
        raise FileExistsError("Refusing to overwrite an existing reconstruction artifact directory")
    directory.mkdir(parents=True, exist_ok=True)
    uv = directory / "uv.json"
    uv_document = load_json(candidate_uv_path)
    density_metadata: dict[str, Any] = {}
    if args.generator == RETILE_GENERATOR:
        source_uv = Path(replay_lineage["source_uv"])
        validate_retile_replay(uv_document, load_json(Path(replay_lineage["layout_parent_uv"])), load_json(source_uv))
        density_metadata = measured_density_metadata(load_obj_face_uvs(mesh), load_json(source_uv), uv_document)
        density_metadata.update({"standalone_density_kind": "reconstruction-aware-rigid-retiling",
                                 "source_stored_texture": uv_document["texture_retiling"]["source_stored_texture"],
                                 "standalone_reused_layout_id": args.layout_parent_method,
                                 "standalone_retiling_candidate": True,
                                 "standalone_topology_kind": "packing_aware_carving",
                                 "canonical_charts": len({e["chart"] for e in uv_document["faces"]}),
                                 "source_canonical_charts": len({e["chart"] for e in load_json(source_uv)["faces"]}),
                                 "packing_aware_carving": copy.deepcopy(uv_document.get("packing_aware_carving", {})),
                                 "introduced_cut_edge_count": uv_document.get("packing_aware_carving", {}).get("introduced_cut_edge_count", 0),
                                 "quarter_turned_piece_count": uv_document.get("packing_aware_carving", {}).get("quarter_turned_piece_count", 0)})
    if args.generator in BOUND_DENSITY_GENERATORS:
        if uv.exists():
            raise FileExistsError("Refusing to overwrite an existing content-density artifact")
        inherited = Path(str(source["provenance"])).resolve().parent / "uv.json"
        direct = asset_directory / args.source_method / "uv.json"
        if direct.is_file() and inherited.is_file() and sha256(direct) != sha256(inherited):
            raise ValueError("content-density source UV conflicts with its inherited artifact")
        source_uv = direct if direct.is_file() else inherited
        metadata = uv_document.get(
            "texture_reconstruction_optimization" if args.generator == RECONSTRUCTION_GENERATOR else "content_adaptive_density", {}
        )
        if not source_uv.is_file() or metadata.get("source_uv_sha256") != sha256(source_uv):
            raise ValueError("content-density source UV hash mismatch")
        density_metadata = measured_density_metadata(
            load_obj_face_uvs(mesh), load_json(source_uv), uv_document,
        )
        if args.generator == RECONSTRUCTION_GENERATOR:
            if "texture_retiling" in uv_document or "stored_texture" not in uv_document:
                raise ValueError("reconstruction registration requires a direct stored RGB8 output, not a retiling override")
            entries = uv_document["faces"]
            descriptor = uv_document["stored_texture"]
            load_stored_texture(descriptor, np.asarray([entry["uv"] for entry in entries]),
                                int(uv_document["atlas_width"]), int(uv_document["atlas_height"]),
                                [entry["face"] for entry in entries])
            stored_path = directory / "stored_texture.png"
            shutil.copy2(Path(descriptor["path"]), stored_path)
            uv_document["stored_texture"] = stored_texture_descriptor(stored_path, uv_document)
            if uv_document["stored_texture"]["sha256"] != descriptor["sha256"]:
                raise ValueError("stored RGB8 output changed during registration")
            density_metadata["standalone_density_kind"] = "reconstruction-aware"
            density_metadata["standalone_reconstruction_candidate"] = True
            density_metadata["stored_texture"] = uv_document["stored_texture"]
    uv.write_text(json.dumps(uv_document, indent=2) + "\n", encoding="utf-8")

    started = time.perf_counter()
    validity = directory / "validity.json"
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
            str(validity),
        ],
        cwd=repository,
        env=os.environ,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode not in (0, 2):
        raise RuntimeError(completed.stderr or "packed-UV validator failed")
    validity_document = load_json(validity)
    if validity_document.get("valid") is not True:
        raise RuntimeError("candidate failed packed-UV validity")

    paper_document = l2_stretch(
        load_obj_face_uvs(mesh), uv_document, input_resolution
    )
    paper = directory / "paper_metrics.json"
    paper.write_text(json.dumps(paper_document, indent=2) + "\n", encoding="utf-8")
    quality = directory / "quality_metrics.json"
    quality_atlas = directory / "quality_atlas.png"
    reference_render = directory / "quality_reference_render.png"
    test_render = directory / "quality_test_render.png"
    flip_error = directory / "quality_flip_error.png"
    reference = prepare_surface_reference(
        mesh,
        repeat_manifest,
        args.sae_samples,
        args.quality_render_size,
        source_texture,
    )
    uv_faces = np.asarray([face["uv"] for face in uv_document["faces"]], dtype=float)
    covered = rasterized_covered_pixel_count(
        uv_faces,
        int(uv_document["atlas_width"]),
        int(uv_document["atlas_height"]),
    )
    quality_document = evaluate_surface_metrics(
        mesh,
        uv,
        input_resolution=input_resolution,
        input_texture_texels=input_texels,
        source_texture_path=source_texture,
        repeat_manifest_path=repeat_manifest,
        sae_samples=args.sae_samples,
        render_size=args.quality_render_size,
        pixels_per_degree=67.0,
        padding=2,
        atlas_output=quality_atlas,
        reference_render_output=reference_render,
        test_render_output=test_render,
        flip_output=flip_error,
        reference_cache=reference,
        precomputed_unique_covered_pixels=covered,
    )
    quality.write_text(json.dumps(quality_document, indent=2) + "\n", encoding="utf-8")
    atlas = directory / "atlas.png"
    environment = dict(os.environ)
    python_root = str((repository / "python").resolve())
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in (python_root, environment.get("PYTHONPATH", "")) if value
    )
    subprocess.run(
        [sys.executable, "-m", "sharedatlas.render_atlas", str(uv), str(atlas), "--size", "640", "--supersample", "1"],
        cwd=repository,
        env=environment,
        check=True,
    )

    storage = quality_document["storage"]
    elapsed = time.perf_counter() - started
    candidate = copy.deepcopy(source)
    candidate.update(
        {
            "id": args.candidate_id,
            "label": args.candidate_label,
            "classification": "ours_standalone",
            "ranking_comparable": True,
            "comparison_scope": "standalone_end_to_end_atlas",
            "standalone_no_external_oracle": True,
            "standalone_layout_refinement": True,
            "standalone_layout_generator": args.generator,
            "standalone_layout_source_id": args.source_method,
            "standalone_retained_intermediate": args.retain_only,
            "standalone_fixed_anchor_preserved": args.preserve_fixed_anchor,
            "standalone_candidate_search_seconds": args.search_seconds,
            "status": "ok",
            "l2_stretch": float(paper_document["l2_stretch"]),
            "linf_stretch": float(paper_document["linf_stretch"]),
            "occupancy": float(storage["occupancy"]),
            "atlas_width": int(uv_document["atlas_width"]),
            "atlas_height": int(uv_document["atlas_height"]),
            "cropped_occupancy": float(storage["occupancy"]),
            "cropped_atlas_width": int(uv_document["atlas_width"]),
            "cropped_atlas_height": int(uv_document["atlas_height"]),
            "texture_texels": int(storage["output_texture_texels"]),
            "texture_texel_ratio": float(storage["output_to_input_texel_ratio"]),
            "compression_ratio": float(storage["compression_ratio"]),
            "cropped_texture_texels": int(storage["output_texture_texels"]),
            "cropped_texture_texel_ratio": float(storage["output_to_input_texel_ratio"]),
            "texture_uncompressed_rgb8_bytes": int(storage["output_uncompressed_rgb8_bytes"]),
            "texture_png_bytes": int(storage["encoded_png_bytes"]),
            "sae_rgb255": float(quality_document["sae"]["sae_rgb255"]),
            "flip_mean": float(quality_document["flip"]["mean"]),
            "flip_count": int(paper_document["flip_count"]),
            "degenerate_3d_count": int(validity_document["degenerate_3d_count"]),
            "degenerate_uv_count": int(validity_document["degenerate_uv_count"]),
            "geometric_self_overlap_pair_count": int(validity_document["geometric_self_overlap_pair_count"]),
            "inter_chart_overlap_pixels": int(validity_document["inter_chart_overlap_pixels"]),
            "out_of_bounds_pixels": int(validity_document["out_of_bounds_pixels"]),
            "minimum_gutter_px": int(validity_document["minimum_gutter_px"]),
            "atlas": str(atlas.resolve()),
            "quality_metrics": str(quality.resolve()),
            "validity": str(validity.resolve()),
            "runtime_seconds": float(source.get("runtime_seconds", 0.0)) + elapsed + args.search_seconds,
            "total_time_ms": 1000.0 * (float(source.get("runtime_seconds", 0.0)) + elapsed + args.search_seconds),
            "elapsed_seconds": elapsed,
        }
    )
    candidate.update(density_metadata)
    if args.generator == RETILE_GENERATOR:
        candidate.pop("stored_texture", None)
        layout_search = float(old_provenance.get("search_runtime_seconds", 0.0))
        candidate["runtime_seconds"] += layout_search
        candidate["total_time_ms"] = candidate["runtime_seconds"] * 1000
        candidate["reused_layout_search_seconds"] = layout_search
    if args.quality_target == "intrinsic-frontier":
        registration_passes = intrinsic_frontier_passes(
            candidate,
            maximum_l2=maximum_l2,
            maximum_linf=maximum_linf,
        )
    else:
        registration_target = source if args.quality_target == "source" else target
        registration_passes = quality_passes(
            candidate,
            registration_target,
            maximum_l2=maximum_l2,
            maximum_linf=maximum_linf,
        )
    if not registration_passes:
        raise RuntimeError(
            f"candidate failed the {args.quality_target} quality guard"
        )
    provenance = directory / "run_provenance.json"
    source_provenance_value = source.get("provenance")
    source_provenance = (
        Path(str(source_provenance_value)).resolve()
        if source_provenance_value
        else None
    )
    if source_provenance is None or not source_provenance.is_file():
        raise RuntimeError("standalone source provenance is missing")
    provenance_document = {
        "schema_version": 1,
        "generator": args.generator,
        "source_method_id": args.source_method,
        "source_provenance": str(source_provenance),
        "source_provenance_sha256": sha256(source_provenance),
        "candidate_uv_sha256": sha256(uv),
        "mesh_sha256": sha256(mesh),
        "implementations": {
            "sharedatlas_eval": sha256(executable),
            "register_standalone_candidate": sha256(Path(__file__).resolve()),
            "chart_phase_refinement": sha256(repository / "python" / "sharedatlas" / "chart_phase_refinement.py"),
            "chart_phase_search": sha256(repository / "python" / "tools" / "refine_complex10_standalone_chart_phase.py"),
            "microchart_shelf_repack": sha256(repository / "python" / "sharedatlas" / "microchart_shelf_repack.py"),
            "clearance_density_search": sha256(repository / "python" / "tools" / "search_standalone_clearance_density.py"),
            "paper_l2_stretch": sha256(repository / "python" / "sharedatlas" / "paper_l2_stretch.py"),
            "paper_surface_metrics": sha256(repository / "python" / "sharedatlas" / "paper_surface_metrics.py"),
        },
        "external_baseline_inputs": [],
        "quality_target": args.quality_target,
        "primary_selection": args.primary_selection,
        "retain_only": args.retain_only,
        "fixed_anchor_preserved": args.preserve_fixed_anchor,
        "fixed_anchor_method_id": str(target["id"]),
        "fixed_input_sha256": sha256(fixed_path),
        "search_seconds": args.search_seconds,
        "source_selection_policy": uv_document.get("chart_local_phase_refinement", {}).get("source_selection_policy"),
    }
    if args.generator in BOUND_DENSITY_GENERATORS:
        provenance_document["density_measurements"] = density_metadata
        provenance_document["source_uv"] = str(source_uv.resolve())
        provenance_document["source_uv_sha256"] = sha256(source_uv)
        if args.generator == DENSITY_GENERATOR:
            for name, relative in (
                ("content_adaptive_density", "python/sharedatlas/content_adaptive_density.py"),
                ("content_adaptive_density_search", "python/tools/refine_standalone_content_density.py"),
            ):
                provenance_document["implementations"][name] = sha256(repository / relative)
            if uv_document["content_adaptive_density"].get("version") == "content-density-v3":
                for name, relative in (
                    ("content_density_portfolio", "python/sharedatlas/content_density_portfolio.py"),
                    ("content_density_portfolio_search", "python/tools/refine_standalone_content_density_portfolio.py"),
                ):
                    provenance_document["implementations"][name] = sha256(repository / relative)
        else:
            provenance_document["stored_texture"] = uv_document["stored_texture"]
            provenance_document["candidate_uv"] = str(uv.resolve())
            provenance_document["implementations"]["stored_texture"] = sha256(repository / "python/sharedatlas/stored_texture.py")
    if args.generator == RETILE_GENERATOR:
        provenance_document.update(replay_lineage)
        provenance_document["candidate_uv"] = str(uv.resolve())
        provenance_document["reused_layout_search_seconds"] = candidate["reused_layout_search_seconds"]
        provenance_document["runtime_accounting"] = "new direct source runtime + replay certification + additional declared search + historical layout search, charged once"
        provenance_document["implementations"]["stored_texture_retile"] = sha256(repository / "python/sharedatlas/stored_texture_retile.py")
    if args.candidate_metadata is not None:
        candidate_metadata = args.candidate_metadata.resolve()
        if not candidate_metadata.is_file():
            raise FileNotFoundError(candidate_metadata)
        metadata_document = load_json(candidate_metadata)
        metadata_candidate = next(
            (
                item
                for item in metadata_document.get("candidates", [])
                if item.get("uv")
                and Path(str(item["uv"])).resolve() == candidate_uv_path
            ),
            None,
        )
        if metadata_candidate is None:
            raise RuntimeError("candidate metadata does not identify the candidate UV")
        if metadata_candidate.get("external_baseline_inputs", []):
            raise RuntimeError("candidate metadata contains external baseline inputs")
        command = metadata_candidate.get("command")
        if not isinstance(command, list) or not command:
            raise RuntimeError("candidate metadata has no reproducible generator command")
        if args.generator == RECONSTRUCTION_GENERATOR:
            fingerprints = metadata_candidate.get("implementation_hashes")
            if not isinstance(fingerprints, dict) or not fingerprints or any(
                not isinstance(value, str) or len(value) != 64 or any(character not in "0123456789abcdef" for character in value)
                for value in fingerprints.values()
            ):
                raise RuntimeError("reconstruction metadata requires generator implementation SHA256 fingerprints")
            provenance_document["reconstruction_implementations"] = fingerprints
        provenance_document["candidate_metadata"] = str(candidate_metadata)
        provenance_document["candidate_metadata_sha256"] = sha256(candidate_metadata)
        provenance_document["command"] = [str(token) for token in command]
    provenance.write_text(json.dumps(provenance_document, indent=2) + "\n", encoding="utf-8")
    if args.generator == RETILE_GENERATOR:
        errors = audit_provenance(provenance, asset_id=args.asset, method_id=args.candidate_id)
        if errors:
            raise ValueError("; ".join(errors))
    candidate["provenance"] = str(provenance.resolve())
    merge_method(methods, candidate)

    # Layout refinements are useful in both protocols.  Earlier versions kept
    # them only in the compact corpus, which prevented a valid in-budget phase
    # or repack candidate from participating in the fixed-budget selection.
    # Copy the independently certified artifact set and select the fixed
    # primary using only SharedAtlas metrics; external baseline outputs are
    # never consulted here.
    if not args.preserve_fixed_anchor and int(candidate["texture_texels"]) <= input_texels:
        fixed_asset_directory = fixed_path.parent / "assets" / args.asset
        fixed_candidate_directory = fixed_asset_directory / args.candidate_id
        fixed_candidate_directory.mkdir(parents=True, exist_ok=True)
        for artifact in directory.iterdir():
            if artifact.is_file():
                shutil.copy2(artifact, fixed_candidate_directory / artifact.name)
        fixed_candidate = copy.deepcopy(candidate)
        for field in ("atlas", "quality_metrics", "validity", "provenance"):
            value = fixed_candidate.get(field)
            if value:
                fixed_candidate[field] = str(
                    (fixed_candidate_directory / Path(str(value)).name).resolve()
                )
        merge_method(fixed_asset.setdefault("methods", []), fixed_candidate)

    fixed_selectable = [
        method
        for method in fixed_asset.get("methods", [])
        if successful(method)
        and int(method.get("texture_texels", input_texels + 1)) <= input_texels
    ]
    selected_fixed = (
        min(
            fixed_selectable,
            key=lambda method: (
                balanced_fixed_score(method, target),
                int(method["texture_texels"]),
                str(method["id"]),
            ),
        )
        if fixed_selectable
        else None
    )
    if not args.preserve_fixed_anchor and selected_fixed is not None:
        fixed_asset["primary_sharedatlas_method_id"] = str(selected_fixed["id"])
        selected_fixed["standalone_primary_selection_score"] = balanced_fixed_score(
            selected_fixed, target
        )
        selected_fixed["standalone_primary_selection_policy"] = (
            "equal_weight_relative_geometric_mean_l2_linf_sae_flip_"
            "texels_inverse_occupancy"
        )
        fixed_document["experiment"]["selection_policy"] = (
            "standalone_balanced_fixed_relative_geometric_mean"
        )
        target = selected_fixed
    if not args.preserve_fixed_anchor:
        fixed_asset_directory = fixed_path.parent / "assets" / args.asset
        fixed_asset_directory.mkdir(parents=True, exist_ok=True)
        (fixed_asset_directory / "comparison.json").write_text(
            json.dumps(fixed_asset, indent=2) + "\n", encoding="utf-8"
        )
        fixed_path.write_text(
            json.dumps(fixed_document, indent=2) + "\n", encoding="utf-8"
        )

    if args.retain_only:
        selected = None
    elif args.primary_selection == "balanced-fixed":
        selectable = [
            method
            for method in methods
            if successful(method)
            and int(method["texture_texels"]) <= input_texels
        ]
        selected = min(
            selectable,
            key=lambda method: (
                balanced_fixed_score(method, target),
                int(method["texture_texels"]),
                str(method["id"]),
            ),
        ) if selectable else None
        if selected is not None:
            selected["standalone_primary_selection_score"] = balanced_fixed_score(
                selected, target
            )
            selected["standalone_primary_selection_policy"] = (
                "equal_weight_relative_geometric_mean_l2_linf_sae_flip_"
                "texels_inverse_occupancy"
            )
            experiment["selection_policy"] = (
                "standalone_balanced_fixed_relative_geometric_mean"
            )
    else:
        protected = [
            method
            for method in methods
            if quality_passes(
                method,
                target,
                maximum_l2=maximum_l2,
                maximum_linf=maximum_linf,
            )
        ]
        selected = min(
            protected,
            key=lambda method: (
                int(method["texture_texels"]),
                float(method["linf_stretch"]),
                float(method["l2_stretch"]),
                float(method["sae_rgb255"]),
                float(method["flip_mean"]),
                str(method["id"]),
            ),
        ) if protected else None
    if selected is not None:
        asset["primary_sharedatlas_method_id"] = str(selected["id"])
    (asset_directory / "comparison.json").write_text(
        json.dumps(asset, indent=2) + "\n", encoding="utf-8"
    )
    refinement = {
        "asset": args.asset,
        "method_id": args.candidate_id,
        "generator": args.generator,
        "source_method_id": args.source_method,
        "external_baseline_inputs": [],
        "quality_target": args.quality_target,
        "primary_selection": args.primary_selection,
        "retain_only": args.retain_only,
        "fixed_anchor_preserved": args.preserve_fixed_anchor,
        "search_seconds": args.search_seconds,
    }
    refinements = experiment.setdefault("standalone_layout_refinements", [])
    refinements[:] = [
        item
        for item in refinements
        if not (
            item.get("asset") == args.asset
            and item.get("method_id") == args.candidate_id
        )
    ]
    refinements.append(refinement)
    compact_path.write_text(
        json.dumps(compact_document, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "registered": args.candidate_id,
                "selected": asset["primary_sharedatlas_method_id"],
                "texture_texels": candidate["texture_texels"],
                "sae_rgb255": candidate["sae_rgb255"],
                "flip_mean": candidate["flip_mean"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
