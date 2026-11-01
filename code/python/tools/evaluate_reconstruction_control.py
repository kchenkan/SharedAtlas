"""Post-freeze, same-UV reconstruction controls; never an atlas search input.

The schema-2 standalone freeze is verified before any external result is read.
Only xatlas_official is evaluated. Geometry, dimensions, and selected own results
remain fixed; every outcome, including a worse reconstruction, is retained.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from PIL import Image

from sharedatlas.paper_l2_stretch import l2_stretch, load_obj_face_uvs
from sharedatlas.paper_surface_metrics import (
    evaluate_surface_metrics, prepare_surface_reference, save_rgb8,
)
from sharedatlas.stored_texture import geometry_sha256, stored_texture_descriptor
from sharedatlas.texture_reconstruction import VERSION, fit_rgb8_texture
from tools.refine_complex10_standalone_chart_phase import resolve_source_uv


PROTOCOL = {"sae_samples": 200000, "render_size": 512,
            "pixels_per_degree": 67.0, "padding": 2}
DEFAULT_SOLVER = {"training_domain": "surface", "training_samples": 1500000,
                  "training_seed": 20261029, "samples_per_axis": 2,
                  "maximum_iterations": 48, "relative_tolerance": 1e-5,
                  "regularization": 1e-6, "quantization_passes": 2}
ROLES = ("own_frozen", "own_point_bake", "xatlas_point_bake", "xatlas_matched_reconstruction")
LEGACY_QUADRATURE_LABEL = "independent regular candidate-UV quadrature, physical-area weighted"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_new(path: Path, document: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")


def verify_hashes(hashes: dict[str, str]) -> None:
    for filename, expected in hashes.items():
        if digest(Path(filename)) != expected:
            raise ValueError(f"Protected input changed: {filename}")


def load_frozen_selection(freeze_path: Path) -> dict[str, Any]:
    """Validate own-only schema-2 files; do not open an external baseline."""
    freeze_path = freeze_path.resolve()
    frozen = load(freeze_path)
    if frozen.get("schema_version") != 2 or frozen.get("external_baselines_read") is not False:
        raise ValueError("Require an own-only schema-2 frozen_selection.json")
    report_path = freeze_path.parent / "standalone_results.json"
    root = freeze_path.parents[2]
    manifest_path = root / "manifest.json"
    fixed_path = root / "fixed_1024" / "dataset_results.json"
    protected = {str(freeze_path): digest(freeze_path), str(report_path): frozen["report_sha256"]}
    protected.update({str(Path(p).resolve()): h for p, h in frozen["artifacts"].items()})
    verify_hashes(protected)
    report, manifest, fixed = load(report_path), load(manifest_path), load(fixed_path)
    if report.get("audit_passed") is not True:
        raise ValueError("The selected standalone report was not audited")
    if digest(fixed_path) != manifest["frozen_fixed_json_sha256"]:
        raise ValueError("Frozen fixed inputs changed")
    ids = frozen["asset_ids"]
    if not ids or len(set(ids)) != len(ids) or ids != manifest["asset_ids"]:
        raise ValueError("Frozen and declared asset lists differ")
    if [row["asset_id"] for row in report["assets"]] != ids:
        raise ValueError("Frozen report dropped or reordered an asset")
    if any(row.get("status") != "ok" for row in report["assets"]):
        raise ValueError("Every frozen selected output must exist")
    experiment = fixed.get("experiment", {})
    if (int(experiment.get("sae_samples", 200000)) != PROTOCOL["sae_samples"]
            or int(experiment.get("quality_render_size", 512)) != PROTOCOL["render_size"]):
        raise ValueError("Frozen inputs use a different SAE/render evaluation protocol")
    protected.update({str(manifest_path): digest(manifest_path), str(fixed_path): digest(fixed_path)})
    anchors = {entry["asset_id"]: entry for entry in manifest["anchors"]}
    common = {asset["id"]: asset for asset in fixed["assets"]}
    assets = []
    for row in report["assets"]:
        asset_id = row["asset_id"]
        if Path(asset_id).name != asset_id or asset_id in {".", ".."}:
            raise ValueError("Unsafe asset ID")
        provenance = Path(row["selected_provenance"]).resolve()
        uv_path, quality_path = provenance.parent / "uv.json", provenance.parent / "quality_metrics.json"
        if any(str(p) not in protected for p in (provenance, uv_path, quality_path)):
            raise ValueError(f"{asset_id}: selected artifact is absent from the freeze")
        mesh = Path(anchors[asset_id]["mesh"]).resolve()
        protected[str(mesh)] = anchors[asset_id]["mesh_sha256"]
        quality = load(quality_path)
        if int(quality["sae"]["sample_count"]) != PROTOCOL["sae_samples"]:
            raise ValueError(f"{asset_id}: selected SAE protocol differs")
        ppd = quality.get("flip", {}).get("pixels_per_degree", PROTOCOL["pixels_per_degree"])
        if float(ppd) != PROTOCOL["pixels_per_degree"]:
            raise ValueError(f"{asset_id}: selected FLIP protocol differs")
        asset = common[asset_id]
        texture_value = asset.get("common_input", {}).get("source_texture")
        texture = Path(texture_value).resolve() if texture_value else None
        selected_texture = quality.get("protocol", {}).get("source_texture")
        if (Path(selected_texture).resolve() if selected_texture else None) != texture:
            raise ValueError(f"{asset_id}: selected and common source textures differ")
        if texture:
            protected[str(texture)] = digest(texture)
        document = load(uv_path)
        descriptor = document.get("stored_texture") or document.get("texture_retiling", {}).get("source_stored_texture")
        if descriptor:
            protected[str(Path(descriptor["path"]).resolve())] = descriptor["sha256"]
        atlas_path = Path(quality.get("artifacts", {}).get("atlas", str(quality_path.parent / "quality_atlas.png")))
        if not atlas_path.is_absolute():
            atlas_path = quality_path.parent / atlas_path
        atlas_path = atlas_path.resolve()
        if str(atlas_path) not in protected:
            raise ValueError(f"{asset_id}: evaluated selected RGB8 atlas is not frozen")
        assets.append({"id": asset_id, "mesh": mesh, "source_texture": texture,
                       "input_resolution": int(asset.get("input_resolution", 1024)),
                       "input_texture_texels": int(asset.get("input_texture_texels", int(asset.get("input_resolution", 1024))**2)),
                       "own_uv": uv_path, "own_document": document, "own_row": row,
                       "own_atlas": atlas_path, "mesh_sha256": anchors[asset_id]["mesh_sha256"]})
    verify_hashes(protected)
    return {"freeze": freeze_path, "root": root, "protected": protected, "assets": assets}


def solver_settings(document: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read the selected own solver, or declare the legacy extra control."""
    metadata = document.get("texture_reconstruction_optimization")
    settings = dict(DEFAULT_SOLVER)
    if not metadata:
        return settings, {"settings_source": "declared_default_for_unoptimized_own_output",
                          "extra_control_not_a_matched_own_solver": True,
                          "own_solver_version": None, "defaults_applied": list(settings)}
    required = ("training_domain", "samples_per_axis", "maximum_iterations",
                "relative_tolerance", "regularization", "quantization_passes")
    if any(key not in metadata for key in required):
        raise ValueError("Selected reconstruction lacks replayable solver settings")
    for key in required:
        settings[key] = metadata[key]
    legacy_domain = None
    if settings["training_domain"] == LEGACY_QUADRATURE_LABEL:
        legacy_domain = settings["training_domain"]
        settings["training_domain"] = "quadrature"
    if settings["training_domain"] == "surface":
        settings["training_samples"] = metadata["training_sample_count"]
        settings["training_seed"] = metadata["training_seed"]
    elif settings["training_domain"] != "quadrature":
        raise ValueError("Unknown selected reconstruction domain")
    for key in ("training_samples", "training_seed", "samples_per_axis", "maximum_iterations", "quantization_passes"):
        if not isinstance(settings[key], int):
            raise ValueError(f"Integer solver setting required: {key}")
    if (settings["training_samples"] <= 0 or settings["training_seed"] < 0
            or settings["samples_per_axis"] < 2 or settings["maximum_iterations"] <= 0
            or settings["quantization_passes"] < 0
            or any(not math.isfinite(float(settings[key])) or float(settings[key]) <= 0
                   for key in ("relative_tolerance", "regularization"))):
        raise ValueError("Invalid selected reconstruction settings")
    return settings, {"settings_source": "frozen_own_uv_metadata",
                      "extra_control_not_a_matched_own_solver": False,
                      "own_solver_version": metadata.get("version"),
                      "legacy_training_domain_label": legacy_domain,
                      "defaults_applied": ["training_samples", "training_seed"] if settings["training_domain"] == "quadrature" else []}


def point_bake_document(document: dict[str, Any]) -> dict[str, Any]:
    """Remove only optimized RGB overrides; retain exact carving lineage."""
    result = copy.deepcopy(document)
    result.pop("stored_texture", None)
    result.pop("texture_reconstruction_optimization", None)
    if isinstance(result.get("texture_retiling"), dict):
        result["texture_retiling"].pop("source_stored_texture", None)
    if geometry_sha256(result) != geometry_sha256(document):
        raise AssertionError("Point-bake control changed geometry")
    return result


def baseline_uv_path(baseline_path: Path, asset: dict[str, Any], method: dict[str, Any]) -> Path:
    explicit = method.get("uv_json") or method.get("uv")
    if explicit:
        path = Path(explicit)
        return (path if path.is_absolute() else baseline_path.parent / path).resolve()
    resolved = resolve_source_uv(baseline_path.parent / "assets" / asset["id"], method)
    if resolved is None:
        raise ValueError("xatlas_official has no UV artifact")
    return resolved


def evaluate_variant(document: dict[str, Any], directory: Path, asset: dict[str, Any],
                     reference: Any, input_faces: list) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=False)
    uv_path = directory / "uv.json"
    save_new(uv_path, document)
    geometry = geometry_sha256(document)
    paper = l2_stretch(input_faces, document, asset["input_resolution"])
    quality = evaluate_surface_metrics(
        asset["mesh"], uv_path, input_resolution=asset["input_resolution"],
        input_texture_texels=asset["input_texture_texels"], source_texture_path=asset["source_texture"],
        repeat_manifest_path=None, **PROTOCOL, reference_cache=reference,
        atlas_output=directory / "quality_atlas.png",
        reference_render_output=directory / "quality_reference_render.png",
        test_render_output=directory / "quality_test_render.png", flip_output=directory / "quality_flip_error.png",
    )
    save_new(directory / "paper_metrics.json", paper)
    save_new(directory / "quality_metrics.json", quality)
    return {"status": "evaluated", "uv": str(uv_path), "uv_sha256": digest(uv_path),
            "geometry_sha256": geometry, "paper_metrics": paper, "quality_metrics": quality,
            "atlas_width": int(document["atlas_width"]), "atlas_height": int(document["atlas_height"]),
            "l2_stretch": paper["l2_stretch"], "linf_stretch": paper["linf_stretch"],
            "texture_texels": quality["storage"]["output_texture_texels"],
            "texture_texel_ratio": quality["storage"]["output_to_input_texel_ratio"],
            "occupancy": quality["storage"]["occupancy"], "sae_rgb255": quality["sae"]["sae_rgb255"],
            "flip_mean": quality["flip"]["mean"]}


def run(freeze_path: Path, baseline_path: Path, output: Path,
        asset_ids: list[str] | None = None) -> dict[str, Any]:
    output, baseline_path = output.resolve(), baseline_path.resolve()
    if output.exists():
        raise FileExistsError("Control output must be a new directory")
    context = load_frozen_selection(freeze_path)  # MUST precede the first baseline read.
    assets = context["assets"]
    if asset_ids:
        if len(set(asset_ids)) != len(asset_ids) or set(asset_ids) - {a["id"] for a in assets}:
            raise ValueError("Control assets must be unique frozen selected assets")
        assets = [asset for asset in assets if asset["id"] in asset_ids]
    baseline = load(baseline_path)
    baseline_assets = {asset["id"]: asset for asset in baseline["assets"]}
    protected = context["protected"]
    protected[str(baseline_path)] = digest(baseline_path)
    repository = Path(__file__).resolve().parents[2]
    output.mkdir(parents=True, exist_ok=False)
    result = {"schema_version": 1, "comparison_type": "post_freeze_same_uv_reconstruction_control",
              "frozen_selection": str(context["freeze"]), "frozen_selection_sha256": digest(context["freeze"]),
              "baseline_file": str(baseline_path), "baseline_file_sha256": digest(baseline_path),
              "external_baseline_method": "xatlas_official", "evaluation": dict(PROTOCOL),
              "fitting_defaults": dict(DEFAULT_SOLVER), "solver_version": VERSION,
              "geometry_or_dimensions_optimized": False, "registered_or_fed_back_to_search": False,
              "all_outcomes_retained_without_quality_filtering": True,
              "implementation_hashes": {name: digest(repository / path) for name, path in {
                  "control": "python/tools/evaluate_reconstruction_control.py",
                  "solver": "python/sharedatlas/texture_reconstruction.py",
                  "metrics": "python/sharedatlas/paper_surface_metrics.py",
                  "stored_texture": "python/sharedatlas/stored_texture.py",
                  "stretch": "python/sharedatlas/paper_l2_stretch.py"}.items()},
              "assets": [], "completed": False}
    started = time.perf_counter()

    def checkpoint() -> None:
        result["elapsed_seconds"] = time.perf_counter() - started
        result["protected_input_hashes"] = dict(protected)
        (output / "control_manifest.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")

    checkpoint()
    for asset in assets:
        print(f"control asset={asset['id']} starting", flush=True)
        record: dict[str, Any] = {"asset_id": asset["id"], "variants": [], "status": "running"}
        result["assets"].append(record)
        try:
            verify_hashes(protected)
            other = baseline_assets.get(asset["id"])
            method = next((m for m in (other or {}).get("methods", []) if m.get("id") == "xatlas_official"), None)
            if not other or not method or method.get("status") != "ok":
                raise ValueError("No valid xatlas_official result; this asset remains reported")
            other_hash = other.get("common_input", {}).get("physical_obj_sha256") or other.get("common_input", {}).get("native_obj_sha256")
            if other_hash != asset["mesh_sha256"]:
                raise ValueError("xatlas and own input mesh hashes differ")
            other_texture = other.get("common_input", {}).get("source_texture")
            if other_texture:
                other_texture_path = Path(other_texture).resolve()
                if not asset["source_texture"] or digest(other_texture_path) != digest(asset["source_texture"]):
                    raise ValueError("xatlas and own input textures differ")
            elif asset["source_texture"] is not None:
                raise ValueError("xatlas does not declare the shared source texture")
            baseline_uv = baseline_uv_path(baseline_path, other, method)
            protected[str(baseline_uv)] = digest(baseline_uv)
            x_document = load(baseline_uv)
            if any(x_document.get(key) is not None for key in ("stored_texture", "texture_retiling", "texture_reconstruction_optimization")):
                raise ValueError("Expected an ordinary, unmodified xatlas UV output")
            own = asset["own_document"]
            settings, settings_info = solver_settings(own)
            record.update(own_selected_method_id=asset["own_row"]["selected_method_id"],
                          own_input_uv=str(asset["own_uv"]), own_input_uv_sha256=digest(asset["own_uv"]),
                          baseline_input_uv=str(baseline_uv), baseline_input_uv_sha256=digest(baseline_uv),
                          solver_settings=settings, **settings_info)
            reference = prepare_surface_reference(asset["mesh"], None, PROTOCOL["sae_samples"], PROTOCOL["render_size"], asset["source_texture"])
            input_faces = load_obj_face_uvs(asset["mesh"])
            base = output / asset["id"]
            base.mkdir()
            documents = {"own_frozen": copy.deepcopy(own), "own_point_bake": point_bake_document(own),
                         "xatlas_point_bake": copy.deepcopy(x_document)}
            for role in ROLES:
                try:
                    if role == "xatlas_matched_reconstruction":
                        document = copy.deepcopy(x_document)
                        entries = sorted(document["faces"], key=lambda face: int(face["face"]))
                        if [entry["face"] for entry in entries] != list(range(len(reference.faces))):
                            raise ValueError("xatlas face IDs do not match the input mesh")
                        texture, statistics = fit_rgb8_texture(
                            reference, np.asarray([entry["uv"] for entry in entries]),
                            int(document["atlas_width"]), int(document["atlas_height"]), padding=PROTOCOL["padding"], **settings)
                        png = base / "xatlas_fitted_texture.png"
                        save_rgb8(png, texture)
                        document["stored_texture"] = stored_texture_descriptor(png, document)
                        document["texture_reconstruction_optimization"] = {
                            **statistics, "control_only": True, "source_uv_sha256": digest(baseline_uv),
                            "settings_matched_to_frozen_own_output": not settings_info["extra_control_not_a_matched_own_solver"]}
                    else:
                        document = documents[role]
                    original = own if role.startswith("own_") else x_document
                    if geometry_sha256(document) != geometry_sha256(original):
                        raise AssertionError("Reconstruction control changed geometry or dimensions")
                    variant = evaluate_variant(document, base / role, asset, reference, input_faces)
                    variant["role"] = role
                    if role == "xatlas_matched_reconstruction":
                        variant["reconstruction"] = statistics
                        variant["stored_texture"] = document["stored_texture"]
                    if role == "own_frozen":
                        with Image.open(asset["own_atlas"]) as old, Image.open(Path(variant["quality_metrics"]["artifacts"]["atlas"])) as new:
                            variant["reproduces_frozen_rgb8"] = bool(np.array_equal(np.asarray(old), np.asarray(new)))
                        if not variant["reproduces_frozen_rgb8"]:
                            variant["status"] = "frozen_output_reproduction_mismatch"
                    record["variants"].append(variant)
                except Exception as error:
                    record["variants"].append({"role": role, "status": "failed", "error": f"{type(error).__name__}: {error}"})
                last = record["variants"][-1]
                print(f"control asset={asset['id']} role={role} status={last['status']} "
                      f"SAE={last.get('sae_rgb255')} FLIP={last.get('flip_mean')}", flush=True)
                checkpoint()
            record["status"] = "evaluated" if all(v["status"] == "evaluated" for v in record["variants"]) else "contains_failures"
        except Exception as error:
            record.update(status="failed", error=f"{type(error).__name__}: {error}")
            print(f"control asset={asset['id']} failed: {record['error']}", flush=True)
        checkpoint()
    verify_hashes(protected)
    result["completed"] = True
    result["all_inputs_unchanged"] = True
    result["all_assets_evaluated"] = all(record["status"] == "evaluated" for record in result["assets"])
    checkpoint()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--own-freeze", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asset", action="append")
    args = parser.parse_args()
    result = run(args.own_freeze, args.baseline, args.output, args.asset)
    print(f"{args.output.resolve() / 'control_manifest.json'}; all assets evaluated: {result['all_assets_evaluated']}")
    if not result["all_assets_evaluated"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
