"""QA-only identity proofs for fresh conditioned-search baseline outputs.

Never import this module into the construction/selection process.  References
are frozen from the three old baseline outcomes and their independently measured
raw-input construction runs.  Changed and previously failed outcomes remain real
new outcomes; they never inherit a cost from a different historical output.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import struct
from typing import Any

import numpy as np
from PIL import Image

from sharedatlas.stored_texture import geometry_sha256
from tools.replay_external_baseline_performance import load_source_chart_topology, topology_sha256


REPOSITORY = Path(__file__).resolve().parents[2]
METHODS = ("chameleon_reference", "fastatlas_official_shader_port", "xatlas_official")
CONTROLS = {"boxcutter67": REPOSITORY / "build/experiments/bperf22a",
            "sketchfab64": REPOSITORY / "build/experiments/sbperf25"}
ROW_NUMERIC = ("l2_stretch", "linf_stretch", "texture_texels", "texture_texel_ratio",
    "sae_rgb255", "flip_mean", "occupancy", "atlas_width", "atlas_height", "stored_charts",
    "physical_charts", "minimum_gutter_px", "flip_count", "degenerate_3d_count", "degenerate_uv_count",
    "geometric_self_overlap_pair_count", "inter_chart_overlap_pixels", "out_of_bounds_pixels",
    "cropped_atlas_width", "cropped_atlas_height", "cropped_texture_texels", "cropped_texture_texel_ratio",
    "cropped_occupancy", "minimum_chart_texel_scale", "maximum_chart_texel_scale",
    "texture_uncompressed_rgb8_bytes", "compression_ratio")


class ReferenceIntegrityError(ValueError):
    """Historical proof bytes or their frozen semantic payload changed."""


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _payload_digest(reference: dict) -> str:
    payload = {key: value for key, value in reference.items() if key != "reference_sha256"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _assert_hashes(hashes: dict[str, str]) -> None:
    for name, expected in hashes.items():
        path = Path(name)
        if not path.is_file() or digest(path) != expected:
            raise ReferenceIntegrityError(f"Frozen baseline reference changed: {path}")


def _bind(target: dict[str, str], path: Path, expected: str | None = None) -> None:
    path = path.resolve()
    actual = digest(path)
    if expected is not None and actual != expected:
        raise ReferenceIntegrityError(f"Measured baseline lock differs: {path}")
    if str(path) in target and target[str(path)] != actual:
        raise ReferenceIntegrityError(f"Conflicting frozen baseline hashes: {path}")
    target[str(path)] = actual


def _dataset(dataset: str) -> str:
    token = dataset.lower().replace("-", "").replace("_", "")
    aliases = {"boxcutter": "boxcutter67", "boxcutter67": "boxcutter67",
               "sketchfab": "sketchfab64", "sketchfab64": "sketchfab64"}
    if token not in aliases:
        raise ValueError(f"Unknown dataset: {dataset}")
    return aliases[token]


def _one(rows: list, *, description: str, **identity: Any) -> dict:
    selected = [row for row in rows if all(row.get(key) == value for key, value in identity.items())]
    if len(selected) != 1:
        raise ReferenceIntegrityError(f"Expected exactly one {description}: {identity}")
    return selected[0]


def _png(path: Path) -> tuple[dict, np.ndarray]:
    with path.open("rb") as stream:
        header = stream.read(33)
    if (len(header) != 33 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR"
            or header[24] != 8 or header[25] != 2):
        raise ValueError("Actual texture must have RGB8 PNG IHDR, not a converted palette/alpha/16-bit image")
    width, height = struct.unpack(">II", header[16:24])
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != (width, height):
            raise ValueError("PNG decoding mode/dimensions differ from RGB8 IHDR")
        pixels = np.asarray(image).copy()
    return {"width": width, "height": height, "bit_depth": 8, "color_type": 2}, pixels


def _performance(report: dict) -> dict:
    if (report.get("measurement_complete") is not True or report.get("sample_interval_seconds") != .1
            or report.get("common_quality_reporting_inside_algorithm") is not False
            or report.get("old_uv_or_pixels_read_for_construction") is not False
            or report.get("unrelated_fitting_solver_imported") is not False
            or not report.get("processes")):
        raise ReferenceIntegrityError("Measured construction scope or completeness is invalid")
    values = [report.get("sampled_tree_peak_working_set_mib")]
    values.extend(process.get("native_peak_working_set_mib") for process in report["processes"])
    runtime, peak = report.get("runtime_seconds"), report.get("peak_memory_mb")
    if (not all(isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value) and value > 0 for value in [runtime, peak, *values])
            or not math.isclose(peak, max(values), rel_tol=0., abs_tol=1e-12)):
        raise ReferenceIntegrityError("Construction time or sampled-tree/native-peak floor is invalid")
    return {"runtime_seconds": runtime, "peak_memory_mb": peak, "memory_unit": "MiB",
        "measurement_complete": True, "sample_interval_seconds": .1,
        "sampled_tree_peak_working_set_mib": values[0],
        "largest_individual_native_peak_mib": max(values[1:]),
        "maximum_observed_sample_gap_seconds": report.get("maximum_observed_sample_gap_seconds"),
        "scope": report.get("construction_scope"),
        "source": "actual independently measured performance.json, never the legacy baseline row time"}


def _number_equal(actual: Any, expected: Any) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return actual is expected
    if not isinstance(actual, (int, float)) or not isinstance(expected, (int, float)):
        return False
    if not math.isfinite(actual) or not math.isfinite(expected):
        return False
    if isinstance(expected, int):
        return isinstance(actual, int) and actual == expected
    return math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-8)


def _numeric_tree(document: Any, prefix: str = "") -> dict[str, int | float]:
    result = {}
    if isinstance(document, dict):
        for key, value in document.items():
            result.update(_numeric_tree(value, f"{prefix}.{key}" if prefix else key))
    elif isinstance(document, (int, float)) and not isinstance(document, bool):
        result[prefix] = document
    return result


def _actual_summary_errors(row: dict, quality: dict, document: dict, header: dict, png: Path) -> list[str]:
    """Cross-check each report against its own atlas, not another PNG codec."""
    errors = []
    width, height = int(document["atlas_width"]), int(document["atlas_height"])
    texels = width * height
    storage = quality.get("storage", {})
    denominator = storage.get("input_texture_texels")
    covered = storage.get("unique_covered_pixels")
    if header["width"] != width or header["height"] != height:
        errors.append("IHDR_vs_UV_dimensions")
    if (not isinstance(denominator, int) or isinstance(denominator, bool) or denominator <= 0
            or not isinstance(covered, int) or isinstance(covered, bool) or not 0 <= covered <= texels):
        errors.append("invalid_storage_denominator_or_coverage")
        return errors
    expected = {"row.atlas_width": width, "row.atlas_height": height,
        "row.texture_texels": texels, "row.texture_texel_ratio": texels / denominator,
        "row.occupancy": covered / texels, "row.texture_uncompressed_rgb8_bytes": 3 * texels,
        "row.texture_png_bytes": png.stat().st_size,
        "row.sae_rgb255": quality.get("sae", {}).get("sae_rgb255"),
        "row.flip_mean": quality.get("flip", {}).get("mean"),
        "storage.output_texture_texels": texels, "storage.output_to_input_texel_ratio": texels / denominator,
        "storage.occupancy": covered / texels, "storage.compression_ratio": 1 - texels / denominator,
        "storage.input_uncompressed_rgb8_bytes": 3 * denominator,
        "storage.output_uncompressed_rgb8_bytes": 3 * texels,
        "storage.encoded_png_bytes": png.stat().st_size}
    actual = {**{f"row.{key}": value for key, value in row.items()},
              **{f"storage.{key}": value for key, value in storage.items()}}
    for name, value in expected.items():
        if name in actual and not _number_equal(actual[name], value):
            errors.append(name)
    return errors


def freeze_references(dataset: str, asset_id: str) -> dict:
    """Freeze QA-only evidence for all three outcomes, including old failures."""
    dataset = _dataset(dataset)
    control = CONTROLS[dataset].resolve()
    manifest_path = control / "frozen_manifest.json"
    manifest = load(manifest_path)
    frozen = manifest["artifacts"]
    common = {}
    _bind(common, manifest_path)
    for name in ("configuration.json", "summary.json", "lock.json"):
        path = control / name
        if str(path) not in frozen:
            raise ReferenceIntegrityError(f"Control file was not frozen: {path}")
        _bind(common, path, frozen[str(path)])
    config, summary = load(control / "configuration.json"), load(control / "summary.json")
    if not (summary.get("all_66_same_output_verified") is True or summary.get("all_68_same_output_verified") is True):
        raise ReferenceIntegrityError("Measured baseline cohort did not complete exact-output QA")
    original_path = Path(config["original_dataset"]).resolve()
    _bind(common, original_path, config["original_dataset_sha256"])
    asset = _one(load(original_path)["assets"], description="original input", id=asset_id)
    mesh = Path(asset["mesh"]).resolve()
    _bind(common, mesh)
    failure_map = {}
    if config.get("original_failures"):
        failure_path = Path(config["original_failures"]).resolve()
        _bind(common, failure_path, frozen.get(str(failure_path)))
        failure_map = {(row["asset_id"], row["method"]): row for row in load(failure_path)["failures"]}
    bundle = {"schema_version": 1, "qa_only": True, "dataset": dataset, "asset_id": asset_id,
              "mesh": str(mesh), "mesh_sha256": digest(mesh), "methods": {}, "reference_files": dict(common)}
    for method in METHODS:
        row = _one(asset["methods"], description="original baseline outcome", id=method)
        hashes = dict(common)
        reference = {"schema_version": 1, "qa_only": True, "dataset": dataset, "asset_id": asset_id,
            "method": method, "reference_status": row.get("status"), "old_row": copy.deepcopy(row),
            "mesh": str(mesh), "mesh_sha256": digest(mesh), "measured_construction": None,
            "reference_files": hashes}
        if row.get("status") != "ok":
            reference["original_failure"] = copy.deepcopy(failure_map.get((asset_id, method), row))
        else:
            entry = _one(config["plans"], description="measured construction plan", asset_id=asset_id, method=method)
            plan_path = Path(entry["plan"]).resolve()
            _bind(hashes, plan_path, entry["plan_sha256"])
            if frozen.get(str(plan_path)) != entry["plan_sha256"]:
                raise ReferenceIntegrityError("Measured plan is outside its frozen cohort")
            plan = load(plan_path)
            if plan["mesh_sha256"] != digest(mesh):
                raise ReferenceIntegrityError("Measured baseline input mesh changed")
            for name, expected in plan["reference_files"].items():
                _bind(hashes, Path(name), expected)
            worker = control / "w" / f"{entry['index']:02d}"
            worker_manifest = worker / "frozen_manifest.json"
            qa_path = control / "q" / f"{entry['index']:02d}.json"
            for path in (worker_manifest, qa_path):
                if str(path) not in frozen:
                    raise ReferenceIntegrityError("Measured worker/proof was not frozen")
                _bind(hashes, path, frozen[str(path)])
            built = load(worker_manifest)
            for name, expected in built["artifacts"].items():
                if frozen.get(name) != expected:
                    raise ReferenceIntegrityError("Worker artifact differs from cohort freeze")
                _bind(hashes, Path(name), expected)
            qa = load(qa_path)
            if (qa.get("same_output_verified") is not True or qa.get("measurement_complete") is not True
                    or qa.get("asset_id") != asset_id or qa.get("method") != method):
                raise ReferenceIntegrityError("Independent measured-output proof is invalid")
            performance_path = Path(built["performance"]).resolve()
            performance = load(performance_path)
            cost = _performance(performance)
            if performance.get("asset_id") != asset_id or performance.get("method") != method:
                raise ReferenceIntegrityError("Measured process identity differs")
            for key in ("runtime_seconds", "peak_memory_mb"):
                if not _number_equal(qa.get(key), cost[key]):
                    raise ReferenceIntegrityError("Measured QA and process costs disagree")
            old_uv, measured_uv = Path(plan["original"]["uv"]), Path(built["output_uv"])
            old_png, measured_png = Path(plan["original"]["png"]), Path(built["output_png"])
            original_document, measured_document = load(old_uv), load(measured_uv)
            faces, partition = load_source_chart_topology(mesh)
            topology_options = dict(mesh_faces=faces, source_partition=partition,
                allow_implicit_identity=plan["original"].get("canonical_identity_permitted", False),
                expected_chart_count=plan["original"]["chart_count"])
            if (geometry_sha256(original_document) != geometry_sha256(measured_document)
                    or topology_sha256(original_document, **topology_options) != topology_sha256(measured_document, **topology_options)):
                raise ReferenceIntegrityError("Actual measured geometry/physical partition differs from original")
            old_header, old_pixels = _png(old_png)
            measured_header, measured_pixels = _png(measured_png)
            if old_header != measured_header or not np.array_equal(old_pixels, measured_pixels):
                raise ReferenceIntegrityError("Actual measured RGB8 differs from original")
            if _actual_summary_errors(row, load(Path(row["quality_metrics"])), original_document, old_header, old_png):
                raise ReferenceIntegrityError("Original quality/storage report differs from its own actual atlas")
            reference.update(original_uv=str(old_uv.resolve()), measured_uv=str(measured_uv.resolve()),
                original_png=str(old_png.resolve()), measured_png=str(measured_png.resolve()),
                original_quality=str(Path(row["quality_metrics"]).resolve()),
                canonical_identity_permitted=topology_options["allow_implicit_identity"],
                chart_count=plan["original"]["chart_count"],
                measured_plan=str(plan_path), measured_qa=str(qa_path), measured_performance=str(performance_path),
                measured_construction={**cost, "performance_path": str(performance_path),
                    "performance_sha256": digest(performance_path)})
        reference["reference_sha256"] = _payload_digest(reference)
        bundle["methods"][method] = reference
        bundle["reference_files"].update(hashes)
    return bundle


def _resolve(path: str, parent: Path) -> Path:
    value = Path(path)
    return value.resolve() if value.is_absolute() else (parent / value).resolve()


def _normalized_command(command: list[str]) -> list[str]:
    result = list(map(str, command))
    result[0] = "<measured-evaluator>"
    for flag in ("--mesh", "--output", "--uv-output", "--diagnostic-output"):
        if result.count(flag) != 1 or result.index(flag) + 1 == len(result):
            raise ValueError(f"Construction command has no unique {flag}")
        result[result.index(flag) + 1] = f"<{flag}>"
    return result


def compare_fresh_baseline(row: dict, reference: dict, mesh: Path | str) -> dict:
    """Compare a real fresh outcome; discrepancies never replace/drop it.

    Only reference tampering/inconsistency raises. Missing or changed fresh
    artifacts are a preserved comparison failure with no inherited cost.
    Integer fields match exactly; floating reports use abs1e-8/rel1e-9.
    """
    if "methods" in reference:
        bundle = reference
        if row.get("id") not in bundle["methods"]:
            _assert_hashes(bundle["reference_files"])
            return {"asset_id": bundle["asset_id"], "method": row.get("id"),
                "fresh_status": row.get("status"), "reference_status": None,
                "fresh_result": copy.deepcopy(row), "comparison_status": "unknown_baseline_method",
                "all_exact": False, "reuse_construction_cost": None,
                "differences": ["no_historical_method_reference"], "fresh_outcome_preserved": True}
        reference = bundle["methods"][row["id"]]
    if reference.get("reference_sha256") != _payload_digest(reference):
        raise ReferenceIntegrityError("Frozen reference semantic payload changed")
    _assert_hashes(reference["reference_files"])
    mesh = Path(mesh).resolve()
    if not mesh.is_file() or digest(mesh) != reference["mesh_sha256"]:
        raise ReferenceIntegrityError("QA raw mesh differs from frozen input")
    result = {"asset_id": reference["asset_id"], "method": row.get("id"),
        "fresh_status": row.get("status"), "reference_status": reference["reference_status"],
        "fresh_result": copy.deepcopy(row), "original_result": copy.deepcopy(reference["old_row"]),
        "status_equal": row.get("status") == reference["reference_status"],
        "output_equal": False, "quality_equal": False, "all_exact": False,
        "reuse_construction_cost": None, "differences": [], "fresh_files": {},
        "reference_sha256": reference["reference_sha256"], "fresh_outcome_preserved": True}
    if row.get("id") != reference["method"]:
        result["differences"].append("method_identity")
        return result
    if row.get("status") != "ok" or reference["reference_status"] != "ok":
        result["comparison_status"] = ("new_valid_output" if row.get("status") == "ok" else
            "matching_nonvalid_status" if result["status_equal"] else "changed_status")
        if not result["status_equal"]:
            result["differences"].append("status_changed")
        return result
    try:
        quality_path = Path(row.get("quality_metrics") or row.get("quality_metrics_path") or "").resolve()
        quality = load(quality_path)
        provenance_path = Path(row.get("provenance") or "").resolve()
        provenance = load(provenance_path)
        uv_path = Path(row.get("uv_path") or row.get("uv") or provenance_path.parent / "uv.json").resolve()
        png_path = _resolve(quality["artifacts"]["atlas"], quality_path.parent)
        if uv_path in (Path(reference["original_uv"]), Path(reference["measured_uv"])) or png_path in (
                Path(reference["original_png"]), Path(reference["measured_png"])):
            result["differences"].append("fresh_artifact_points_to_historical_reference")
        document = load(uv_path)
        expected_document = load(Path(reference["measured_uv"]))
        faces, partition = load_source_chart_topology(mesh)
        options = dict(mesh_faces=faces, source_partition=partition,
            allow_implicit_identity=reference["canonical_identity_permitted"], expected_chart_count=reference["chart_count"])
        if geometry_sha256(document) != geometry_sha256(expected_document):
            result["differences"].append("geometry")
        try:
            if topology_sha256(document, **options) != topology_sha256(expected_document, **options):
                result["differences"].append("physical_partition_or_correspondence")
        except ValueError as error:
            result["differences"].append(f"physical_partition_or_correspondence: {error}")
        header, pixels = _png(png_path)
        expected_header, expected_pixels = _png(Path(reference["measured_png"]))
        if header != expected_header or header["width"] != document["atlas_width"] or header["height"] != document["atlas_height"]:
            result["differences"].append("dimensions_or_IHDR")
        if not np.array_equal(pixels, expected_pixels):
            result["differences"].append("RGB8_pixels")
        result["png_bytes_equal"] = png_path.stat().st_size == Path(reference["measured_png"]).stat().st_size
        output_differences = list(result["differences"])
        expected_quality = load(Path(reference["original_quality"]))
        numeric = {f"row.{key}": value for key, value in reference["old_row"].items() if key in ROW_NUMERIC}
        fresh_numeric = {f"row.{key}": value for key, value in row.items() if key in ROW_NUMERIC}
        for section in ("storage", "sae", "flip", "protocol"):
            numeric.update(_numeric_tree(expected_quality.get(section, {}), f"quality.{section}"))
            fresh_numeric.update(_numeric_tree(quality.get(section, {}), f"quality.{section}"))
        # Codec serialization length is checked against each report's actual
        # file below, but different PNG encodings are not different RGB8/texel
        # allocations and are intentionally not a cross-output equality gate.
        numeric.pop("quality.storage.encoded_png_bytes", None)
        fresh_numeric.pop("quality.storage.encoded_png_bytes", None)
        for name, expected in numeric.items():
            if name not in fresh_numeric or not _number_equal(fresh_numeric[name], expected):
                result["differences"].append(f"numeric:{name}")
        result["differences"].extend(f"actual_summary:{name}" for name in
            _actual_summary_errors(row, quality, document, header, png_path))
        result["output_equal"], result["quality_equal"] = not output_differences, not any(
            value.startswith(("numeric:", "actual_summary:")) for value in result["differences"])
        plan = load(Path(reference["measured_plan"]))
        if (_normalized_command(provenance["command"]) != _normalized_command(plan["command"])
                or provenance.get("implementations", {}).get("sharedatlas_eval") != plan["evaluator_sha256"]
                or provenance.get("source_texture_sha256") != plan.get("source_texture_sha256")
                or digest(Path(provenance["command"][provenance["command"].index("--mesh") + 1])) != reference["mesh_sha256"]):
            result["differences"].append("construction_parameters_or_implementation")
        for path in (quality_path, provenance_path, uv_path, png_path):
            result["fresh_files"][str(path)] = digest(path)
        result["all_exact"] = not result["differences"]
        result["comparison_status"] = "exact_valid_output" if result["all_exact"] else "changed_valid_output"
        if result["all_exact"]:
            cost = _performance(load(Path(reference["measured_performance"])))
            result["reuse_construction_cost"] = {**reference["measured_construction"], **cost}
    except ReferenceIntegrityError:
        raise
    except Exception as error:
        result["comparison_status"] = "fresh_evidence_unavailable_or_invalid"
        result["differences"].append(f"fresh_evidence:{type(error).__name__}: {error}")
    return result
