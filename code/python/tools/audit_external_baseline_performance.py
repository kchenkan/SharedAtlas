"""Independent read-only audit/aggregation of the completed bperf22 replay."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np
from PIL import Image


def audit(root: Path) -> dict:
    def load(path):
        return json.loads(Path(path).read_text(encoding="utf-8"))

    observed_hashes = {}

    def digest(path):
        path = str(Path(path).resolve())
        if path not in observed_hashes:
            observed_hashes[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        return observed_hashes[path]

    def verify_files(values):
        for path, expected in values.items():
            if digest(path) != expected:
                raise ValueError(f"Bound artifact changed: {path}")

    config, lock, summary, frozen = [load(root / name) for name in (
        "configuration.json", "lock.json", "summary.json", "frozen_manifest.json")]
    verify_files(frozen["artifacts"])
    verify_files({**lock["algorithm_inputs"], **lock["implementations"], **lock["snapshots"]})
    if digest(config["original_dataset"]) != config["original_dataset_sha256"]:
        raise ValueError("Original quality dataset changed")
    if config["workers"] != 2 or config["blas_threads_per_worker"] != 2 or config["sample_interval_seconds"] != .1:
        raise ValueError("Resource protocol changed")
    if not summary["all_66_same_output_verified"] or len(config["plans"]) != 66:
        raise ValueError("No partial cohort means")
    records = []
    different_uv_encodings = 0
    different_png_encodings = 0
    for entry in config["plans"]:
        plan = load(entry["plan"])
        verify_files(plan["reference_files"])
        if digest(plan["mesh"]) != plan["mesh_sha256"]:
            raise ValueError("Raw mesh changed")
        worker = root / "w" / f"{entry['index']:02d}"
        verify_files(load(worker / "frozen_manifest.json")["artifacts"])
        proof = load(root / "q" / f"{entry['index']:02d}.json")
        performance = load(worker / "performance.json")
        if not proof["same_output_verified"] or not performance["measurement_complete"]:
            raise ValueError("A failed output entered an aggregate")
        old = load(plan["original"]["uv"])
        new = load(worker / "uv.json")
        if (old["atlas_width"], old["atlas_height"]) != (new["atlas_width"], new["atlas_height"]):
            raise ValueError("Atlas dimensions differ")
        old_faces = {face["face"]: face["uv"] for face in old["faces"]}
        new_faces = {face["face"]: face["uv"] for face in new["faces"]}
        if old_faces != new_faces:
            raise ValueError("Actual per-physical-face UV geometry differs")
        if not proof["topology_sha256_matches"]:
            raise ValueError("Source chart partition or canonical correspondence differs")
        with Image.open(plan["original"]["png"]) as original_image, Image.open(worker / "atlas.png") as new_image:
            if original_image.mode != "RGB" or new_image.mode != "RGB" or not np.array_equal(np.asarray(original_image), np.asarray(new_image)):
                raise ValueError("Actual RGB8 pixels differ")
        expected_peak = max(performance["sampled_tree_peak_working_set_mib"],
            *[process["native_peak_working_set_mib"] for process in performance["processes"]])
        if not math.isclose(expected_peak, performance["peak_memory_mb"], rel_tol=0, abs_tol=1e-12):
            raise ValueError("Published tree/native-peak-floor memory is inconsistent")
        if (performance["sample_interval_seconds"] != .1
                or performance["common_quality_reporting_inside_algorithm"] is not False
                or performance["unrelated_fitting_solver_imported"] is not False
                or performance["old_uv_or_pixels_read_for_construction"] is not False):
            raise ValueError("Construction measurement scope changed")
        for key in ("runtime_seconds", "peak_memory_mb"):
            if proof[key] != performance[key]:
                raise ValueError("QA and actual measured performance differ")
        different_uv_encodings += not proof["uv_file_byte_equal"]
        different_png_encodings += not proof["png_file_byte_equal"]
        records.append({"asset_id": plan["asset_id"], "method": plan["method"],
            "runtime_seconds": performance["runtime_seconds"], "peak_memory_mb": performance["peak_memory_mb"],
            "maximum_observed_sample_gap_seconds": performance["maximum_observed_sample_gap_seconds"]})
    means = []
    for method in config["methods"]:
        rows = [row for row in records if row["method"] == method]
        if len(rows) != 22 or sorted(row["asset_id"] for row in rows) != config["asset_ids"]:
            raise ValueError("Method omitted or duplicated an asset")
        result = {"method": method, "n": 22,
            "runtime_seconds": statistics.fmean(row["runtime_seconds"] for row in rows),
            "peak_memory_mb": statistics.fmean(row["peak_memory_mb"] for row in rows),
            "maximum_observed_sample_gap_seconds": max(row["maximum_observed_sample_gap_seconds"] for row in rows)}
        stored = next(row for row in summary["methods"] if row["method"] == method)
        if any(result[key] != stored[key] for key in result):
            raise ValueError("Independent per-case aggregation differs from the cohort summary")
        means.append(result)
    return {"audit_passed": True, "independently_checked_cases": len(records),
        "unique_artifact_hashes_verified": len(observed_hashes), "method_means": means,
        "actual_physical_face_uvs_identical": 66, "actual_rgb8_pixels_identical": 66,
        "topology_partition_count_correspondence_verified": 66,
        "uv_file_encoding_differences_only": different_uv_encodings,
        "png_file_encoding_differences_only": different_png_encodings,
        "frozen_manifest_sha256": digest(root / "frozen_manifest.json"),
        "original_quality_dataset_sha256": digest(config["original_dataset"]),
        "current_evaluator_sha256": digest(Path(__file__).resolve().parents[2] / "build_fill/sharedatlas_eval.exe"),
        "construction_scope": config["scope"], "workers": 2, "blas_threads_per_worker": 2,
        "sampling_target_seconds": .1, "memory_unit": "MiB",
        "memory": "maximum sampled simultaneous algorithm-tree working set with largest exact per-process native-peak floor",
        "old_quality_results_modified": False, "timings_corrected_by_overhead_factor": False}


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    report = audit(root)
    with (root / "independent_aggregate_audit.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report, indent=2))
