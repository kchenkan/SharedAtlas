"""Native-only publication QA of frozen analytical-certificate exposures.

Never reruns atlas construction, packing, texture generation, quality metrics,
or selection. Preserves all legacy artifacts and outcomes. A separately
authorized serial native window is required for the22 unmeasured fixed outputs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CONTROL = ROOT / "build/experiments/lnqa"
SOURCE_PLAN = ROOT / "build/experiments/legacy_selected_native_qa_plan_20261031/plan.json"
VERSION = "legacy-immutable-selected-native-only-qa-v1"
ZERO_COUNTS = ("degenerate_3d_count", "degenerate_uv_count", "flip_count",
    "geometric_self_overlap_pair_count", "self_overlap_pixels", "inter_chart_overlap_pixels", "out_of_bounds_pixels")
IMPLEMENTATIONS = ("python/tools/validate_legacy_selected_native.py",
    "python/tests/test_validate_legacy_selected_native.py",
    "build/experiments/legacy_selected_native_qa_plan_20261031/prepare_readonly_plan.py",
    "cpp/src/cli_main.cpp", "cpp/src/raster_validator.cpp", "build_fill/sharedatlas_eval.exe")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def status(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2)+"\n", encoding="utf-8")
    temporary.replace(path)


def assert_hashes(mapping: dict[str, str]) -> None:
    for path, expected in mapping.items():
        if not Path(path).is_file() or sha(Path(path)) != expected:
            raise ValueError(f"Frozen legacy QA input changed: {path}")


def prepare(control: Path = CONTROL, source_plan: Path = SOURCE_PLAN) -> None:
    if control.resolve() != CONTROL or control.exists():
        raise FileExistsError("Use the fresh declared lnqa root, preserving previous attempts")
    plan = load(source_plan)
    if (plan.get("total_selected_exposures") != 28 or plan.get("new_native_calls_minimum") != 22
            or plan.get("existing_native_exact_payload_evidence") != 6
            or len(plan.get("cases", [])) != 28 or {row["index"] for row in plan["cases"]} != set(range(28))
            or sum(row["new_native_call_required"] for row in plan["cases"]) != 22):
        raise ValueError("Retain every declared17Box+5Sketchfixed+6Sketchsize exposure")
    assert_hashes(plan["frozen_plan_inputs"])
    control.mkdir(parents=True)
    (control / "snapshot").mkdir()
    snapshot = control / "source_plan_snapshot.json"
    shutil.copy2(source_plan, snapshot)
    config = {"version": VERSION, "source_plan": str(source_plan), "source_plan_sha256": sha(source_plan),
        "cases": plan["cases"], "native_protocol": plan["native_protocol"], "attempted_n": 28,
        "new_native_n": 22, "existing_evidence_n": 6, "workers": 1,
        "gutter_px": 4, "native_timeout_seconds": 600,
        "scope": "Native final validation of immutable old selected UV only. No atlas construction, search, texture changes, render, SAE/FLIP or performance measurement.",
        "old_statuses_modified": False, "failed_and_inconclusive_retained": True}
    save(control / "configuration.json", config)
    watched = {**plan["frozen_plan_inputs"], str(source_plan): sha(source_plan),
        str(snapshot): sha(snapshot), str(control / "configuration.json"): sha(control / "configuration.json")}
    implementations, snapshots = {}, {}
    for index, relative in enumerate(IMPLEMENTATIONS):
        original, copy = ROOT / relative, control / "snapshot" / f"{index:02d}_{Path(relative).name}"
        shutil.copy2(original, copy)
        implementations[str(original)], snapshots[str(copy)] = sha(original), sha(copy)
    save(control / "lock.json", {"watched_inputs": watched, "implementations": implementations, "snapshots": snapshots})
    status(control / "progress.json", {"state": "prepared_not_authorized", "completed": 0, "total": 28})


def classify_certificate(certificate: dict, document: dict, *, returncode: int | None = None) -> str:
    required = (*ZERO_COUNTS, "valid", "raster_valid", "geometry_out_of_bounds", "requested_gutter_px",
        "minimum_gutter_px", "unique_covered_pixels", "atlas_width", "atlas_height", "triangle_count", "canonical_triangle_count")
    if any(key not in certificate for key in required):
        raise ValueError("Incomplete native final certificate")
    width, height = document["atlas_width"], document["atlas_height"]
    if (certificate["atlas_width"] != width or certificate["atlas_height"] != height
            or certificate["triangle_count"] != len(document["faces"])
            or certificate["canonical_triangle_count"] != len(document["faces"])
            or certificate["requested_gutter_px"] != 4):
        raise ValueError("Certificate does not bind actual cropped UVdimensions/faces/gutter4")
    for key in ZERO_COUNTS:
        if type(certificate[key]) is not int or certificate[key] < 0:
            raise ValueError("Malformed native error counts")
    covered, gap = certificate["unique_covered_pixels"], certificate["minimum_gutter_px"]
    if (type(covered) is not int or not 0 <= covered <= width * height
            or type(gap) not in (int, float) or not math.isfinite(gap) or gap < 0
            or any(type(certificate[key]) is not bool for key in ("valid", "raster_valid", "geometry_out_of_bounds"))):
        raise ValueError("Malformed native raster fields")
    passed = (certificate["valid"] and certificate["raster_valid"] and not certificate["geometry_out_of_bounds"]
        and gap >= 4 and all(certificate[key] == 0 for key in ZERO_COUNTS))
    if returncode is not None and returncode != (0 if passed else 2):
        raise ValueError("Native exit status contradicts complete final certificate")
    return "native_g4_valid" if passed else "native_selected_output_rejected"


def evaluate(config: dict, row: dict, directory: Path, *, run_native=subprocess.run) -> dict:
    directory.mkdir(parents=True, exist_ok=False)
    assert_hashes(row["source_files"])
    document = load(Path(row["uv"]))
    result = {"index": row["index"], "dataset": row["dataset"], "legacy_mode": row["legacy_mode"],
        "asset_id": row["asset_id"], "original_status": row["original_status_unchanged"],
        "original_status_modified": False, "algorithm_or_quality_rerun": False,
        "new_method_performance_measured": False, "status": "native_validation_inconclusive",
        "new_native_attempt_executed": False,
        "same_selected_uv_sha256": row["uv_sha256"], "actual_uv_dimensions": row["actual_uv_dimensions"],
        "reported_allocation_dimensions": row["reported_allocation_dimensions"], "existing_evidence_reused": False}
    try:
        evidence = row["existing_native_evidence"]
        if evidence is not None:
            certificate_path = Path(evidence["source_native_certificate"])
            if sha(certificate_path) != evidence["source_native_certificate_sha256"]:
                raise ValueError("Bound existing actual native certificate changed")
            certificate = load(certificate_path)
            result.update(existing_evidence_reused=True, native_semantic_binding=evidence,
                status=classify_certificate(certificate, document), certificate=certificate,
                certificate_path=str(certificate_path), certificate_sha256=sha(certificate_path))
        else:
            uv = directory / "uv.json"
            shutil.copy2(row["uv"], uv)
            if sha(uv) != row["uv_sha256"]:
                raise ValueError("Unchanged short-path UV copy does not match immutable source")
            certificate_path = directory / "native.json"
            protocol = config["native_protocol"]
            command = [protocol["executable"], "--mesh", row["mesh"], "--gutter", "4",
                "--validate-packed-uv", str(uv), "--diagnostic-output", str(certificate_path)]
            save(directory / "attempt.json", {"command": command, "timeout_seconds": 600,
                "single_native_attempt": True, "immutable_uv_sha256": row["uv_sha256"]})
            begun = time.perf_counter()
            try:
                result["new_native_attempt_executed"] = True
                completed = run_native(command, cwd=ROOT, capture_output=True, text=True,
                    encoding="utf-8", errors="replace", timeout=600, check=False)
            finally:
                result["QA_wall_seconds_not_method_cost"] = time.perf_counter()-begun
            save(directory / "execution.json", {"command": command, "returncode": completed.returncode,
                "stdout": completed.stdout, "stderr": completed.stderr, "timeout_seconds": 600})
            if completed.returncode not in (0, 2) or not certificate_path.is_file():
                raise ValueError("Native validation did not produce a complete final diagnostic")
            certificate = load(certificate_path)
            result.update(status=classify_certificate(certificate, document, returncode=completed.returncode),
                certificate=certificate, certificate_path=str(certificate_path), certificate_sha256=sha(certificate_path))
            if sha(uv) != row["uv_sha256"]:
                raise ValueError("Native validation mutated the selected UV input")
    except Exception as error:
        result.update(status="native_validation_inconclusive", error=f"{type(error).__name__}: {error}")
    assert_hashes(row["source_files"])
    save(directory / "result.json", result)
    return result


def freeze(control: Path, summary: dict) -> None:
    save(control / "summary.json", summary)
    status(control / "progress.json", {"state": "completed_native_only_QA_frozen", "completed": 28, "total": 28})
    artifacts = {str(path): sha(path) for path in control.rglob("*") if path.is_file()
        and path.name not in ("progress.json", "progress.tmp", "frozen_manifest.json")}
    save(control / "frozen_manifest.json", {"artifacts": artifacts, "old_artifacts_modified": False,
        "no_atlas_search_or_quality_or_performance_rerun": True, "mutable_progress_excluded": True})


def run(control: Path, *, ack_native_window: bool) -> None:
    if not ack_native_window:
        raise ValueError("A separate root-authorized serial native QA window is required")
    lock, config = load(control / "lock.json"), load(control / "configuration.json")
    assert_hashes({path: expected for mapping in lock.values() for path, expected in mapping.items()})
    authorization = load(control / "execution_authorization.json")
    if authorization.get("root_approved") is not True or authorization.get("configuration_sha256") != sha(control / "configuration.json"):
        raise ValueError("Root authorization must bind the reviewed exact configuration hash")
    save(control / "started.json", {"single_run": True, "scope": config["scope"]})
    results = []
    for row in config["cases"]:
        results.append(evaluate(config, row, control / f"q{row['index']:02d}"))
        status(control / "progress.json", {"state": "running_native_only_QA", "completed": len(results), "total": 28})
    assert_hashes({path: expected for mapping in lock.values() for path, expected in mapping.items()})
    groups = {}
    for row in results:
        key = row["dataset"] + "/" + row["legacy_mode"]
        groups.setdefault(key, Counter())[row["status"]] += 1
    summary = {"version": VERSION, "attempted_exposures": 28, "declared_new_native_cases": 22,
        "actual_new_native_attempts": sum(row["new_native_attempt_executed"] for row in results),
        "existing_native_evidence_bindings": 6, "old_statuses_and_artifacts_unchanged": True,
        "algorithm_quality_and_method_costs_not_rerun_or_replaced": True,
        "outcome_counts": dict(Counter(row["status"] for row in results)),
        "counts_by_dataset_mode": {key: dict(value) for key, value in groups.items()}, "results": results}
    freeze(control, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--control", type=Path, default=CONTROL)
    parser.add_argument("--ack-native-window", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.control.resolve())
    else:
        run(args.control.resolve(), ack_native_window=args.ack_native_window)


if __name__ == "__main__":
    main()
