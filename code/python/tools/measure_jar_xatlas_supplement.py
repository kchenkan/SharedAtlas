"""One fresh raw-to-RGB8 cost for D's newly valid Jar/xatlas output.

Reference layouts enter independent QA only.  Construction uses the same raw
input and native argument list, a600-second timeout and one fresh measured
process. A changed/failed replay is preserved and never fills a missing cost.
No historical timeout or pilot measurement enters the current19-output mean.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import traceback
from types import SimpleNamespace

from tools import replay_external_baseline_performance as base


ROOT = Path(__file__).resolve().parents[2]
CONTROL = ROOT/"build/experiments/jar_xatlas_supplement_20261031"
DATA = ROOT/"build/experiments/guarded47d"
MODULE = "tools.measure_jar_xatlas_supplement"
VERSION = "new-valid-jar-xatlas-full-construction-supplement-v1"
IMPLEMENTATIONS = ("python/tools/measure_jar_xatlas_supplement.py",
    "python/tests/test_jar_xatlas_supplement.py", "python/tools/run_conditioned_current_cohort.py",
    "python/tools/profile_conditioned_full_pipeline_accelerated.py",
    "python/tools/replay_external_baseline_performance.py",
    "python/sharedatlas/standalone_perf_measurement.py",
    "python/sharedatlas/standalone_perf_measurement_external.py",
    "python/sharedatlas/paper_surface_metrics.py", "python/sharedatlas/paper_l2_stretch.py",
    "python/sharedatlas/stored_texture.py", "python/sharedatlas/render_textured_model.py",
    "build_fill/sharedatlas_eval.exe")
load, save, digest, assert_hashes = base.load, base.save, base.digest, base.assert_hashes


def prepare(control: Path = CONTROL) -> None:
    from sharedatlas.stored_texture import geometry_sha256

    control = control.resolve()
    if control != CONTROL or control.exists():
        raise FileExistsError("Use the fresh explicit Jar supplement root; never overwrite an attempt")
    summary, frozen = load(DATA/"summary.json"), load(DATA/"frozen_manifest.json")
    if summary.get("attempted_n") != 47 or not summary.get("all_attempts_retained"):
        raise ValueError("The entire current D cohort must finish first")
    entry = next(row for row in load(DATA/"configuration.json")["plans"] if row["index"] == 31)
    outcome = load(Path(entry["worker"])/"outcome.json")
    row = outcome["initial_baselines"]["xatlas_official"]
    if row.get("status") != "ok" or entry["asset_id"] != "jar_with_dragon":
        raise ValueError("Bind only D's actual newly valid Jar/xatlas baseline")
    current = next(row for row in summary["assets"] if row["index"] == 31)
    if current["baselines"]["xatlas_official"]["previous_construction_proof"]["comparison_status"] != "new_valid_output":
        raise ValueError("This supplement must not remeasure an already matched baseline")
    source = load(Path(entry["plan"]))
    provenance, quality = Path(row["provenance"]), Path(row["quality_metrics"])
    uv, png = provenance.parent/"uv.json", Path(load(quality)["artifacts"]["atlas"])
    document, native = load(uv), load(provenance)
    command = native["command"]
    expected = {"--resolution": "2048", "--input-resolution": "2048", "--gutter": "4",
        "--packing-oracle": "xatlas-common", "--packing-starts": "1",
        "--texture-scale": "0.5", "--texture-scale-steps": "64", "--max-paper-l2": "1.55", "--max-paper-linf": "3.0"}
    if any(command.count(flag) != 1 or command[command.index(flag)+1] != value for flag, value in expected.items()):
        raise ValueError("The measured construction must retain D's complete native flags")
    if "--free-rotation" in command or any("repeat" in value or "merge" in value for value in command if value.startswith("--")):
        raise ValueError("No alternate rotations, repeats, merging or reconstruction fitting")
    faces, partition = base.load_source_chart_topology(Path(source["mesh"]))
    topology = base.topology_sha256(document, mesh_faces=faces, source_partition=partition,
        allow_implicit_identity=True, expected_chart_count=int(row["stored_charts"]))
    references = {str(path): digest(path) for path in (DATA/"summary.json", DATA/"frozen_manifest.json",
        Path(entry["worker"])/"frozen_manifest.json", provenance, quality, uv, png)}
    for path in (provenance, quality, uv, png):
        if frozen["artifacts"].get(str(path)) != digest(path):
            raise ValueError("The D baseline reference is not in its immutable cohort")
    control.mkdir(parents=True)
    (control/"snapshot").mkdir()
    plan = {"asset_id": "jar_with_dragon", "method": "xatlas_official", "mesh": source["mesh"],
        "mesh_sha256": source["mesh_sha256"], "source_texture": source["source_texture"],
        "source_texture_sha256": source["source_texture_sha256"], "input_resolution": source["input_resolution"],
        "input_texture_texels": source["input_texture_texels"], "command": command,
        "evaluator": source["executable"], "evaluator_sha256": digest(Path(source["executable"])),
        "original_evaluator_sha256": native["implementations"]["sharedatlas_eval"],
        "original": {"uv": str(uv), "uv_sha256": digest(uv), "geometry_sha256": geometry_sha256(document),
            "topology_sha256": topology, "chart_count": int(row["stored_charts"]), "canonical_identity_permitted": True,
            "atlas_width": document["atlas_width"], "atlas_height": document["atlas_height"],
            "png": str(png), "png_sha256": digest(png)}, "reference_files": references,
        "reference_quality_row": row, "rgb8_padding": 2, "native_timeout_seconds": 600}
    save(control/"qa_plan.json", plan)
    construction_plan = {key: value for key, value in plan.items()
        if key not in ("original", "reference_files", "reference_quality_row", "original_evaluator_sha256")}
    save(control/"plan.json", construction_plan)
    config = {"version": VERSION, "scope": "fresh raw mesh/sourceUV/albedo loading, original xatlas native packing with600s timeout, ordinaryRGB8 construction/PNG; no fit; independent common quality outside",
        "source_current_cohort": str(DATA), "sample_interval_seconds": .1, "blas_threads": 2,
        "fresh_processes": True, "outer_algorithm_processes": 1, "old_failure_status_preserved": True,
        "retry_or_timeout_relaxation": False, "current_valid_n_expected": 19}
    save(control/"configuration.json", config)
    inputs = {str(path): digest(path) for path in (control/"plan.json", control/"configuration.json",
        Path(plan["mesh"]), Path(plan["source_texture"]))}
    implementations, snapshots = {}, {}
    for index, relative in enumerate(IMPLEMENTATIONS):
        path = ROOT/relative
        target = control/"snapshot"/f"{index:02d}_{path.name}"
        shutil.copy2(path, target)
        implementations[str(path)] = digest(path)
        snapshots[str(target)] = digest(target)
    references[str(control/"qa_plan.json")] = digest(control/"qa_plan.json")
    for asset in summary["assets"]:
        if asset["dataset"] != "sketchfab64" or asset["asset_id"] == "jar_with_dragon":
            continue
        proof = asset["baselines"]["xatlas_official"]["previous_construction_proof"]
        if proof.get("all_exact") and proof.get("reuse_construction_cost"):
            cost = proof["reuse_construction_cost"]
            if digest(Path(cost["performance_path"])) != cost["performance_sha256"]:
                raise ValueError("An already proved current baseline cost changed")
            references[cost["performance_path"]] = cost["performance_sha256"]
    save(control/"lock.json", {"algorithm_inputs": inputs, "implementations": implementations,
        "snapshots": snapshots, "reference_files": references})
    save(control/"status.json", {"state": "prepared_awaiting_review", "attempts": 0})


def algorithm(control: Path, worker: Path) -> None:
    import numpy as np
    from sharedatlas.paper_surface_metrics import bake_layout_texture, load_obj, load_obj_uv_faces, load_rgb_texture, save_rgb8
    from sharedatlas.standalone_perf_measurement_external import ExternalPerformanceSession

    lock = load(control/"lock.json")
    assert_hashes({**lock["algorithm_inputs"], **lock["implementations"]})
    if worker.exists() or any(os.environ.get(name) != "2" for name in base.THREAD_ENV):
        raise ValueError("One fresh worker and predeclared env2 are required")
    worker.mkdir()
    plan, error, reconstruction = None, None, None
    perf = ExternalPerformanceSession(sample_interval_s=.1, monitor_directory=worker/"monitor")
    try:
        with perf:
            try:
                with perf.stage("raw_mesh_source_uv_and_real_albedo_loading"):
                    plan = load(control/"plan.json")
                    mesh = Path(plan["mesh"])
                    vertices, faces = load_obj(mesh)
                    reference = SimpleNamespace(vertices=vertices, faces=faces, signal_vertices=vertices.copy(),
                        source_uv_faces=load_obj_uv_faces(mesh, len(faces)), source_texture=load_rgb_texture(Path(plan["source_texture"])))
                with perf.stage("native_original_size_baseline_construction"):
                    command = base.replay_command(plan["command"], plan["method"], Path(plan["evaluator"]), worker)
                    save(worker/"native_attempt.json", {"command": command, "timeout_seconds": 600,
                        "packing_attempt_index": 1})
                    result = perf.run_native(command, cwd=ROOT, capture_output=True, text=True,
                        encoding="utf-8", errors="replace", check=False, timeout=600, label="xatlas_official")
                    save(worker/"native_process.json", {"command": command, "exit_code": result.returncode,
                        "stdout": result.stdout, "stderr": result.stderr, "timeout_seconds": 600})
                    if result.returncode or load(worker/"validity.json").get("valid") is not True:
                        raise ValueError("Fresh xatlas attempt did not emit a valid final atlas")
                    save(worker/"run_provenance.json", {"command": command,
                        "implementations": {"sharedatlas_eval": plan["evaluator_sha256"]},
                        "source_texture_sha256": plan["source_texture_sha256"]})
                with perf.stage("ordinary_real_albedo_rgb8_construction_and_png"):
                    document = load(worker/"uv.json")
                    if document.get("stored_texture") or document.get("texture_retiling"):
                        raise ValueError("Baseline must construct its ordinary raw-albedo texture, without fitted/replayed pixels")
                    entries = sorted(document["faces"], key=lambda face: face["face"])
                    pixels, reconstruction = bake_layout_texture(reference, np.asarray([face["uv"] for face in entries]),
                        document["atlas_width"], document["atlas_height"], 2, document)
                    save_rgb8(worker/"atlas.png", pixels)
            except BaseException as failure:
                error = {"type": type(failure).__name__, "message": str(failure), "traceback": traceback.format_exc()}
    except BaseException as failure:
        error = {"type": type(failure).__name__, "message": str(failure), "traceback": traceback.format_exc()}
    try:
        performance = perf.report()
    except BaseException as failure:
        performance = {"measurement_complete": False, "runtime_seconds": None, "peak_memory_mb": None,
            "processes": [], "error": f"{type(failure).__name__}: {failure}"}
    has_fitter = any(name == "scipy" or name.startswith("scipy.") for name in sys.modules)
    if has_fitter:
        error = {"type": "UnrelatedFitterImported", "message": "Baseline must not import a SciPy fitting solver"}
    performance.update(construction_scope=load(control/"configuration.json")["scope"],
        asset_id="jar_with_dragon", method="xatlas_official", texture_construction=reconstruction,
        common_quality_reporting_inside_algorithm=False, old_uv_or_pixels_read_for_construction=False,
        unrelated_fitting_solver_imported=has_fitter, native_timeout_seconds=600, construction_error=error)
    save(worker/"performance.json", performance)
    save(worker/"frozen_manifest.json", {"asset_id": "jar_with_dragon", "method": "xatlas_official",
        "artifacts": {str(path): digest(path) for path in worker.rglob("*") if path.is_file()},
        "performance": str(worker/"performance.json"), "output_uv": str(worker/"uv.json"),
        "output_png": str(worker/"atlas.png"), "construction_success": error is None})


def verify(control: Path) -> dict:
    from tools.run_conditioned_current_cohort import certify_selected, public_peak

    worker, qa = control/"w", control/"q"
    qa.mkdir()
    plan, frozen = load(control/"qa_plan.json"), load(worker/"frozen_manifest.json")
    assert_hashes(frozen["artifacts"])
    assert_hashes(plan["reference_files"])
    performance = load(worker/"performance.json")
    result = {"same_current_output_and_quality": False, "matched_construction_cost": None,
        "construction_success": frozen["construction_success"], "performance": performance,
        "reference_current_cohort": str(DATA), "reference_asset": "jar_with_dragon",
        "historical_timeout_not_relabelled": True}
    try:
        if not frozen["construction_success"] or public_peak(performance) is None:
            raise ValueError("Failed or incomplete construction cannot supply the current valid-output cost")
        semantic = base.verify(control/"qa_plan.json", worker, qa/"semantic_proof.json")
        if semantic.get("same_output_verified") is not True:
            raise ValueError("Fresh geometry/partition/dimensions/RGB8 differs from the actual D baseline")
        quality_pointer = qa/"quality_pointer.json"
        save(quality_pointer, {"artifacts": {"atlas": str(worker/"atlas.png")}})
        row = {**plan["reference_quality_row"], "provenance": str(worker/"run_provenance.json"),
            "quality_metrics": str(quality_pointer)}
        report_config = {"quality_reporting": {"sae_samples": 200000, "render_size": 512,
            "pixels_per_degree": 67., "padding": 2}}
        metrics = certify_selected(report_config, {**plan, "executable": plan["evaluator"]}, row, qa/"final_quality")
        result.update(same_current_output_and_quality=True, semantic_proof=semantic,
            independent_final_quality=metrics, matched_construction_cost={"runtime_seconds": performance["runtime_seconds"],
                "peak_memory_mb": public_peak(performance), "memory_unit": "MiB", "measurement_complete": True,
                "performance_path": str(worker/"performance.json"), "performance_sha256": digest(worker/"performance.json")})
    except Exception as failure:
        result["failure"] = f"{type(failure).__name__}: {failure}"
    save(qa/"result.json", result)
    return result


def new19_mean(summary: dict, supplement: dict) -> dict:
    rows = [row for row in summary["assets"] if row["dataset"] == "sketchfab64"]
    valid = [row for row in rows if row["baselines"]["xatlas_official"]["actual"]["status"] == "ok"]
    if len(rows) != 25 or len(valid) != 19 or len({row["asset_id"] for row in valid}) != 19:
        raise ValueError("Use all25 current inputs and the actual19 valid xatlas outputs, not the old18")
    costs, missing = [], []
    for row in valid:
        proof = row["baselines"]["xatlas_official"]["previous_construction_proof"]
        if row["asset_id"] == "jar_with_dragon":
            cost = supplement.get("matched_construction_cost") if supplement.get("same_current_output_and_quality") is True else None
        else:
            cost = proof.get("reuse_construction_cost") if proof.get("all_exact") is True else None
        if (cost is None or cost.get("measurement_complete") is not True
                or any(not isinstance(cost.get(key), (int, float)) or not math.isfinite(cost[key]) or cost[key] <= 0
                    for key in ("runtime_seconds", "peak_memory_mb"))):
            missing.append(row["asset_id"])
        else:
            costs.append({"asset_id": row["asset_id"], **cost})
    return {"current_attempted_n": 25, "current_valid_n": 19, "matched_cost_n": len(costs),
        "missing_cost_assets": missing, "runtime_seconds_valid_outputs": statistics.fmean(row["runtime_seconds"] for row in costs) if not missing else None,
        "peak_memory_mib_valid_outputs": statistics.fmean(row["peak_memory_mb"] for row in costs) if not missing else None,
        "per_asset_costs": costs, "historical18_not_forced": True, "old_timeout_cost_included": False}


def run(control: Path) -> None:
    from tools.wait_sketchfab_baseline_performance import atomic_status, CoordinatorMutex

    lock = load(control/"lock.json")
    assert_hashes({**lock["algorithm_inputs"], **lock["implementations"], **lock["snapshots"], **lock["reference_files"]})
    with CoordinatorMutex(control):
        if (control/"started.json").exists():
            raise FileExistsError("One fresh Jar attempt only; do not retry, overwrite or relax timeout")
        save(control/"started.json", {"pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv})
        environment = dict(os.environ, PYTHONPATH=str(ROOT/"python"), PYTHONUNBUFFERED="1")
        environment.update({name: "2" for name in base.THREAD_ENV})
        commands = [[sys.executable, "-B", "-m", MODULE, action, "--control", str(control)] for action in ("algorithm", "verify")]
        result = None
        with (control/"execution.log").open("x", encoding="utf-8") as stream:
            for command in commands:
                atomic_status(control/"status.json", {"state": command[4]+"_running", "pid": os.getpid()})
                completed = subprocess.run(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
                if completed.returncode:
                    result = {"same_current_output_and_quality": False, "matched_construction_cost": None,
                        "failure": f"Fresh {command[4]} process failed:{completed.returncode}"}
                    break
        result = result or load(control/"q/result.json")
        summary = {"supplement": result, "current_xatlas19_costs": new19_mean(load(DATA/"summary.json"), result)}
        save(control/"summary.json", summary)
        files = {str(path): digest(path) for path in control.rglob("*") if path.is_file()
            and path.name not in ("status.json", "status.tmp", "frozen_manifest.json")}
        save(control/"frozen_manifest.json", {"artifacts": files, "old_D_results_modified": False,
            "same_current_output_and_quality": result["same_current_output_and_quality"]})
        atomic_status(control/"status.json", {"state": "completed_exact" if result["same_current_output_and_quality"] else "completed_unmatched_cost_unavailable"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "algorithm", "verify"))
    parser.add_argument("--control", type=Path, default=CONTROL)
    args = parser.parse_args()
    control = args.control.resolve()
    if args.action == "prepare":
        prepare(control)
    elif args.action == "algorithm":
        algorithm(control, control/"w")
    elif args.action == "verify":
        verify(control)
    else:
        run(control)


if __name__ == "__main__":
    main()
