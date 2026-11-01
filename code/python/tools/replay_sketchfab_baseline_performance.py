"""Same-output construction costs for the 25 declared Sketchfab SIZE inputs.

Only the 68 originally valid baseline outputs are replayed. The seven original
xatlas failures remain explicit, unmeasured rows, not silently dropped assets.
This is a new adapter; the frozen BoxCutter runner and experiments are untouched.
Real prepared albedo and source UVs, not a procedural signal, are loaded inside
the algorithm clock. Independent post-build proof permits reuse of old quality
only when geometry, topology, dimensions and every RGB8 pixel are identical.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from types import SimpleNamespace

from tools import replay_external_baseline_performance as base


ROOT = Path(__file__).resolve().parents[2]
VERSION = "same-output-sketchfab25-size-baseline-performance-v1"
EXPECTED_VALID = {"chameleon_reference": 25, "fastatlas_official_shader_port": 25, "xatlas_official": 18}
METHODS, THREAD_ENV = base.METHODS, base.THREAD_ENV
IMPLEMENTATIONS = (*base.IMPLEMENTATIONS, "python/tools/replay_sketchfab_baseline_performance.py")
load, save, digest, assert_hashes = base.load, base.save, base.digest, base.assert_hashes


def population(definition: dict, own: dict, original: dict) -> tuple[list[str], dict, dict]:
    ids = next(row["source_valid_assets"] for row in definition["datasets"] if row["id"] == "sketchfab64")
    if len(ids) != 25 or ids != sorted(set(ids)):
        raise ValueError("Exactly the 25 predeclared, sorted Sketchfab inputs are required")
    own_assets, external_assets = {}, {}
    for document, result in ((own, own_assets), (original, external_assets)):
        for asset in document["assets"]:
            if asset["id"] in ids:
                if asset["id"] in result:
                    raise ValueError("Duplicate input in the declared cohort")
                result[asset["id"]] = asset
        if sorted(result) != ids:
            raise ValueError("Every declared input must remain in the cohort")
    return ids, own_assets, external_assets


def input_identity(own: dict, original: dict) -> tuple[Path, Path]:
    if own.get("input_validity", {}).get("valid") is not True:
        raise ValueError("Own source input must have its declared validity certificate")
    mesh = Path(own["mesh"]).resolve()
    texture = Path(own["common_input"]["source_texture"]).resolve()
    for asset in (own, original):
        common = asset["common_input"]
        if (Path(asset["mesh"]).resolve() != mesh
                or common["physical_obj_sha256"] != digest(mesh)
                or Path(common["source_texture"]).resolve() != texture
                or common["source_texture_sha256"] != digest(texture)
                or int(asset["input_resolution"]) != int(own["input_resolution"])
                or int(asset["input_texture_texels"]) != int(own["input_texture_texels"])):
            raise ValueError("The fixed own input, original baseline and prepared albedo must match")
    return mesh, texture


def prepare(control: Path, original_path: Path, fixed_path: Path, definition_path: Path) -> Path:
    from sharedatlas.stored_texture import geometry_sha256

    control = control.resolve()
    if control.parent != ROOT/"build/experiments" or not control.name.startswith("sbperf25"):
        raise ValueError("Use a fresh short sbperf25* directory inside build/experiments")
    if control.exists():
        raise FileExistsError("Preserve earlier performance evidence")
    original_path, fixed_path, definition_path = (path.resolve() for path in
                                                (original_path, fixed_path, definition_path))
    original, own = load(original_path), load(fixed_path)
    if own.get("experiment", {}).get("standalone_no_external_oracles") is not True:
        raise ValueError("The input fixed-atlas inventory is not standalone")
    ids, own_assets, external_assets = population(load(definition_path), own, original)
    control.mkdir(parents=True, exist_ok=False)
    for directory in ("p", "pilot", "w", "q", "logs", "snapshot"):
        (control/directory).mkdir()
    implementations, snapshots = {}, {}
    for index, relative in enumerate(IMPLEMENTATIONS):
        source = ROOT/relative
        target = control/"snapshot"/f"{index:02d}_{source.name}"
        shutil.copy2(source, target)
        implementations[str(source)] = digest(source)
        snapshots[str(target)] = digest(target)
    plans, failures = [], []
    for asset_index, asset_id in enumerate(ids):
        asset, own_asset = external_assets[asset_id], own_assets[asset_id]
        mesh, texture = input_identity(own_asset, asset)
        mesh_faces, source_partition = base.load_source_chart_topology(mesh)
        for method_index, method in enumerate(METHODS):
            rows = [row for row in asset["methods"] if row["id"] == method]
            if len(rows) != 1:
                raise ValueError("Each declared (asset, method) must have exactly one original outcome")
            row = rows[0]
            index = 3*asset_index+method_index
            if row.get("status") != "ok":
                failures.append({"index": index, "asset_id": asset_id, "method": method,
                    "original_status": row.get("status"), "original_result": row,
                    "original_failure_preserved": True, "replayed": False,
                    "runtime_seconds": None, "peak_memory_mb": None})
                continue
            provenance = Path(row["provenance"]).resolve()
            native = load(provenance)
            command = list(native["command"])
            base.replay_command(command, method, ROOT/"build_fill/sharedatlas_eval.exe", control/"w/test")
            if ("--texture-size-protocol" not in command
                    or native["implementations"]["sharedatlas_eval"] != base.OLD_BINARY
                    or native.get("repeat_manifest_sha256", "missing") is not None
                    or any(("repeat" in token or "merge" in token) for token in command if token.startswith("--"))
                    or digest(Path(command[command.index("--mesh")+1])) != digest(mesh)
                    or native.get("source_texture_sha256") != digest(texture)
                    or int(command[command.index("--input-resolution")+1]) != int(own_asset["input_resolution"])):
                raise ValueError("Original size-only/no-repeat baseline command or input identity differs")
            uv = provenance.parent/"uv.json"
            document = load(uv)
            quality_path = Path(row["quality_metrics"]).resolve()
            quality = load(quality_path)
            image = Path(quality["artifacts"]["atlas"]).resolve()
            if quality["protocol"]["padding_pixels"] != 2:
                raise ValueError("The original RGB8 padding must remain two pixels")
            entry = {"index": index, "asset_id": asset_id, "method": method,
                "mesh": str(mesh), "mesh_sha256": digest(mesh),
                "source_texture": str(texture), "source_texture_sha256": digest(texture),
                "input_resolution": int(own_asset["input_resolution"]),
                "input_texture_texels": int(own_asset["input_texture_texels"]),
                "command": command, "evaluator": str(ROOT/"build_fill/sharedatlas_eval.exe"),
                "original_evaluator_sha256": base.OLD_BINARY,
                "evaluator_sha256": implementations[str(ROOT/"build_fill/sharedatlas_eval.exe")],
                "original": {"uv": str(uv), "uv_sha256": digest(uv),
                    "geometry_sha256": geometry_sha256(document),
                    "topology_sha256": base.topology_sha256(document, mesh_faces=mesh_faces,
                        source_partition=source_partition, allow_implicit_identity=True,
                        expected_chart_count=int(row["stored_charts"])),
                    "chart_count": int(row["stored_charts"]), "canonical_identity_permitted": True,
                    "atlas_width": document["atlas_width"], "atlas_height": document["atlas_height"],
                    "png": str(image), "png_sha256": digest(image)},
                "reference_files": {str(path): digest(path) for path in
                    (provenance, uv, quality_path, image, mesh, texture)},
                "rgb8_padding": 2, "sample_interval_seconds": .1,
                "construction_parameters_changed": False, "common_quality_evaluation_inside_algorithm": False}
            plan_path = control/"p"/f"{index:02d}.json"
            save(plan_path, entry)
            plans.append({"index": index, "asset_id": asset_id, "method": method,
                "plan": str(plan_path), "plan_sha256": digest(plan_path)})
    counts = {method: sum(row["method"] == method for row in plans) for method in METHODS}
    if counts != EXPECTED_VALID or len(failures) != 7 or any(row["method"] != "xatlas_official" for row in failures):
        raise ValueError("Preserve exactly the original 25/25/18 valid outputs and seven xatlas failures")
    save(control/"original_failures.json", {"failures": failures, "attempted_n_per_method": 25})
    config = {"version": VERSION, "asset_ids": ids, "methods": list(METHODS), "plans": plans,
        "attempted_n_per_method": 25, "expected_valid_n": counts, "valid_replay_count": 68,
        "original_failures": str(control/"original_failures.json"),
        "source_texture_policy": "prepared albedo with matching prepared source UVs; original non-square texel denominator unchanged",
        "original_dataset": str(original_path), "original_dataset_sha256": digest(original_path),
        "own_fixed_input": str(fixed_path), "own_fixed_input_sha256": digest(fixed_path),
        "definition": str(definition_path), "definition_sha256": digest(definition_path),
        "workers": 2, "blas_threads_per_worker": 2, "sample_interval_seconds": .1,
        "scope": "fresh raw mesh and albedo loading, native size-only baseline, ordinary RGB8 texture and PNG; common SAE/FLIP excluded",
        "compatibility_required": "exact geometry, physical/canonical faces, chart partition, dimensions and every RGB8 pixel; serialization bytes may differ",
        "scheduling": "Abra compatibility pilot only while standalone CPU is idle; full 68 only after s25 is terminal and frozen",
        "new_standalone_outputs_read_during_preparation": False,
        "old_quality_results_modified": False, "timings_corrected_by_overhead_factor": False}
    save(control/"configuration.json", config)
    watched = {str(path): digest(path) for path in (control/"configuration.json",
        control/"original_failures.json", original_path, fixed_path, definition_path)}
    watched.update({row["plan"]: row["plan_sha256"] for row in plans})
    save(control/"lock.json", {"implementations": implementations, "snapshots": snapshots, "algorithm_inputs": watched})
    return control


def algorithm(plan_path: Path, output: Path, control: Path) -> None:
    import numpy as np
    from sharedatlas.paper_surface_metrics import (
        bake_layout_texture, load_obj, load_obj_uv_faces, load_rgb_texture, save_rgb8,
    )
    from sharedatlas.standalone_perf_measurement_external import ExternalPerformanceSession

    lock = load(control/"lock.json")
    assert_hashes({**lock["implementations"], **lock["algorithm_inputs"]})
    if output.exists():
        raise FileExistsError("Fresh baseline worker required")
    if any(os.environ.get(name) != "2" for name in THREAD_ENV):
        raise ValueError("Set all BLAS/OMP thread limits before the fresh process starts")
    output.mkdir(parents=True)
    with ExternalPerformanceSession(sample_interval_s=.1, monitor_directory=output/"monitor") as perf:
        with perf.stage("raw_mesh_source_uv_and_real_albedo_loading"):
            plan = load(plan_path)
            mesh, texture = Path(plan["mesh"]), Path(plan["source_texture"])
            if digest(mesh) != plan["mesh_sha256"] or digest(texture) != plan["source_texture_sha256"]:
                raise ValueError("Prepared raw inputs changed")
            vertices, faces = load_obj(mesh)
            reference = SimpleNamespace(vertices=vertices, faces=faces, signal_vertices=vertices.copy(),
                source_uv_faces=load_obj_uv_faces(mesh, len(faces)), source_texture=load_rgb_texture(texture))
        with perf.stage("native_original_size_baseline_construction"):
            command = base.replay_command(plan["command"], plan["method"], Path(plan["evaluator"]), output)
            result = perf.run_native(command, cwd=ROOT, capture_output=True, text=True,
                encoding="utf-8", errors="replace", check=False, label=plan["method"])
            save(output/"native_process.json", {"command": command, "exit_code": result.returncode,
                "stdout": result.stdout, "stderr": result.stderr})
            if result.returncode or load(output/"validity.json").get("valid") is not True:
                raise ValueError("Native baseline replay did not produce a valid atlas")
        with perf.stage("ordinary_real_albedo_rgb8_construction_and_png"):
            document = load(output/"uv.json")
            if document.get("stored_texture") or document.get("texture_retiling"):
                raise ValueError("The fixed-chart baseline must bake its ordinary source albedo")
            entries = sorted(document["faces"], key=lambda face: face["face"])
            pixels, reconstruction = bake_layout_texture(reference,
                np.asarray([face["uv"] for face in entries]), document["atlas_width"],
                document["atlas_height"], plan["rgb8_padding"], document)
            save_rgb8(output/"atlas.png", pixels)
    performance = perf.report()
    if any(name == "scipy" or name.startswith("scipy.") for name in sys.modules):
        raise RuntimeError("Baseline construction imported an unrelated SciPy fitting solver")
    performance.update(asset_id=plan["asset_id"], method=plan["method"],
        construction_scope=load(control/"configuration.json")["scope"], texture_construction=reconstruction,
        source_signal="released diffuse albedo through prepared original face-corner UVs",
        source_texture_sha256=plan["source_texture_sha256"], old_uv_or_pixels_read_for_construction=False,
        common_quality_reporting_inside_algorithm=False, unrelated_fitting_solver_imported=False)
    save(output/"performance.json", performance)
    save(output/"frozen_manifest.json", {"asset_id": plan["asset_id"], "method": plan["method"],
        "artifacts": {str(path.resolve()): digest(path) for path in output.rglob("*") if path.is_file()},
        "performance": str(output/"performance.json"), "output_uv": str(output/"uv.json"),
        "output_png": str(output/"atlas.png"), "original_outputs_read_for_construction": False})


def assert_cpu_idle(standalone: Path) -> None:
    path = standalone/"progress.json"
    if path.is_file() and "running" in str(load(path).get("state", "")).lower():
        raise ValueError("Do not overlap baseline replay with standalone CPU work")


def assert_standalone_frozen(standalone: Path, ids: list[str]) -> None:
    assert_cpu_idle(standalone)
    progress, frozen = load(standalone/"progress.json"), load(standalone/"frozen_manifest.json")
    accepted = {"completed_and_frozen", "completed_frozen_and_compared", "terminal_with_failures",
                "frozen_awaiting_comparison", "completed_frozen"}
    completed = progress.get("completed_count", progress.get("completed"))
    if (progress.get("state") not in accepted or completed != 25 or frozen.get("asset_ids") != ids
            or frozen.get("external_baselines_read") is not False):
        raise ValueError("The same 25 standalone inputs must be terminal and frozen before all 68 baseline replays")


def run_one(control: Path, entry: dict, *, pilot: bool = False) -> dict:
    index = f"{entry['index']:02d}"
    prefix = f"pilot_{index}" if pilot else index
    worker = control/("pilot" if pilot else "w")/index
    target = control/"q"/f"{prefix}.json"
    environment = dict(os.environ, PYTHONPATH=str(ROOT/"python"), PYTHONUNBUFFERED="1")
    environment.update({name: "2" for name in THREAD_ENV})
    commands = [[sys.executable, "-B", "-m", "tools.replay_sketchfab_baseline_performance", "algorithm",
        "--control", str(control), "--plan", entry["plan"], "--worker", str(worker)],
        [sys.executable, "-B", "-m", "tools.replay_sketchfab_baseline_performance", "verify",
            "--control", str(control), "--plan", entry["plan"], "--worker", str(worker), "--result", str(target)]]
    execution = {"asset_id": entry["asset_id"], "method": entry["method"], "index": entry["index"],
        "worker": str(worker), "state": "execution_failed"}
    try:
        with (control/"logs"/f"{prefix}.log").open("x", encoding="utf-8") as stream:
            for command in commands:
                completed = subprocess.run(command, cwd=ROOT, env=environment,
                    stdout=stream, stderr=subprocess.STDOUT)
                if completed.returncode:
                    raise RuntimeError(f"Fresh process failed {completed.returncode}; preserve {prefix}.log")
        proof = load(target)
        execution.update(state="completed", verification=proof)
    except Exception as error:
        execution["error"] = f"{type(error).__name__}: {error}"
    save(control/"q"/f"{prefix}_execution.json", execution)
    print(f"{entry['asset_id']} {entry['method']}: {execution['state']}", flush=True)
    return execution


def summarize(executions: list[dict], failures: list[dict]) -> dict:
    if len(executions) != 68 or len(failures) != 7:
        raise ValueError("All 68 intended replays and seven preserved original failures are required")
    groups = []
    complete = all(row["state"] == "completed" and row["verification"]["same_output_verified"] for row in executions)
    for method in METHODS:
        rows = [row for row in executions if row["method"] == method]
        original_failures = [row for row in failures if row["method"] == method]
        if len(rows) != EXPECTED_VALID[method] or len(rows)+len(original_failures) != 25:
            raise ValueError("Never shrink or relabel the original method-valid populations")
        proof = [row["verification"] for row in rows] if complete else []
        groups.append({"method": method, "attempted_n": 25, "original_valid_n": len(rows),
            "original_invalid_n": len(original_failures), "n": len(rows) if complete else None,
            "runtime_seconds": statistics.fmean(row["runtime_seconds"] for row in proof) if complete else None,
            "peak_memory_mb": statistics.fmean(row["peak_memory_mb"] for row in proof) if complete else None,
            "same_output_verified": complete})
    return {"all_68_same_output_verified": complete, "all_seven_original_failures_preserved": True,
        "methods": groups, "executions": executions, "original_failures": failures}


def run(control: Path, standalone: Path, *, pilot: bool) -> None:
    config, lock = load(control/"configuration.json"), load(control/"lock.json")
    assert_hashes({**lock["algorithm_inputs"], **lock["implementations"], **lock["snapshots"]})
    assert_cpu_idle(standalone)
    if pilot:
        entries = [entry for entry in config["plans"] if entry["asset_id"] == "abra"]
        if len(entries) != 3:
            raise ValueError("Exactly the three Abra compatibility pilot methods are required")
        results = [run_one(control, entry, pilot=True) for entry in entries]
        passed = all(row["state"] == "completed" for row in results)
        save(control/"pilot_results.json", {"all_three_same_output_verified": passed,
            "configuration_sha256": digest(control/"configuration.json"), "executions": results})
        if not passed:
            raise RuntimeError("Preserved Abra pilot failures; do not start full replay")
        return
    assert_standalone_frozen(standalone, config["asset_ids"])
    pilot_proof = load(control/"pilot_results.json")
    if (pilot_proof.get("all_three_same_output_verified") is not True
            or pilot_proof.get("configuration_sha256") != digest(control/"configuration.json")):
        raise ValueError("All three same-configuration compatibility pilots must pass")
    save(control/"started.json", {"pid": os.getpid(), "workers": 2,
        "standalone_manifest_sha256": digest(standalone/"frozen_manifest.json")})
    results = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(run_one, control, entry): entry for entry in config["plans"]}
        for future in as_completed(futures):
            results.append(future.result())
    assert_hashes({**lock["algorithm_inputs"], **lock["implementations"], **lock["snapshots"]})
    failures = load(Path(config["original_failures"]))["failures"]
    summary = summarize(sorted(results, key=lambda row: row["index"]), failures)
    summary.update(version=VERSION, asset_ids=config["asset_ids"], scope=config["scope"], memory_unit="MiB",
        sample_interval_seconds=.1, old_quality_results_modified=False, timings_corrected_by_overhead_factor=False)
    save(control/"summary.json", summary)
    save(control/"frozen_manifest.json", {"asset_ids": config["asset_ids"],
        "artifacts": {str(path.resolve()): digest(path) for path in control.rglob("*") if path.is_file()},
        "all_68_same_output_verified": summary["all_68_same_output_verified"], "old_quality_results_modified": False})
    if not summary["all_68_same_output_verified"]:
        raise RuntimeError("All outcomes preserved, but changed or failed replays cannot supply publication means")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "pilot", "run", "algorithm", "verify"))
    parser.add_argument("--control", type=Path, default=ROOT/"build/experiments/sbperf25")
    parser.add_argument("--original", type=Path, default=ROOT/"build/experiments/paper_corpora/sketchfab64/texture-size-final-v10/dataset_results.json")
    parser.add_argument("--own-fixed", type=Path, default=ROOT/"build/experiments/standalone_corpora_v1/sketchfab64/fixed_1024/dataset_results.json")
    parser.add_argument("--definition", type=Path, default=ROOT/"configs/standalone_corpora_v1.json")
    parser.add_argument("--standalone-control", type=Path, default=ROOT/"build/experiments/s25")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    control = args.control.resolve()
    if args.command == "prepare":
        print(prepare(control, args.original, args.own_fixed, args.definition), flush=True)
    elif args.command in ("pilot", "run"):
        run(control, args.standalone_control.resolve(), pilot=args.command == "pilot")
    elif args.command == "algorithm":
        algorithm(args.plan.resolve(), args.worker.resolve(), control)
    else:
        base.verify(args.plan.resolve(), args.worker.resolve(), args.result.resolve())


if __name__ == "__main__":
    main()
