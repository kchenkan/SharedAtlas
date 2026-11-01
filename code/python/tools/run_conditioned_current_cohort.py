"""Fresh current-version conditioned47: quality, storage and full cost together.

This is a new experiment, not a timing replay of historical layouts.  The
frozen guarded47c algorithm, all initial flags and all search budgets execute
from raw input.  Old selected UVs/pixels and pilot costs do not enter search or
formal means.  Invalid outputs, timeouts and incomplete resource measurements
remain explicit records in the declared47 population.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
from datetime import datetime, timezone
import importlib
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import threading
import time
import traceback

from tools import profile_conditioned_full_pipeline_accelerated as method


ROOT = Path(__file__).resolve().parents[2]
MODULE = "tools.run_conditioned_current_cohort"
VERSION = "current-conditioned-complete47-v1"
CONFIG = ROOT/"configs/conditioned_current47_v1.json"
IMPLEMENTATIONS = ("python/tools/run_conditioned_current_cohort.py",
    "python/tests/test_conditioned_current_cohort.py",
    "python/sharedatlas/conditioned_baseline_proof.py",
    "python/tests/test_conditioned_baseline_proof.py")
load, save, digest, assert_hashes = method.load, method.save, method.digest, method.assert_hashes


def atomic(path: Path, value: dict) -> None:
    from tools.wait_sketchfab_baseline_performance import atomic_status

    atomic_status(path, value)


def checked_config(config: dict) -> None:
    expected = {"version": VERSION, "output_root": "build/experiments/guarded47d",
        "worker_root": "build/g47d", "frozen_method_reference": "build/experiments/guarded47c",
        "dataset_counts": {"boxcutter67": 22, "sketchfab64": 25}, "outer_workers": 2,
        "blas_threads_per_worker": 2, "sample_interval_seconds": .1, "mode": "texture-size",
        "old_output_compatibility_required": False, "old_pilot_outputs_in_formal_means": False,
        "continue_after_invalid_or_failed_asset": True,
        "quality_reporting": {"sae_samples": 200000, "render_size": 512,
            "pixels_per_degree": 67., "padding": 2, "comparison_absolute_tolerance": 1e-8,
            "comparison_relative_tolerance": 1e-9}}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("The fresh47 cohort must retain its declared population, metric and performance protocol")


def freeze_own_references(dataset: str, asset_id: str) -> dict:
    path = ROOT/"build/experiments/paper_corpora"/dataset/"texture-size-final-v10/dataset_results.json"
    asset = next(row for row in load(path)["assets"] if row["id"] == asset_id)
    result = {}
    for name in ("sharedatlas_8start", "sharedatlas_8start_adaptive"):
        row = next(row for row in asset["methods"] if row["id"] == name)
        files = {str(path): digest(path)}
        reference = {"old_row": row, "status": row["status"], "reference_files": files,
            "old_cost_reuse_allowed": False}
        if row["status"] == "ok":
            quality = Path(row["quality_metrics"])
            uv = Path(row["provenance"]).parent/"uv.json"
            png = Path(load(quality)["artifacts"]["atlas"])
            files.update({str(item): digest(item) for item in (quality, uv, png)})
            reference.update(uv=str(uv), png=str(png))
        result[name] = reference
    return result


def prepare(config_path: Path) -> Path:
    from sharedatlas.conditioned_baseline_proof import freeze_references

    config_path = config_path.resolve()
    config = load(config_path)
    checked_config(config)
    control, workers = ROOT/config["output_root"], ROOT/config["worker_root"]
    if control.exists() or workers.exists():
        raise FileExistsError("Fresh guarded47d/build-g47d roots required; preserve previous evidence")
    reference = ROOT/config["frozen_method_reference"]
    source_config, source_lock = load(reference/"configuration.json"), load(reference/"lock.json")
    assert_hashes({**source_lock["watched_inputs"], **source_lock["implementations"], **source_lock["snapshots"]})
    if source_config["search_knobs"] != method.KNOBS or len(source_config["plans"]) != 47:
        raise ValueError("The current frozen method and original numeric search budgets must be unchanged")
    control.mkdir(parents=True)
    for name in ("raw", "p", "qplan", "q", "logs", "snapshot"):
        (control/name).mkdir()
    watched = {str(config_path): digest(config_path),
        str(reference/"configuration.json"): digest(reference/"configuration.json"),
        str(reference/"lock.json"): digest(reference/"lock.json")}
    by_plan, plans, reference_files = {}, [], {}
    for entry in source_config["plans"]:
        index = entry["index"]
        old = load(Path(entry["plan"]))
        raw_path = control/"raw"/f"{index:02d}.json"
        save(raw_path, load(Path(old["raw_config"])))
        plan = {**old, "raw_config": str(raw_path), "study_version": VERSION,
            "old_selected_output_is_not_an_input_or_constraint": True}
        plan_path = control/"p"/f"{index:02d}.json"
        save(plan_path, plan)
        inputs = dict(source_lock["algorithm_inputs_by_plan"][entry["plan"]])
        inputs.pop(entry["plan"])
        inputs.pop(old["raw_config"])
        inputs.update({str(path): digest(path) for path in (plan_path, raw_path)})
        by_plan[str(plan_path)] = inputs
        watched.update(inputs)
        qa = freeze_references(entry["dataset"], entry["asset_id"])
        qa["own_initial"] = freeze_own_references(entry["dataset"], entry["asset_id"])
        for own in qa["own_initial"].values():
            qa["reference_files"].update(own["reference_files"])
        reference_files.update(qa["reference_files"])
        qa_path = control/"qplan"/f"{index:02d}.json"
        save(qa_path, qa)
        watched[str(qa_path)] = digest(qa_path)
        plans.append({**entry, "plan": str(plan_path), "qa_plan": str(qa_path),
            "worker": str(workers/f"w{index:02d}")})
    if {dataset: sum(row["dataset"] == dataset for row in plans) for dataset in config["dataset_counts"]} != config["dataset_counts"]:
        raise ValueError("The predeclared22+25 population cannot shrink or change")
    config.update(plans=plans, count=47, search_knobs=source_config["search_knobs"],
        scope=source_config["scope"], method_reference_configuration_sha256=digest(reference/"configuration.json"),
        method_reference_implementation_sha256=digest(Path(method.__file__)),
        implementation_identity="current frozen full search with exact row-dominance acceleration and historical initial native flags; NOT historical v10 implementation",
        final_common_quality_scope="fresh process; exact finalRGB8 bound to geometry and native validity, Sander/SAE/FLIP recomputation; not an old-output match gate",
        formal_pilots="none; prior protocol pilots are excluded, all47 formal assets execute freshly once")
    save(control/"configuration.json", config)
    watched[str(control/"configuration.json")] = digest(control/"configuration.json")
    implementations = dict(source_lock["implementations"])
    implementations.update({str(ROOT/path): digest(ROOT/path) for path in IMPLEMENTATIONS})
    snapshots = {}
    for index, (name, expected) in enumerate(implementations.items()):
        target = control/"snapshot"/f"{index:02d}_{Path(name).name}"
        shutil.copy2(name, target)
        if digest(target) != expected:
            raise ValueError("Implementation snapshot changed while preparing the cohort")
        snapshots[str(target)] = expected
    save(control/"lock.json", {"watched_inputs": watched, "algorithm_inputs_by_plan": by_plan,
        "implementations": implementations, "snapshots": snapshots, "baseline_reference_files": reference_files})
    atomic(control/"progress.json", {"state": "prepared_awaiting_review", "completed": 0, "total": 47})
    return control


def public_peak(performance: dict) -> float | None:
    if performance.get("measurement_complete") is not True or not performance.get("processes"):
        return None
    runtime = performance.get("runtime_seconds")
    if runtime is None or not math.isfinite(runtime) or runtime <= 0:
        return None
    values = [performance.get("sampled_tree_peak_working_set_mib")]
    values.extend(row.get("native_peak_working_set_mib") for row in performance["processes"])
    if not all(value is not None and math.isfinite(value) and value > 0 for value in values):
        return None
    result = max(values)
    if not math.isclose(result, performance["peak_memory_mb"], rel_tol=0, abs_tol=1e-12):
        raise ValueError("Published peak is not the sampled tree/native lifetime floor maximum")
    return result


def algorithm(control: Path, plan_path: Path, worker: Path) -> None:
    from sharedatlas.standalone_perf_measurement_external import ExternalPerformanceSession

    lock, config, plan = load(control/"lock.json"), load(control/"configuration.json"), load(plan_path)
    assert_hashes({**lock["algorithm_inputs_by_plan"][str(plan_path)], **lock["implementations"]})
    if worker.exists():
        raise FileExistsError("Formal workers must be fresh; never reuse old protocol pilots")
    if any(os.environ.get(name) != "2" for name in method.base.THREAD_ENV):
        raise ValueError("Declare BLAS/OMP limits before starting the fresh algorithm interpreter")
    worker.mkdir(parents=True)
    pipeline = importlib.import_module("sharedatlas.run_sota_dataset")
    output, document, selected = worker/"o", None, None
    activity, events, observed_rows = {}, [], []
    error = None
    perf = ExternalPerformanceSession(sample_interval_s=.1, monitor_directory=worker/"monitor")
    try:
        with perf:
            original_native = perf.run_native

            def tracked_native(command, **options):
                event = {"command": list(command) if isinstance(command, (list, tuple)) else command,
                    "started_monotonic_seconds": time.perf_counter()}
                events.append(event)
                started = time.perf_counter()
                try:
                    result = original_native(command, **options)
                    event["returncode"] = result.returncode
                    return result
                except BaseException as failure:
                    event["exception"] = f"{type(failure).__name__}: {failure}"
                    raise
                finally:
                    event["inclusive_wall_seconds"] = time.perf_counter()-started

            perf.run_native = tracked_native
            try:
                with method.instrument_pipeline(pipeline, plan, perf, progress=method.ProgressWriter(worker)) as activity:
                    original_result = pipeline.method_result

                    def observed_result(*args, **options):
                        result = original_result(*args, **options)
                        observed_rows.append(copy.deepcopy(result))
                        return result

                    pipeline.method_result = observed_result
                    sys.argv = method.cli_arguments(plan, output)
                    with perf.stage("complete_current_conditioned_search_and_decision_quality"):
                        pipeline.main()
                    document = load(output/"dataset_results.json")
                    if len(document["assets"]) != 1 or document["assets"][0]["id"] != plan["asset_id"]:
                        raise ValueError("Exactly the declared raw asset must be processed")
                    selected = next((row for row in document["assets"][0]["methods"]
                        if row["id"] == "sharedatlas_quality_guarded"), None)
                    if (sorted(activity["initial_methods_executed"]) != sorted(method.INITIAL_IDS)
                            or sorted(row["method_id"] for row in activity["initial_native_commands"]) != sorted(method.INITIAL_IDS)):
                        raise ValueError("Every original initial source must be attempted exactly once")
            except BaseException as failure:
                error = {"type": type(failure).__name__, "message": str(failure), "traceback": traceback.format_exc()}
    except BaseException as failure:
        error = {"type": type(failure).__name__, "message": str(failure), "traceback": traceback.format_exc()}
    try:
        performance = perf.report()
    except BaseException as failure:
        performance = {"measurement_complete": False, "runtime_seconds": None, "peak_memory_mb": None,
            "resource_error": f"{type(failure).__name__}: {failure}", "processes": []}
    performance.update(version=VERSION, asset_id=plan["asset_id"], dataset=plan["dataset"],
        runtime_scope=config["scope"], all_executed_candidate_and_decision_quality_work_included=True,
        all_baseline_initialization_and_envelope_quality_included=True,
        final_common_quality_evaluation="independent final storedRGB8 reporting in a different process; intrinsic search SAE/FLIP INCLUDED",
        old_selected_output_replayed=False, old_candidate_portfolio_used=False,
        activity=activity, subprocess_events=events, algorithm_completed_without_exception=error is None,
        error=error)
    methods = document["assets"][0]["methods"] if document is not None else observed_rows
    outcome = {"asset_id": plan["asset_id"], "dataset": plan["dataset"],
        "algorithm_completed": error is None, "selected": selected, "methods": methods,
        "initial_baselines": {name: next((row for row in methods if row["id"] == name),
            {"id": name, "status": "not_completed", "reason": "Search terminated before a result row was produced"})
            for name in method.base.METHODS},
        "own_initial": {name: next((row for row in methods if row["id"] == name),
            {"id": name, "status": "not_completed", "reason": "Search terminated before a result row was produced"})
            for name in ("sharedatlas_8start", "sharedatlas_8start_adaptive")},
        "candidate_failures": [row for row in methods if row.get("status") != "ok"],
        "subprocess_failures": [row for row in events if row.get("exception") or row.get("returncode", 0) not in (0, 2)],
        "error": error, "all_generated_artifacts_preserved": True}
    save(worker/"performance.json", performance)
    save(worker/"outcome.json", outcome)
    save(worker/"frozen_manifest.json", {"asset_id": plan["asset_id"], "dataset": plan["dataset"],
        "artifacts": {str(path.resolve()): digest(path) for path in worker.rglob("*") if path.is_file()},
        "algorithm_outcome": str(worker/"outcome.json"), "performance": str(worker/"performance.json"),
        "old_selected_output_or_pilot_cost_used": False})


def bound_evaluator_document(document: dict, actual_png: Path) -> tuple[dict, dict | None]:
    from sharedatlas.stored_texture import stored_texture_descriptor

    result = copy.deepcopy(document)
    lineage = result.pop("texture_retiling", None)
    result["stored_texture"] = stored_texture_descriptor(actual_png, result)
    result["evaluation_binding"] = "Evaluation-only copy: geometry unchanged, load the algorithm's exact finalRGB8 rather than rebake/reconstruct it"
    return result, lineage


def compare_own_initial(row: dict, reference: dict, mesh: Path) -> dict:
    import numpy as np
    from PIL import Image
    from sharedatlas.stored_texture import geometry_sha256

    assert_hashes(reference["reference_files"])
    result = {"actual_status": row["status"], "old_status": reference["status"],
        "status_equal": row["status"] == reference["status"], "old_cost_reused": False,
        "all_semantic_fields_match": False}
    if row["status"] != "ok" or reference["status"] != "ok":
        return result
    try:
        uv = Path(row["provenance"]).parent/"uv.json"
        png = Path(load(Path(row["quality_metrics"]))["artifacts"]["atlas"])
        fresh, old = load(uv), load(Path(reference["uv"]))
        with Image.open(png) as a, Image.open(reference["png"]) as b:
            pixels = a.mode == b.mode == "RGB" and np.array_equal(np.asarray(a), np.asarray(b))
        checks = {"geometry": geometry_sha256(fresh) == geometry_sha256(old),
            "partition": method.topology_hash(fresh, mesh, int(row["stored_charts"])) == method.topology_hash(
                old, mesh, int(reference["old_row"]["stored_charts"])),
            "actual_rgb8": bool(pixels) and method.rgb8_png(png) and method.rgb8_png(Path(reference["png"])),
            "quality_storage": all(method.quality_checks(row, reference["old_row"]).values())}
        result.update(checks=checks, all_semantic_fields_match=all(checks.values()))
    except Exception as failure:
        result["error"] = f"{type(failure).__name__}: {failure}"
    return result


def evaluate(control: Path, entry: dict, worker: Path, directory: Path) -> dict:
    from sharedatlas.conditioned_baseline_proof import compare_fresh_baseline

    directory.mkdir(parents=True, exist_ok=False)
    config, plan = load(control/"configuration.json"), load(Path(entry["plan"]))
    manifest = load(worker/"frozen_manifest.json")
    assert_hashes(manifest["artifacts"])
    outcome, performance = load(worker/"outcome.json"), load(worker/"performance.json")
    peak = public_peak(performance)
    result = {"asset_id": entry["asset_id"], "dataset": entry["dataset"], "index": entry["index"],
        "status": "algorithm_failed", "algorithm_outcome": outcome,
        "measurement_complete": peak is not None, "runtime_seconds": performance.get("runtime_seconds"),
        "peak_memory_mib": peak, "old_output_compatibility_gate": False,
        "worker_manifest_sha256": digest(worker/"frozen_manifest.json"), "baselines": {}}
    baseline_refs = load(Path(entry["qa_plan"]))
    for name in method.base.METHODS:
        fresh = outcome["initial_baselines"][name]
        try:
            proof = compare_fresh_baseline(fresh, baseline_refs["methods"][name], Path(plan["mesh"]))
        except Exception as failure:
            proof = {"all_exact": False, "reuse_construction_cost": None,
                "comparison_status": "reference_integrity_error", "error": f"{type(failure).__name__}: {failure}"}
        result["baselines"][name] = {"actual": fresh, "previous_construction_proof": proof}
    result["own_initial"] = {}
    for name, fresh in outcome["own_initial"].items():
        try:
            proof = compare_own_initial(fresh, baseline_refs["own_initial"][name], Path(plan["mesh"]))
        except Exception as failure:
            proof = {"all_semantic_fields_match": False, "old_cost_reused": False,
                "error": f"{type(failure).__name__}: {failure}"}
        result["own_initial"][name] = {"actual": fresh, "old_output_proof": proof}
    selected = outcome["selected"]
    if outcome["algorithm_completed"] and (selected is None or selected.get("status") != "ok"):
        result["status"] = "no_certified_feasible_final"
    if outcome["algorithm_completed"] and selected is not None and selected.get("status") == "ok":
        try:
            result.update(certify_selected(config, plan, selected, directory))
            pipeline = importlib.import_module("sharedatlas.run_sota_dataset")
            quality_pass, storage_pass = pipeline.dominance_guard_checks(
                list(outcome["initial_baselines"].values()), {"status": "ok", **result["selected"]})
            result["fresh_baseline_guard_rechecked"] = {"quality_pass": quality_pass, "storage_pass": storage_pass,
                "targets": pipeline.quality_guard_targets(list(outcome["initial_baselines"].values()))}
            if not quality_pass or not storage_pass:
                result["status"] = "independent_final_guard_failed"
        except Exception as failure:
            result.update(status="final_qa_failed", final_qa_error=f"{type(failure).__name__}: {failure}",
                final_qa_traceback=traceback.format_exc())
    if peak is None:
        result["resource_status"] = "incomplete_measurement_no_cost_mean"
    else:
        result["resource_status"] = "complete"
    save(directory/"result.json", result)
    save(directory/"frozen_manifest.json", {"artifacts": {str(path.resolve()): digest(path)
        for path in directory.rglob("*") if path.is_file()}, "worker_manifest_sha256": result["worker_manifest_sha256"]})
    return result


def certify_selected(config: dict, plan: dict, selected: dict, directory: Path) -> dict:
    import numpy as np
    from PIL import Image
    from sharedatlas.paper_l2_stretch import l2_stretch, load_obj_face_uvs
    from sharedatlas.paper_surface_metrics import evaluate_surface_metrics
    from sharedatlas.stored_texture import geometry_sha256

    original_uv = Path(selected["provenance"]).parent/"uv.json"
    document = load(original_uv)
    if (document.get("repeat_groups") or document.get("merged_boundary_orbits")
            or any(face.get("canonical_face", face["face"]) != face["face"] for face in document["faces"])):
        raise ValueError("The formal cohort must retain one-to-one physical faces without reuse or merging")
    actual_png = Path(load(Path(selected["quality_metrics"]))["artifacts"]["atlas"])
    if not method.rgb8_png(actual_png):
        raise ValueError("The algorithm must produce a real RGB8PNG, not a preview or implicit image conversion")
    bound, lineage = bound_evaluator_document(document, actual_png)
    bound_path = directory/"bound_final_rgb8_uv.json"
    save(bound_path, bound)
    if lineage is not None:
        save(directory/"original_retiling_lineage.json", lineage)
    if geometry_sha256(bound) != geometry_sha256(document):
        raise ValueError("Final evaluation must not transform UV geometry")
    topology = method.topology_hash(document, Path(plan["mesh"]), int(selected["stored_charts"]))
    validity_path = directory/"independent_native_validity.json"
    command = [plan["executable"], "--mesh", plan["mesh"], "--gutter", "4",
        "--validate-packed-uv", str(bound_path), "--diagnostic-output", str(validity_path)]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=600, check=False)
    save(directory/"native_validation_execution.json", {"command": command, "returncode": completed.returncode,
        "stdout": completed.stdout, "stderr": completed.stderr, "outside_algorithm_measurement": True})
    if completed.returncode not in (0, 2) or not validity_path.is_file():
        raise ValueError("Independent final native validator did not complete")
    certificate = load(validity_path)
    if certificate.get("valid") is not True or certificate["minimum_gutter_px"] < 4-1e-9:
        raise ValueError("Independent final validity/gutter certificate rejected the selected output")
    stretch = l2_stretch(load_obj_face_uvs(Path(plan["mesh"])), document, plan["input_resolution"])
    save(directory/"sander_metrics.json", stretch)
    qa = config["quality_reporting"]
    metrics = evaluate_surface_metrics(Path(plan["mesh"]), bound_path,
        input_resolution=plan["input_resolution"], input_texture_texels=plan["input_texture_texels"],
        source_texture_path=Path(plan["source_texture"]) if plan.get("source_texture") else None,
        repeat_manifest_path=None, sae_samples=qa["sae_samples"], render_size=qa["render_size"],
        pixels_per_degree=qa["pixels_per_degree"], padding=qa["padding"],
        atlas_output=directory/"actual_atlas_evaluated.png", reference_render_output=directory/"reference.png",
        test_render_output=directory/"reconstructed.png", flip_output=directory/"flip.png",
        precomputed_unique_covered_pixels=certificate["unique_covered_pixels"])
    save(directory/"surface_metrics.json", metrics)
    with Image.open(actual_png) as original_image, Image.open(directory/"actual_atlas_evaluated.png") as evaluated_image:
        if not np.array_equal(np.asarray(original_image), np.asarray(evaluated_image)):
            raise ValueError("Final quality must evaluate every actual algorithm RGB8 pixel, not a new bake")
    storage = metrics["storage"]
    reported = {"atlas_width": int(document["atlas_width"]), "atlas_height": int(document["atlas_height"]),
        "texture_texels": int(storage["output_texture_texels"]),
        "texture_texel_ratio": float(storage["output_to_input_texel_ratio"]),
        "occupancy": float(storage["occupancy"]), "canonical_charts": int(selected["stored_charts"]),
        "stored_charts": int(selected["stored_charts"]), "physical_charts": selected.get("physical_charts"),
        "l2_stretch": float(stretch["l2_stretch"]), "linf_stretch": float(stretch["linf_stretch"]),
        "sae_rgb255": float(metrics["sae"]["sae_rgb255"]), "flip_mean": float(metrics["flip"]["mean"])}
    if not all(math.isfinite(value) for value in reported.values() if isinstance(value, (int, float))):
        raise ValueError("Formal quality/storage values must be finite")
    checks = method.quality_checks(reported, {key: value for key, value in selected.items() if key in reported})
    if not all(checks.values()):
        save(directory/"algorithm_vs_final_quality.json", checks)
        raise ValueError("The independent final evaluator differs from the values used in algorithm selection")
    return {"status": "ok", "selected": {**reported,
        "selected_candidate_id": selected.get("selected_candidate_id"),
        "quality_guard": selected.get("quality_guard"), "geometry_sha256": geometry_sha256(document),
        "topology_sha256": topology, "actual_rgb8_png": str(actual_png), "actual_rgb8_sha256": digest(actual_png)},
        "final_native_valid": True, "actual_rgb8_evaluated_exactly": True,
        "algorithm_vs_final_quality_checks": checks, "original_uv_sha256": digest(original_uv),
        "bound_evaluator_input_sha256": digest(bound_path)}


def run_one(control: Path, entry: dict) -> dict:
    token = f"{entry['index']:02d}"
    worker, qa = Path(entry["worker"]), control/"q"/token
    execution = control/"q"/f"{token}_execution.json"
    if execution.exists():
        raise FileExistsError("Formal outcomes are immutable; no silent rerun or old-pilot substitution")
    env = dict(os.environ, PYTHONPATH=str(ROOT/"python"), PYTHONUNBUFFERED="1")
    env.update({name: "2" for name in method.base.THREAD_ENV})
    result = {**entry, "status": "execution_failed", "measurement_complete": False}
    commands = [[sys.executable, "-B", "-m", MODULE, "algorithm", "--control", str(control),
        "--plan", entry["plan"], "--worker", str(worker)],
        [sys.executable, "-B", "-m", MODULE, "evaluate", "--control", str(control),
            "--plan", entry["plan"], "--worker", str(worker), "--result", str(qa)]]
    try:
        with (control/"logs"/f"{token}.log").open("x", encoding="utf-8") as stream:
            for command in commands:
                completed = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
                if completed.returncode:
                    raise RuntimeError(f"Fresh {command[4]} process failed with code{completed.returncode}")
        result.update(load(qa/"result.json"))
    except Exception as failure:
        result.update(error=f"{type(failure).__name__}: {failure}", traceback=traceback.format_exc())
        if (worker/"performance.json").is_file():
            p = load(worker/"performance.json")
            result.update(measurement_complete=public_peak(p) is not None,
                runtime_seconds=p.get("runtime_seconds"), peak_memory_mib=public_peak(p))
        if (worker/"outcome.json").is_file():
            outcome = load(worker/"outcome.json")
            result.update(algorithm_outcome=outcome, baselines={name: {"actual": row,
                "previous_construction_proof": {"reuse_construction_cost": None,
                    "comparison_status": "common_qa_process_failed"}}
                for name, row in outcome["initial_baselines"].items()})
    save(execution, result)
    print(f"{entry['dataset']}/{entry['asset_id']}: {result['status']}", flush=True)
    return result


QUALITY_KEYS = ("l2_stretch", "linf_stretch", "texture_texel_ratio", "texture_texels", "sae_rgb255",
    "flip_mean", "occupancy", "atlas_width", "atlas_height", "canonical_charts")


def dataset_summary(rows: list[dict], expected_n: int) -> dict:
    if len(rows) != expected_n or len({row["asset_id"] for row in rows}) != expected_n:
        raise ValueError("Every predeclared asset must appear exactly once, including failures")
    valid = [row for row in rows if row["status"] == "ok"]
    measured = [row for row in rows if row.get("measurement_complete") is True]
    valid_measured = [row for row in valid if row.get("measurement_complete") is True]
    result = {"attempted_n": expected_n, "valid_output_n": len(valid), "failed_or_infeasible_n": expected_n-len(valid),
        "complete_measurement_n": len(measured), "quality_means_valid_n": len(valid),
        "valid_output_complete_measurement_n": len(valid_measured),
        "quality_storage_means": {key: statistics.fmean(row["selected"][key] for row in valid)
            for key in QUALITY_KEYS} if valid else None,
        "runtime_seconds_all_attempts": statistics.fmean(row["runtime_seconds"] for row in measured)
            if len(measured) == expected_n else None,
        "peak_memory_mib_all_attempts": statistics.fmean(row["peak_memory_mib"] for row in measured)
            if len(measured) == expected_n else None,
        "runtime_seconds_valid_outputs": statistics.fmean(row["runtime_seconds"] for row in valid_measured)
            if valid and len(valid_measured) == len(valid) else None,
        "peak_memory_mib_valid_outputs": statistics.fmean(row["peak_memory_mib"] for row in valid_measured)
            if valid and len(valid_measured) == len(valid) else None,
        "failures": [{"asset_id": row["asset_id"], "status": row["status"], "error": row.get("error")}
            for row in rows if row["status"] != "ok"], "baselines": {}}
    for name in method.base.METHODS:
        outcomes = [row.get("baselines", {}).get(name, {"actual": {"id": name, "status": "not_completed"},
            "previous_construction_proof": {"reuse_construction_cost": None}}) for row in rows]
        actual_valid = [outcome for outcome in outcomes if outcome["actual"].get("status") == "ok"]
        reusable = [outcome["previous_construction_proof"].get("reuse_construction_cost") for outcome in actual_valid]
        values = [{**outcome["actual"], "canonical_charts": outcome["actual"].get("canonical_charts",
            outcome["actual"].get("stored_charts"))} for outcome in actual_valid]
        all_costs = bool(actual_valid) and all(value is not None for value in reusable)
        result["baselines"][name] = {"attempted_n": expected_n, "actual_valid_n": len(actual_valid),
            "actual_status_counts": {status: sum(outcome["actual"].get("status") == status for outcome in outcomes)
                for status in sorted({outcome["actual"].get("status", "missing") for outcome in outcomes})},
            "quality_storage_means": {key: statistics.fmean(row[key] for row in values)
                if all(row.get(key) is not None for row in values) else None for key in QUALITY_KEYS} if actual_valid else None,
            "construction_cost_reuse_n": sum(value is not None for value in reusable),
            "all_actual_valid_baseline_costs_proved": all_costs,
            "construction_runtime_seconds_valid_outputs": statistics.fmean(value["runtime_seconds"] for value in reusable)
                if all_costs else None,
            "construction_peak_memory_mib_valid_outputs": statistics.fmean(value["peak_memory_mb"] for value in reusable)
                if all_costs else None,
            "cost_reuse_proofs": [outcome["previous_construction_proof"] for outcome in outcomes]}
    return result


def run(control: Path) -> None:
    from tools.wait_sketchfab_baseline_performance import CoordinatorMutex

    config, lock = load(control/"configuration.json"), load(control/"lock.json")
    checked_config(config)
    assert_hashes({**lock["watched_inputs"], **lock["implementations"], **lock["snapshots"]})
    if (control/"coordinator_started.json").exists() or (control/"summary.json").exists():
        raise FileExistsError("Preserve any previous formal cohort; no automatic retry or pilot reuse")
    states = {entry["asset_id"]: "pending" for entry in config["plans"]}
    mutex = threading.Lock()
    with CoordinatorMutex(control):
        save(control/"coordinator_started.json", {"pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat(),
            "formal_fresh_n": 47, "old_pilots_included": False, "command": sys.argv})

        def work(entry):
            with mutex:
                states[entry["asset_id"]] = "running"
                atomic(control/"progress.json", {"state": "running", "assets": states, "total": 47,
                    "completed": sum(value not in ("pending", "running") for value in states.values())})
            try:
                result = run_one(control, entry)
            except Exception as failure:
                result = {**entry, "status": "unhandled_execution_failure", "measurement_complete": False,
                    "error": f"{type(failure).__name__}: {failure}", "traceback": traceback.format_exc()}
            with mutex:
                states[entry["asset_id"]] = result["status"]
                atomic(control/"progress.json", {"state": "running", "assets": states, "total": 47,
                    "completed": sum(value not in ("pending", "running") for value in states.values())})
            return result

        results = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {pool.submit(work, entry): entry for entry in config["plans"]}
            for future in as_completed(futures):
                results.append(future.result())
        results.sort(key=lambda row: row["index"])
        summaries = {dataset: dataset_summary([row for row in results if row["dataset"] == dataset], n)
            for dataset, n in config["dataset_counts"].items()}
        assert_hashes({**lock["watched_inputs"], **lock["implementations"], **lock["snapshots"],
            **lock["baseline_reference_files"]})
        save(control/"summary.json", {"version": VERSION, "new_current_cohort": True, "attempted_n": 47,
            "all_attempts_retained": True, "old_outputs_or_pilot_costs_in_formal_means": False,
            "old_output_match_required": False, "datasets": summaries, "assets": results,
            "performance_scope": config["scope"], "memory_unit": "MiB"})
        paths = {str(path.resolve()): digest(path) for path in control.rglob("*") if path.is_file()
            and path.name not in ("progress.json", "progress.tmp", "frozen_manifest.json")}
        for entry in config["plans"]:
            worker = Path(entry["worker"])
            if (worker/"frozen_manifest.json").is_file():
                m = load(worker/"frozen_manifest.json")
                assert_hashes(m["artifacts"])
                paths.update(m["artifacts"])
                paths[str(worker/"frozen_manifest.json")] = digest(worker/"frozen_manifest.json")
        save(control/"frozen_manifest.json", {"artifacts": paths, "attempted_n": 47,
            "dataset_counts": config["dataset_counts"], "all_attempts_retained": True,
            "old_quality_results_modified": False, "version": VERSION})
        atomic(control/"progress.json", {"state": "completed_frozen" if all(row["status"] == "ok"
            and row["measurement_complete"] for row in results) else "completed_frozen_with_failures",
            "completed": 47, "total": 47, "assets": states})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "algorithm", "evaluate"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--control", type=Path, default=ROOT/"build/experiments/guarded47d")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    control = args.control.resolve()
    if args.command == "prepare":
        print(prepare(args.config), flush=True)
    elif args.command == "run":
        run(control)
    elif args.command == "algorithm":
        algorithm(control, args.plan.resolve(), args.worker.resolve())
    else:
        entry = next(row for row in load(control/"configuration.json")["plans"]
            if Path(row["plan"]).resolve() == args.plan.resolve())
        evaluate(control, entry, args.worker.resolve(), args.result.resolve())


if __name__ == "__main__":
    main()
