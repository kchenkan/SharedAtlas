"""Two explicitly authorized fresh raw-input g4-fix pilots, never a full cohort.

The frozen D/C/original code and results are not edited.  This new controller
uses private source-bound generators/selectors/main after measurement hooks,
then applies the v2 carved contract to its NEW outputs in a fresh QA process.
Preparing code or importing this module does not freeze or start an experiment.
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
import time
import traceback

from tools import run_conditioned_current_cohort as previous


ROOT = Path(__file__).resolve().parents[2]
MODULE = "tools.run_native_g4_raw_pilots"
VERSION = "raw-conditioned-native-g4-two-pilots-v2"
CONFIG = ROOT/"configs/native_g4_raw_pilots_v2.json"
SOURCE_D_MANIFEST_SHA256 = "8a9bd67670898584762c803bb543f43b58ecca0c868a3a301555cf19f6ffabce"
load, save, digest, assert_hashes = previous.load, previous.save, previous.digest, previous.assert_hashes
method = previous.method
IMPLEMENTATIONS = (
    "python/tools/run_native_g4_raw_pilots.py", "python/tests/test_native_g4_raw_pilots.py",
    "python/sharedatlas/native_raster_gate.py", "python/sharedatlas/native_certified_repair_copies.py",
    "python/sharedatlas/native_certified_search.py", "python/tests/test_native_raster_gate.py",
    "python/tests/test_native_certified_search.py", "python/sharedatlas/carved_lineage_qa.py",
    "python/sharedatlas/carved_lineage_qa_v2.py", "python/tools/posthoc_carved_selected_qa.py",
    "python/tools/posthoc_carved_selected_qa_v2.py", "python/tests/test_carved_posthoc_v2.py",
)


def checked_config(config: dict) -> None:
    expected = {"version": VERSION, "output_root": "build/experiments/guarded_native_g4_pilot_v2",
        "worker_root": "build/g4p2", "source_raw_protocol": "build/experiments/guarded47d",
        "source_D_frozen_manifest_sha256": SOURCE_D_MANIFEST_SHA256,
        "assets": [{"source_index": 22, "asset_id": "abra", "dataset": "sketchfab64"},
                   {"source_index": 38, "asset_id": "saw_bidenhander_sword", "dataset": "sketchfab64"}],
        "outer_workers": 2, "blas_threads_per_worker": 2, "sample_interval_seconds": .1,
        "mode": "texture-size", "full_cohort_expansion": False,
        "scheduling_policy": "Both fresh measured algorithms finish and freeze before any serial fresh common QA begins",
        "corner_tolerance_px": 1e-7, "global_overlap_normalized_uv_area_epsilon": 1e-12,
        "quality_reporting": {"sae_samples": 200000, "render_size": 512, "pixels_per_degree": 67.,
            "padding": 2, "comparison_absolute_tolerance": 1e-8, "comparison_relative_tolerance": 1e-9}}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Exactly the two proposed assets and unchanged quality/performance protocol are required")
    if "plans" in config and (len(config["plans"]) != 2 or config.get("count") != 2
            or {(row["index"], row["asset_id"]) for row in config["plans"]}
            != {(22, "abra"), (38, "saw_bidenhander_sword")}):
        raise ValueError("Prepared plans cannot expand or replace the two pilots")


def _require_frozen_source(path: Path, frozen: dict) -> str:
    actual = digest(path)
    if frozen["artifacts"].get(str(path)) != actual:
        raise ValueError(f"Source protocol file differs from the fixed D manifest: {path}")
    return actual


def _copy_declared_raw(source: Path, target: Path, *, source_plan: Path,
                       source_lock: dict, source_frozen: dict) -> dict:
    """Verify original raw bytes in both frozen D and declared input lock."""
    declarations = [value for value in (
        source_lock["watched_inputs"].get(str(source)),
        source_lock["algorithm_inputs_by_plan"].get(str(source_plan), {}).get(str(source))) if value is not None]
    actual = _require_frozen_source(source, source_frozen)
    if not declarations or any(expected != actual for expected in declarations):
        raise ValueError("Original D raw configuration SHA is missing or changed before copying")
    document = load(source)
    save(target, document)
    if load(target) != document:
        raise ValueError("New raw configuration must have identical JSON semantics")
    return {"source_raw_config": str(source), "source_raw_config_sha256": actual,
            "new_raw_config_sha256": digest(target), "json_semantics_identical": True,
            "copy_policy": "Identical parsed JSON; serialization is allowed to differ"}


def prepare(config_path: Path) -> Path:
    """Future explicit freeze step; not called by code authoring or tests."""
    config = load(config_path)
    checked_config(config)
    control, workers = ROOT/config["output_root"], ROOT/config["worker_root"]
    if control.exists() or workers.exists():
        raise FileExistsError("Fresh pilot roots required; never overwrite or reuse an attempt")
    source = ROOT/config["source_raw_protocol"]
    source_manifest_path = source/"frozen_manifest.json"
    if digest(source_manifest_path) != config["source_D_frozen_manifest_sha256"]:
        raise ValueError("D frozen manifest differs from the independently audited fixed source")
    source_frozen = load(source_manifest_path)
    for path in (source/"configuration.json", source/"lock.json"):
        _require_frozen_source(path, source_frozen)
    source_config, source_lock = load(source/"configuration.json"), load(source/"lock.json")
    source_entries = {row["index"]: row for row in source_config["plans"]}
    if source_config.get("search_knobs") != method.KNOBS:
        raise ValueError("The complete frozen numerical search budget must be unchanged")
    control.mkdir(parents=True)
    for name in ("raw", "p", "logs", "q", "snapshot"):
        (control/name).mkdir()
    watched = {str(config_path.resolve()): digest(config_path), str(source/"configuration.json"): digest(source/"configuration.json"),
               str(source/"lock.json"): digest(source/"lock.json"), str(source_manifest_path): digest(source_manifest_path)}
    by_plan, plans = {}, []
    for item in config["assets"]:
        entry = source_entries[item["source_index"]]
        if any(entry[key] != item[key] for key in ("asset_id", "dataset")):
            raise ValueError("The raw cohort identity differs from the predeclared two pilots")
        old_path = Path(entry["plan"])
        _require_frozen_source(old_path, source_frozen)
        old = load(old_path)
        if source_lock["watched_inputs"].get(str(old_path)) != digest(old_path) or old["search_knobs"] != method.KNOBS:
            raise ValueError("Source raw protocol/hash/budget changed")
        raw_path = control/"raw"/f"{entry['index']:02d}.json"
        raw_copy = _copy_declared_raw(Path(old["raw_config"]), raw_path,
            source_plan=old_path, source_lock=source_lock, source_frozen=source_frozen)
        plan = {**old, "raw_config": str(raw_path), "study_version": VERSION,
                "old_selected_output_is_not_an_input_or_constraint": True, "raw_copy_provenance": raw_copy}
        plan_path = control/"p"/f"{entry['index']:02d}.json"
        save(plan_path, plan)
        inputs = {str(path): digest(path) for path in (plan_path, raw_path, Path(plan["mesh"]),
                   Path(plan["source_texture"]), Path(plan["executable"]), Path(plan["uvatlas_tool"]))}
        for field in ("mesh", "source_texture"):
            if inputs[plan[field]] != plan[field+"_sha256"]:
                raise ValueError("Raw mesh or source albedo changed")
        ignored = plan.get("ignored_implicit_repeat")
        if ignored:
            path = Path(ignored["path"])
            if digest(path) != ignored["sha256"]:
                raise ValueError("The exact-path ignored later manifest changed")
            inputs[str(path)] = ignored["sha256"]
        by_plan[str(plan_path)] = inputs
        watched.update(inputs)
        watched[str(old_path)] = digest(old_path)
        watched[old["raw_config"]] = raw_copy["source_raw_config_sha256"]
        plans.append({"index": entry["index"], "asset_id": entry["asset_id"], "dataset": entry["dataset"],
                      "plan": str(plan_path), "worker": str(workers/f"w{entry['index']:02d}")})
    config.update(plans=plans, count=2, search_knobs=method.KNOBS,
                  quality_contract="v2 uniform carved-lineage/constructor/native4 contract applied to new selected outputs; no old D status is reused")
    save(control/"configuration.json", config)
    watched[str(control/"configuration.json")] = digest(control/"configuration.json")
    implementations = dict(source_lock["implementations"])
    implementations.update({str(ROOT/name): digest(ROOT/name) for name in IMPLEMENTATIONS})
    snapshots = {}
    for index, (name, expected) in enumerate(implementations.items()):
        path = control/"snapshot"/f"{index:02d}_{Path(name).name}"
        shutil.copy2(name, path)
        if digest(path) != expected:
            raise ValueError("Implementation changed while snapshotting")
        snapshots[str(path)] = expected
    save(control/"lock.json", {"watched_inputs": watched, "algorithm_inputs_by_plan": by_plan,
        "implementations": implementations, "snapshots": snapshots})
    previous.atomic(control/"progress.json", {"state": "prepared_awaiting_review_and_authorization", "completed": 0, "total": 2})
    return control


def _native_runner(perf):
    """Adapt the same active session, not subprocess.run or a nested observer."""
    def run(command, *, cwd, env, timeout, accepted_returncodes=(0,)):
        completed = perf.run_native(command, cwd=cwd, env=env, timeout=timeout,
            check=False, label="native_g4_acceptance_or_final_backstop")
        if completed.returncode not in accepted_returncodes:
            raise subprocess.CalledProcessError(completed.returncode, command)
    return run


def _candidate_inventory(output: Path, rows: list[dict]) -> list[dict]:
    identities = {row.get("id"): row.get("status") for row in rows}
    return [{"candidate_id": path.parent.name, "uv": str(path),
             "recorded_status": identities.get(path.parent.name, "materialized_without_result_row"),
             "quality_exists": (path.parent/"quality_metrics.json").is_file(),
             "validity_exists": (path.parent/"validity.json").is_file()}
            for path in sorted(output.glob("assets/*/*/uv.json"))]


def algorithm(control: Path, plan_path: Path, worker: Path) -> None:
    from sharedatlas.native_certified_search import create_native_certified_search
    from sharedatlas.native_raster_gate import NativeRasterCertifier
    from sharedatlas.standalone_perf_measurement_external import ExternalPerformanceSession

    lock, config, plan = load(control/"lock.json"), load(control/"configuration.json"), load(plan_path)
    assert_hashes({**lock["algorithm_inputs_by_plan"][str(plan_path)], **lock["implementations"]})
    if worker.exists() or any(os.environ.get(name) != "2" for name in method.base.THREAD_ENV):
        raise ValueError("A fresh worker and the original env2 are required")
    worker.mkdir(parents=True)
    pipeline = importlib.import_module("sharedatlas.run_sota_dataset")
    output, document, selected = worker/"o", None, None
    activity, events, observed_rows, generation_calls = {}, [], [], []
    error, certifier, namespace = None, None, None
    perf = ExternalPerformanceSession(sample_interval_s=.1, monitor_directory=worker/"monitor")
    try:
        with perf:
            original_native = perf.run_native

            def tracked_native(command, **options):
                event = {"command": list(command), "started_monotonic_seconds": time.perf_counter()}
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
                    # Both the source-bound private copies and the certifier
                    # are created only after the same outer hooks are active.
                    with perf.stage("prepare_private_g4_namespace_inside_algorithm"):
                        certifier = NativeRasterCertifier(executable=Path(plan["executable"]), repository=ROOT,
                            environment=dict(os.environ), timeout=600, diagnostic_root=worker/"native_g4/cache",
                            runner=_native_runner(perf))
                        namespace = create_native_certified_search(pipeline, certifier=certifier,
                            mesh=Path(plan["mesh"]), diagnostic_root=worker/"native_g4/selectors")
                        for name, function in namespace.generators.items():
                            def observe_generator(*args, _function=function, _name=name, **options):
                                begun = time.perf_counter()
                                record = {"generator": _name, "started_monotonic_seconds": begun}
                                generation_calls.append(record)
                                try:
                                    rows = _function(*args, **options)
                                    observed_rows.extend(copy.deepcopy(rows))
                                    record["candidate_ids"] = [row["id"] for row in rows]
                                    return rows
                                except BaseException as failure:
                                    record["exception"] = f"{type(failure).__name__}: {failure}"
                                    raise
                                finally:
                                    record["inclusive_wall_seconds"] = time.perf_counter()-begun
                            namespace.main.__globals__[name] = observe_generator
                    sys.argv = method.cli_arguments(plan, output)
                    with perf.stage("complete_raw_search_decision_quality_and_native_g4"):
                        namespace.main()
                    document = load(output/"dataset_results.json")
                    if len(document["assets"]) != 1 or document["assets"][0]["id"] != plan["asset_id"]:
                        raise ValueError("Exactly the declared raw asset must be processed")
                    selected = next((row for row in document["assets"][0]["methods"]
                        if row["id"] == "sharedatlas_quality_guarded"), None)
                    if (sorted(activity["initial_methods_executed"]) != sorted(method.INITIAL_IDS)
                            or sorted(row["method_id"] for row in activity["initial_native_commands"]) != sorted(method.INITIAL_IDS)):
                        raise ValueError("Every original initial source must be freshly attempted exactly once")
            except BaseException as failure:
                error = {"type": type(failure).__name__, "message": str(failure), "traceback": traceback.format_exc()}
    except BaseException as failure:
        error = {"type": type(failure).__name__, "message": str(failure), "traceback": traceback.format_exc()}
    try:
        performance = perf.report()
    except BaseException as failure:
        performance = {"measurement_complete": False, "runtime_seconds": None, "peak_memory_mb": None,
                       "processes": [], "resource_error": f"{type(failure).__name__}: {failure}"}
    performance.update(version=VERSION, asset_id=plan["asset_id"], dataset=plan["dataset"],
        runtime_scope=config["construction_scope"], activity=activity, subprocess_events=events,
        generator_calls=generation_calls, native_g4_attempts=certifier.attempts if certifier else [],
        final_selector_checks=namespace.backstop.calls if namespace else [],
        implementation_bindings=namespace.implementation_bindings if namespace else {},
        all_intrinsic_search_and_envelope_quality_included=True, old_selected_output_or_quality_read=False,
        separate_common_final_qa=True, error=error)
    rows = document["assets"][0]["methods"] if document is not None else observed_rows
    outcome = {"index": plan["index"], "asset_id": plan["asset_id"], "dataset": plan["dataset"],
        "algorithm_completed": error is None, "selected": selected, "methods": rows, "error": error,
        "initial_baselines": {name: next((row for row in rows if row["id"] == name),
            {"id": name, "status": "not_completed"}) for name in method.base.METHODS},
        "own_initial": {name: next((row for row in rows if row["id"] == name),
            {"id": name, "status": "not_completed"}) for name in ("sharedatlas_8start", "sharedatlas_8start_adaptive")},
        "candidate_failures": [row for row in rows if row.get("status") != "ok"],
        "subprocess_failures": [event for event in events if event.get("exception") or event.get("returncode", 0) not in (0, 2)],
        "materialized_candidate_inventory": _candidate_inventory(output, rows),
        "all_generated_artifacts_preserved": True, "old_output_cost_reassignment": False}
    save(worker/"performance.json", performance)
    save(worker/"outcome.json", outcome)
    save(worker/"frozen_manifest.json", {"artifacts": {str(path.resolve()): digest(path)
        for path in worker.rglob("*") if path.is_file()}, "version": VERSION,
        "performance": str(worker/"performance.json"), "algorithm_outcome": str(worker/"outcome.json")})


def certify_new_selected(config: dict, plan: dict, outcome: dict, frozen: dict, directory: Path) -> dict:
    """Uniform NEW-output QA, never dispatch on an old D/posthoc status."""
    import numpy as np
    from tools import posthoc_carved_selected_qa_v2 as evaluation

    selected = outcome["selected"]
    uv = Path(selected["provenance"]).parent/"uv.json"
    document = load(uv)
    png = Path(load(Path(selected["quality_metrics"]))["artifacts"]["atlas"])
    assert_hashes({str(path): frozen["artifacts"][str(path)] for path in (uv, png,
                   Path(selected["provenance"]), Path(selected["quality_metrics"]))})
    if document.get("texture_retiling") is None:
        result = previous.certify_selected(config, plan, selected, directory)
        result["final_qa_contract"] = "fresh strict noncarved actual-RGB8/native4/quality"
        return result
    contract = evaluation.contract
    certificate, bound_path = evaluation._native_gate(plan, evaluation._bound(document, png), directory)
    provenance = load(Path(selected["provenance"]))
    source_id = provenance["source_method_id"]
    source_uv = uv.parent.parent/source_id/"uv.json"
    source = load(source_uv)
    if frozen["artifacts"].get(str(source_uv)) != digest(source_uv):
        raise ValueError("Carved source must be this NEW worker's exact frozen source")
    mesh_faces, original_partition = method.base.load_source_chart_topology(Path(plan["mesh"]))
    lineage = contract.validate_lineage(mesh_faces, original_partition, source, document,
        expected_source_sha256=provenance["source_uv_sha256"], actual_source_sha256=digest(source_uv),
        tolerance_px=config["corner_tolerance_px"])
    save(directory/"lineage_partition_proof.json", lineage)
    if certificate["chart_count"] != lineage["packing_piece_count"] or selected["stored_charts"] != lineage["packing_piece_count"]:
        raise ValueError("Native, lineage and recorded packing-piece counts differ")
    overlap = contract.check_global_positive_area_overlap(document,
        area_epsilon=config["global_overlap_normalized_uv_area_epsilon"])
    source_row = next(row for row in outcome["methods"] if row["id"] == source_id)
    source_png = Path(load(Path(source_row["quality_metrics"]))["artifacts"]["atlas"])
    if frozen["artifacts"].get(str(source_png)) != digest(source_png):
        raise ValueError("Source RGB8 must be this NEW worker's exact frozen artifact")
    regenerated = evaluation._source_pixels(plan, source)
    if not np.array_equal(regenerated, evaluation._rgb8(source_png)):
        raise ValueError("Source RGB8 differs from its immutable raw-input bake")
    support = contract.check_texels_and_support(source, document, regenerated,
        evaluation._rgb8(png), gutter_px=4, padding=2)
    reported = evaluation._final_quality(plan, config, selected, document, bound_path, png, certificate, directory)
    return {"status": "ok", "selected": reported, "final_qa_contract": contract.VERSION,
            "lineage": lineage, "global_overlap": overlap, "texels_and_support": support,
            "new_selected_uv_sha256": digest(uv), "new_selected_actual_png_sha256": digest(png),
            "new_source_uv_sha256": digest(source_uv), "new_source_rgb8_sha256": digest(source_png)}


def evaluate(control: Path, entry: dict, target: Path) -> dict:
    lock = load(control/"lock.json")
    assert_hashes({**lock["watched_inputs"], **lock["implementations"], **lock["snapshots"]})
    target.mkdir(parents=True, exist_ok=False)
    plan, config = load(Path(entry["plan"])), load(control/"configuration.json")
    worker = Path(entry["worker"])
    frozen = load(worker/"frozen_manifest.json")
    assert_hashes(frozen["artifacts"])
    outcome, performance = load(worker/"outcome.json"), load(worker/"performance.json")
    peak = previous.public_peak(performance)
    result = {"index": entry["index"], "asset_id": entry["asset_id"], "dataset": entry["dataset"],
        "status": "algorithm_failed", "algorithm_outcome": outcome, "measurement_complete": peak is not None,
        "runtime_seconds": performance.get("runtime_seconds"), "peak_memory_mib": peak,
        "worker_manifest_sha256": digest(worker/"frozen_manifest.json"), "new_algorithm_execution": True,
        "old_D_status_or_cost_reused": False, "initial_baselines": outcome["initial_baselines"]}
    selected = outcome.get("selected")
    if outcome["algorithm_completed"] and (selected is None or selected.get("status") != "ok"):
        result["status"] = "no_certified_feasible_final"
    if outcome["algorithm_completed"] and selected is not None and selected.get("status") == "ok":
        try:
            result.update(certify_new_selected(config, plan, outcome, frozen, target))
            pipeline = importlib.import_module("sharedatlas.run_sota_dataset")
            quality, storage = pipeline.dominance_guard_checks(list(outcome["initial_baselines"].values()), result["selected"])
            result["fresh_baseline_guard"] = {"quality_pass": quality, "storage_pass": storage,
                "targets": pipeline.quality_guard_targets(list(outcome["initial_baselines"].values()))}
            if not quality or not storage:
                result["status"] = "independent_final_guard_failed"
        except Exception as failure:
            result.update(status="final_qa_failed", final_qa_error=f"{type(failure).__name__}: {failure}",
                          final_qa_traceback=traceback.format_exc())
    save(target/"result.json", result)
    save(target/"frozen_manifest.json", {"artifacts": {str(path): digest(path) for path in target.rglob("*")
        if path.is_file()}, "worker_manifest_sha256": result["worker_manifest_sha256"]})
    return result


def summary(results: list[dict]) -> dict:
    if len(results) != 2 or {row["index"] for row in results} != {22, 38}:
        raise ValueError("Retain both declared pilots including failures")
    valid = [row for row in results if row["status"] == "ok"]

    def costs(rows):
        complete = bool(rows) and all(row.get("measurement_complete") is True and all(
            isinstance(row.get(key), (int, float)) and math.isfinite(row[key]) and row[key] > 0
            for key in ("runtime_seconds", "peak_memory_mib")) for row in rows)
        return {"n": len(rows), "complete": complete,
            "mean_runtime_seconds": statistics.fmean(row["runtime_seconds"] for row in rows) if complete else None,
            "mean_peak_memory_mib": statistics.fmean(row["peak_memory_mib"] for row in rows) if complete else None}

    return {"version": VERSION, "attempted_n": 2, "valid_output_n": len(valid),
            "all_attempts_retained": True, "all_attempt_costs": costs(results), "valid_output_costs": costs(valid),
            "old_D_rows_or_costs_modified": False, "automatic_full47_continuation": False,
            "assets": sorted(results, key=lambda row: row["index"])}


def checked_authorization(control: Path, path: Path) -> None:
    authorization = load(path)
    expected = {"authorized_action": "run_exactly_two_raw_g4_pilots_once", "cpu_released": True,
                "allow_full47": False, "configuration_sha256": digest(control/"configuration.json"),
                "lock_sha256": digest(control/"lock.json")}
    if authorization.get("approved_by") != "root" or any(authorization.get(key) != value for key, value in expected.items()):
        raise ValueError("Explicit root-reviewed configuration/hash and CPU-release authorization required")


def _run_fresh_process(control: Path, entry: dict, action: str) -> subprocess.CompletedProcess:
    if action not in ("algorithm", "evaluate"):
        raise ValueError("Only a fresh algorithm or common-QA process may be launched")
    environment = dict(os.environ, PYTHONPATH=str(ROOT/"python"), PYTHONUNBUFFERED="1")
    environment.update({name: "2" for name in method.base.THREAD_ENV})
    command = [sys.executable, "-B", "-m", MODULE, action, "--control", str(control),
               "--index", str(entry["index"])]
    with (control/"logs"/f"{entry['index']:02d}_{action}.log").open("x", encoding="utf-8") as stream:
        return subprocess.run(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)


def _failed_execution(entry: dict, failure: str) -> dict:
    result = {**entry, "status": "execution_failed", "measurement_complete": False,
              "runtime_seconds": None, "peak_memory_mib": None, "failure": failure}
    performance_path = Path(entry["worker"])/"performance.json"
    if performance_path.is_file():
        performance = load(performance_path)
        result["runtime_seconds"] = performance.get("runtime_seconds")
        try:
            result["peak_memory_mib"] = previous.public_peak(performance)
            result["measurement_complete"] = result["peak_memory_mib"] is not None
        except Exception as resource_failure:
            result["resource_error"] = f"{type(resource_failure).__name__}: {resource_failure}"
    return result


def _run_algorithm(control: Path, entry: dict) -> dict:
    """Only measured construction; never launch common QA in this thread."""
    try:
        completed = _run_fresh_process(control, entry, "algorithm")
        if completed.returncode:
            raise RuntimeError(f"Fresh algorithm process exited {completed.returncode}")
        manifest_path = Path(entry["worker"])/"frozen_manifest.json"
        # A zero exit without a frozen performance/outcome is not a completed
        # algorithm phase, even though the operating-system child has exited.
        for name in ("frozen_manifest.json", "performance.json", "outcome.json"):
            if not (Path(entry["worker"])/name).is_file():
                raise ValueError("Algorithm exited without its frozen performance/outcome")
        return {**entry, "status": "algorithm_process_exited_and_frozen", "algorithm_stage_complete": True,
                "worker_manifest": str(manifest_path), "algorithm_returncode": completed.returncode}
    except Exception as failure:
        return {**_failed_execution(entry, f"{type(failure).__name__}: {failure}"),
                "algorithm_stage_complete": False}


def _verify_algorithm_freeze(entry: dict) -> str:
    """Audit hashes only after BOTH measured algorithm processes have exited."""
    manifest_path = Path(entry["worker"])/"frozen_manifest.json"
    manifest = load(manifest_path)
    assert_hashes(manifest["artifacts"])
    for name in ("performance.json", "outcome.json"):
        path = Path(entry["worker"])/name
        if manifest["artifacts"].get(str(path)) != digest(path):
            raise ValueError("Algorithm exited without its frozen performance/outcome")
    return digest(manifest_path)


def _run_evaluation(control: Path, entry: dict) -> dict:
    """Called serially only after the complete algorithm-phase barrier."""
    try:
        completed = _run_fresh_process(control, entry, "evaluate")
        if completed.returncode:
            raise RuntimeError(f"Fresh common QA process exited {completed.returncode}")
        return load(control/"q"/f"{entry['index']:02d}/result.json")
    except Exception as failure:
        return _failed_execution(entry, f"{type(failure).__name__}: {failure}")


def _final_artifact_files(control: Path, worker_root: Path) -> dict[str, str]:
    """Exclude mutable coordinator state/outer logs, retain closed child logs.

    The reused CoordinatorMutex is a Windows named kernel mutex, not an
    on-disk lock.  Root-level .lock/.tmp files are nevertheless excluded so a
    future lock-file implementation cannot leave a dangling frozen hash.
    """
    files = {}
    for root in (control, worker_root):
        for path in root.rglob("*"):
            if not path.is_file() or path == control/"frozen_manifest.json":
                continue
            if path.parent == control and (path.suffix.lower() in (".log", ".tmp", ".lock")
                    or path.name in ("progress.json", "status.json", "coordinator.pid")):
                continue
            files[str(path)] = digest(path)
    return files


def run(control: Path, authorization_path: Path) -> None:
    from tools.wait_sketchfab_baseline_performance import CoordinatorMutex

    config, lock = load(control/"configuration.json"), load(control/"lock.json")
    checked_config(config)
    checked_authorization(control, authorization_path)
    assert_hashes({**lock["watched_inputs"], **lock["implementations"], **lock["snapshots"]})
    with CoordinatorMutex(control):
        if (control/"started.json").exists():
            raise FileExistsError("One fresh pair only; no implicit retry")
        save(control/"started.json", {"pid": os.getpid(), "utc": datetime.now(timezone.utc).isoformat(),
            "command": sys.argv, "authorization": str(authorization_path), "authorization_sha256": digest(authorization_path)})
        algorithm_results = {}
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = {executor.submit(_run_algorithm, control, entry): entry for entry in config["plans"]}
            for future in as_completed(futures):
                entry = futures[future]
                try:
                    result = future.result()
                except Exception as failure:
                    result = {**_failed_execution(entry, f"{type(failure).__name__}: {failure}"),
                              "algorithm_stage_complete": False}
                algorithm_results[entry["index"]] = result
                previous.atomic(control/"progress.json", {"state": "algorithms_running",
                    "algorithms_exited": len(algorithm_results), "completed": 0, "total": 2})
        # Exiting the executor joins BOTH algorithm subprocess-launch threads.
        # Every successful one is exited and its performance/outcome frozen;
        # a failed one is also exited and preserved before any common QA.
        for entry in config["plans"]:
            stage = algorithm_results[entry["index"]]
            if stage["algorithm_stage_complete"]:
                try:
                    stage["worker_manifest_sha256"] = _verify_algorithm_freeze(entry)
                except Exception as failure:
                    algorithm_results[entry["index"]] = {
                        **_failed_execution(entry, f"Freeze audit failed:{type(failure).__name__}: {failure}"),
                        "algorithm_stage_complete": False}
        save(control/"algorithm_phase.json", {"all_algorithm_processes_exited": True,
            "attempted_n": 2, "results": [algorithm_results[row["index"]] for row in config["plans"]]})
        results = []
        for entry in config["plans"]:
            previous.atomic(control/"progress.json", {"state": "serial_independent_qa",
                "algorithms_exited": 2, "qa_index": entry["index"], "completed": len(results), "total": 2})
            stage = algorithm_results[entry["index"]]
            result = _run_evaluation(control, entry) if stage["algorithm_stage_complete"] else copy.deepcopy(stage)
            result["algorithm_phase_result"] = stage
            results.append(result)
            save(control/"q"/f"{entry['index']:02d}_execution.json", result)
        report = summary(results)
        report["common_qa_started_only_after_all_algorithm_processes_exited"] = True
        save(control/"summary.json", report)
        files = _final_artifact_files(control, ROOT/config["worker_root"])
        save(control/"frozen_manifest.json", {"artifacts": files, "version": VERSION,
            "all_attempts_retained": True, "old_results_modified": False, "full47_started": False})
        previous.atomic(control/"progress.json", {"state": "completed_frozen" if report["valid_output_n"] == 2
            else "completed_frozen_with_failures", "completed": 2, "valid_outputs": report["valid_output_n"], "total": 2})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "algorithm", "evaluate"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--control", type=Path, default=ROOT/"build/experiments/guarded_native_g4_pilot_v2")
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--index", type=int, choices=(22, 38))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.config)
    elif args.action == "run":
        if args.authorization is None:
            parser.error("run requires an explicit root-reviewed --authorization file")
        run(args.control, args.authorization)
    else:
        entry = next(row for row in load(args.control/"configuration.json")["plans"] if row["index"] == args.index)
        if args.action == "algorithm":
            algorithm(args.control, Path(entry["plan"]), Path(entry["worker"]))
        else:
            evaluate(args.control, entry, args.control/"q"/f"{entry['index']:02d}")


if __name__ == "__main__":
    main()
