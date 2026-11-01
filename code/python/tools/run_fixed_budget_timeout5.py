"""Five complete fresh methods, then one235-entry independent QA overlay.

No partial-child replay or timing stitching. Original235 artifacts and costs
remain immutable; only the five predeclared entries are replaced in final means.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import copy
import inspect
import os
from pathlib import Path
import shutil
import subprocess
import sys

from tools import run_fixed_budget_full_cohort as original

ROOT = original.ROOT
MODULE = "tools.run_fixed_budget_timeout5"
VERSION = "fixed-budget-five-complete-method-supplements-v2"
SOURCE_SHA256 = "01320c96add1bcb3144eed07d42c3e3b8592962949d222e2adea7459626ef4f3"
INDICES = (117, 118, 158, 182, 183)
IDENTITIES = {"117": ["sketchfab64", "chinese_chess", "xatlas_official"],
    "118": ["sketchfab64", "chinese_chess", "conditioned"],
    "158": ["sketchfab64", "jar_with_dragon", "conditioned"],
    "182": ["sketchfab64", "patch_of_heaven", "xatlas_official"],
    "183": ["sketchfab64", "patch_of_heaven", "conditioned"]}
load, save, digest, hashes, atomic = original.load, original.save, original.digest, original.hashes, original.atomic
if digest(original.__file__) != SOURCE_SHA256:
    raise RuntimeError("The original measured controller changed")


def algorithm_ast():
    tree = ast.parse(inspect.getsource(original.algorithm))
    changed = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        for keyword in node.keywords:
            if keyword.arg == "timeout" and isinstance(keyword.value, ast.Constant) and keyword.value.value == 600:
                name = ast.unparse(node.func)
                changed.append(name)
                keyword.value = ast.Constant(21600)
    if sorted(changed) != sorted(("perf.run_native", "pipeline.source_parameterization_validity", "NativeRasterCertifier", "pipeline.method_result")):
        raise ValueError("Expected exactly the four reviewed construction watchdog sites")
    return ast.fix_missing_locations(tree)


_private = dict(vars(original))
_private.update(VERSION=VERSION, MODULE=MODULE)
_tree = algorithm_ast()
_tree.body.insert(0, ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0))
exec(compile(ast.fix_missing_locations(_tree), str(Path(__file__).resolve())+":private-21600-algorithm", "exec"), _private)
_complete_algorithm = _private["algorithm"]


def checked(config):
    expected = {"version": VERSION, "source_control": "build/experiments/fixed_budget_full47_v1",
        "source_runner_sha256": SOURCE_SHA256, "output_root": "build/experiments/fixed_budget_timeout5_v2",
        "worker_root": "build/fbt5", "algorithm_indices": list(INDICES), "native_timeout_seconds": 21600,
        "expected_identities": IDENTITIES,
        "outer_workers": 2, "blas_threads_per_worker": 2, "sample_interval_seconds": .1,
        "final_QA_workers": 1, "final_overlay_n": 235, "old_results_modified": False, "table2_modified": False}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Only the five complete, explicitly authorized21600-second supplements are permitted")


def validate_overlay(source_plans, overlay):
    old = {entry["index"]: entry for entry in source_plans}
    if set(old) != set(range(235)) or {entry["index"] for entry in overlay} != set(old):
        raise ValueError("The final overlay must retain every original235 identity")
    if {entry["index"] for entry in overlay if entry["fresh_supplement"]} != set(INDICES):
        raise ValueError("Only the five fixed entries can be substituted")
    for entry in overlay:
        original_entry = old[entry["index"]]
        if any(entry[key] != original_entry[key] for key in ("index", "dataset", "asset_id", "method", "qa_plan")):
            raise ValueError("Replacement must preserve the case and its comparison-only historical reference")
        if entry["fresh_supplement"]:
            if entry["plan"] == original_entry["plan"] or entry["worker"] == original_entry["worker"]:
                raise ValueError("A replacement must execute the complete method in fresh paths")
        elif {key: value for key, value in entry.items() if key != "fresh_supplement"} != original_entry:
            raise ValueError("An uncensored original entry was altered")


def prepare(config_path):
    config = load(config_path)
    checked(config)
    source, control, workers = ROOT/config["source_control"], ROOT/config["output_root"], ROOT/config["worker_root"]
    if control.exists() or workers.exists():
        raise FileExistsError("Preserve all previous attempts; use the predeclared fresh roots once")
    progress = load(source/"progress.json")
    if progress.get("state") != "completed_frozen" or progress.get("algorithm_completed") != 235:
        raise ValueError("Original235 coordinator must have exited and frozen")
    source_manifest = load(source/"frozen_manifest.json")
    source_config, source_lock = load(source/"configuration.json"), load(source/"lock.json")
    if len(source_config["plans"]) != 235:
        raise ValueError("The original complete235-entry population is required")
    watched = {str(config_path.resolve()): digest(config_path), str(source/"frozen_manifest.json"): digest(source/"frozen_manifest.json")}
    for path in (source/"configuration.json", source/"lock.json", source/"summary.json", source/"all_algorithms_terminated.json"):
        if source_manifest["artifacts"].get(str(path)) != digest(path):
            raise ValueError("Original completed cohort control changed")
        watched[str(path)] = digest(path)
    control.mkdir(parents=True)
    for name in ("p", "logs", "q", "snapshot"):
        (control/name).mkdir()
    overlay, algorithms, inputs = [], [], {}
    for entry in sorted(source_config["plans"], key=lambda row: row["index"]):
        item = copy.deepcopy(entry)
        plan_path = Path(entry["plan"])
        if source_manifest["artifacts"].get(str(plan_path)) != digest(plan_path):
            raise ValueError("Original algorithm plan changed")
        plan = load(plan_path)
        old_worker = Path(entry["worker"])
        old_manifest_path = old_worker/"frozen_manifest.json"
        if source_manifest["worker_manifests"].get(str(old_worker)) != digest(old_manifest_path):
            raise ValueError("Original completed worker manifest changed")
        watched[str(old_manifest_path)] = digest(old_manifest_path)
        old_manifest = load(old_manifest_path)
        for name in ("performance.json", "outcome.json"):
            path = old_worker/name
            if old_manifest["artifacts"].get(str(path)) != digest(path):
                raise ValueError("Original campaign status/performance changed")
            watched[str(path)] = digest(path)
        if entry["index"] in INDICES:
            if [entry[key] for key in ("dataset", "asset_id", "method")] != config["expected_identities"][str(entry["index"])]:
                raise ValueError("Supplemented identity changed")
            new_plan = {**plan, "native_timeout_seconds": 21600,
                "source_plan_sha256": digest(plan_path), "complete_fresh_method_not_partial_replay": True}
            path = control/"p"/f"{entry['index']:03d}.json"
            save(path, new_plan)
            item.update(plan=str(path), worker=str(workers/f"w{entry['index']:03d}"), fresh_supplement=True)
            algorithms.append(item)
            inherited = dict(source_lock["algorithm_inputs_by_plan"][str(plan_path)])
            inherited.pop(str(plan_path))
            inputs[str(path)] = {**inherited, str(path): digest(path)}
        else:
            item["fresh_supplement"] = False
            manifest = Path(entry["worker"])/"frozen_manifest.json"
            if source_manifest["worker_manifests"].get(entry["worker"]) != digest(manifest):
                raise ValueError("Original uncensored output manifest changed")
        overlay.append(item)
    if len(algorithms) != 5 or {row["index"] for row in overlay} != set(range(235)):
        raise ValueError("Exactly230 original plus five fresh replacements are required")
    validate_overlay(source_config["plans"], overlay)
    configuration = {**source_config, **config, "plans": overlay, "algorithm_plans": algorithms,
        "original_source_control": str(source), "source_manifest_sha256": digest(source/"frozen_manifest.json"),
        "construction_scope": source_config["construction_scope"]}
    save(control/"configuration.json", configuration)
    watched[str(control/"configuration.json")] = digest(control/"configuration.json")
    implementations, snapshots = {}, {}
    paths = (*original.IMPLEMENTATIONS, "python/tools/fixed_budget_full_qa_v2.py", "python/tests/test_fixed_budget_full_qa_v2.py",
        "python/tools/run_fixed_budget_timeout5.py", "python/tests/test_fixed_budget_timeout5.py")
    for index, name in enumerate(paths):
        path = ROOT/name
        destination = control/"snapshot"/f"{index:02d}_{path.name}"
        shutil.copy2(path, destination)
        implementations[str(path)] = digest(path)
        snapshots[str(destination)] = digest(destination)
    save(control/"lock.json", {"implementations": implementations, "snapshots": snapshots, "watched": watched,
        "algorithm_inputs_by_plan": inputs, "source_lock": source_lock,
        "source_manifest_sha256": configuration["source_manifest_sha256"]})
    save(control/"progress.json", {"state": "prepared_awaiting_authorization", "algorithm_completed": 0,
        "algorithm_total": 5, "final_QA_completed": 0, "final_QA_total": 235})
    return control


def algorithm(control, plan_path, worker):
    _complete_algorithm(control, plan_path, worker)
    save(worker/"supplement_protocol.json", {"source_index": load(plan_path)["index"],
        "new_watchdog_seconds": 21600, "old_watchdog_seconds": 600,
        "modified_timeout_sites": ["baseline perf.run_native", "source preflight", "NativeRasterCertifier", "pipeline.method_result"],
        "whole_fresh_method": True, "old_output_or_child_timing_used": False,
        "artifact_hashes_deferred_until_all_five_algorithms_exit": True})


def overlay_lock(control, config, lock):
    """Only called after every fresh algorithm process has terminated."""
    cases = {}
    source = Path(config["original_source_control"])
    old_frozen = load(source/"frozen_manifest.json")
    for entry in config["plans"]:
        worker = Path(entry["worker"])
        manifest = worker/"frozen_manifest.json"
        if not entry["fresh_supplement"] and old_frozen["worker_manifests"].get(str(worker)) != digest(manifest):
            raise ValueError("Original230 output manifest changed")
        mapping = {**load(manifest)["artifacts"], str(manifest): digest(manifest)}
        for path in (Path(entry["plan"]), Path(entry["qa_plan"])):
            mapping[str(path)] = digest(path)
        cases[str(entry["index"])] = mapping
    hashes({**lock["watched"], **lock["implementations"], **lock["snapshots"], **lock["source_lock"]["qa_reference_inputs"]})
    save(control/"overlay_QA_lock.json", {"case_inputs": cases, "source_manifest_sha256": config["source_manifest_sha256"],
        "five_fresh_complete_replacements": list(INDICES), "no_algorithm_processes_active": True})


def evaluate_case(control, index):
    from tools import fixed_budget_full_qa_v2 as corrected
    config, lock, qa_lock = load(control/"configuration.json"), load(control/"lock.json"), load(control/"overlay_QA_lock.json")
    hashes({**lock["implementations"], **lock["snapshots"], **qa_lock["case_inputs"][str(index)]})
    entry = next(row for row in config["plans"] if row["index"] == index)
    result = corrected.evaluate(control, entry)
    result.update(original_or_supplement="fresh_complete21600_supplement" if entry["fresh_supplement"] else "original_uncensored600_attempt",
        algorithm_rerun_in_QA=False, original600_cost_added_to_supplement=False,
        worker_manifest_sha256=digest(Path(entry["worker"])/"frozen_manifest.json"))
    save(control/"q"/f"{index:03d}.json", result)
    return result


def run(control, authorization):
    config, lock, auth = load(control/"configuration.json"), load(control/"lock.json"), load(authorization)
    checked(config)
    if (not auth.get("root_approved") or auth.get("configuration_sha256") != digest(control/"configuration.json")
            or auth.get("lock_sha256") != digest(control/"lock.json") or not auth.get("authorize_final235_QA_after_five_algorithm_barrier")):
        raise ValueError("Root must authorize these exact five fresh methods and their deterministic final overlay QA")
    if (control/"started.json").exists():
        raise FileExistsError("No duplicate/retry")
    hashes({**lock["watched"], **lock["implementations"], **lock["snapshots"]})
    for mapping in lock["algorithm_inputs_by_plan"].values():
        hashes(mapping)
    save(control/"started.json", {"pid": os.getpid(), "command": sys.argv, "new_algorithm_count": 5})
    environment = dict(os.environ, PYTHONPATH=str(ROOT/"python"), **dict.fromkeys(original.THREAD_ENV, "2"))
    def execute(entry):
        log = control/"logs"/f"a{entry['index']:03d}.log"
        with log.open("x", encoding="utf-8") as stream:
            result = subprocess.run([sys.executable, "-B", "-m", MODULE, "algorithm", "--control", str(control),
                "--plan", entry["plan"], "--worker", entry["worker"]], cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        return {**entry, "returncode": result.returncode, "sanity": original.algorithm_sanity(entry)}
    remaining, records, halted = list(config["algorithm_plans"]), [], False
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {}
        while remaining or pending:
            while not halted and remaining and len(pending) < 2:
                entry = remaining.pop(0)
                pending[pool.submit(execute, entry)] = entry
            if not pending:
                break
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                entry = pending.pop(future)
                try:
                    record = future.result()
                except Exception as failure:
                    record = {**entry, "sanity": {"passed": False, "error": f"{type(failure).__name__}: {failure}"}}
                halted |= not record["sanity"]["passed"]
                records.append(record)
            atomic(control/"progress.json", {"state": "halt_requested_waiting_inflight" if halted else "five_algorithms_running",
                "algorithm_completed": len(records), "algorithm_total": 5, "final_QA_completed": 0, "final_QA_total": 235})
    save(control/"all_five_algorithms_terminated.json", {"results": records, "not_run": remaining,
        "algorithm_process_barrier": True, "systemic_failure": halted})
    if halted:
        atomic(control/"progress.json", {"state": "halted_systemic_failure", "algorithm_completed": len(records),
            "algorithm_total": 5, "final_QA_completed": 0, "final_QA_total": 235})
        return
    for entry in config["algorithm_plans"]:
        worker = Path(entry["worker"])
        save(worker/"frozen_manifest.json", {"artifacts": {str(path): digest(path) for path in worker.rglob("*") if path.is_file()}})
    overlay_lock(control, config, lock)
    results = []
    for entry in sorted(config["plans"], key=lambda row: row["index"]):
        path, log = control/"q"/f"{entry['index']:03d}.json", control/"logs"/f"q{entry['index']:03d}.log"
        with log.open("x", encoding="utf-8") as stream:
            completed = subprocess.run([sys.executable, "-B", "-m", MODULE, "evaluate", "--control", str(control),
                "--index", str(entry["index"])], cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        if completed.returncode or not path.is_file():
            performance = load(Path(entry["worker"])/"performance.json")
            save(path, {**entry, "status": "QA_execution_failed", "log": str(log),
                "runtime_seconds": performance.get("runtime_seconds"), "peak_memory_mib": performance.get("peak_memory_mb"),
                "measurement_complete": performance.get("measurement_complete", False)})
        results.append(load(path))
        atomic(control/"progress.json", {"state": "serial_final_overlay_QA", "algorithm_completed": 5,
            "algorithm_total": 5, "final_QA_completed": len(results), "final_QA_total": 235})
    datasets = {dataset: {method: original.aggregate([row for row in results if row["dataset"] == dataset and row["method"] == method])
        for method in original.METHODS} for dataset in config["datasets"]}
    old_entries = load(Path(config["original_source_control"])/"configuration.json")["plans"]
    all_performance = [("original", entry, load(Path(entry["worker"])/"performance.json")) for entry in old_entries]
    all_performance += [("supplement", entry, load(Path(entry["worker"])/"performance.json")) for entry in config["algorithm_plans"]]
    campaign = [{"attempt_kind": kind, "index": entry["index"], "dataset": entry["dataset"], "asset_id": entry["asset_id"], "method": entry["method"],
        "runtime_seconds": performance.get("runtime_seconds"), "peak_memory_mib": performance.get("peak_memory_mb"),
        "measurement_complete": performance.get("measurement_complete", False), "performance": str(Path(entry["worker"])/"performance.json"),
        "performance_sha256": digest(Path(entry["worker"])/"performance.json"),
        "outcome": str(Path(entry["worker"])/"outcome.json"), "outcome_sha256": digest(Path(entry["worker"])/"outcome.json"),
        "algorithm_completed": load(Path(entry["worker"])/"outcome.json").get("algorithm_completed"),
        "declared_native_timeout": load(Path(entry["worker"])/"outcome.json").get("declared_native_timeout", False),
        "selected_status": (load(Path(entry["worker"])/"outcome.json").get("selected") or {}).get("status", "no_selected_output")}
        for kind, entry, performance in all_performance]
    save(control/"campaign_240_attempts.json", {"attempted_n": 240, "attempts": campaign,
        "not_added_to_final_single_method_times": True})
    save(control/"summary.json", {"version": VERSION, "final_overlay_n": 235, "new_complete_method_attempts": 5,
        "campaign_attempts": 240, "source235_unchanged": True, "replacement_indices": list(INDICES),
        "datasets": datasets, "results": results, "table2_modified": False})
    hashes({**lock["watched"], **lock["implementations"], **lock["snapshots"]})
    atomic(control/"progress.json", {"state": "completed_frozen", "algorithm_completed": 5, "algorithm_total": 5,
        "final_QA_completed": 235, "final_QA_total": 235})
    save(control/"frozen_manifest.json", {"artifacts": {str(path): digest(path) for path in control.rglob("*")
        if path.is_file() and path.name not in ("progress.json", "progress.tmp", "frozen_manifest.json")},
        "fresh_worker_manifests": {entry["worker"]: digest(Path(entry["worker"])/"frozen_manifest.json") for entry in config["algorithm_plans"]}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "algorithm", "evaluate"))
    parser.add_argument("--config", type=Path, default=ROOT/"configs/fixed_budget_timeout5_v2.json")
    parser.add_argument("--control", type=Path, default=ROOT/"build/experiments/fixed_budget_timeout5_v2")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--index", type=int)
    parser.add_argument("--authorization", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(args.config.resolve()))
    elif args.command == "run":
        run(args.control.resolve(), args.authorization.resolve())
    elif args.command == "algorithm":
        algorithm(args.control.resolve(), args.plan.resolve(), args.worker.resolve())
    else:
        evaluate_case(args.control.resolve(), args.index)


if __name__ == "__main__":
    main()
