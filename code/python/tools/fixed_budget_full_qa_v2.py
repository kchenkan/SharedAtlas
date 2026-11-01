"""QA-only correction of three required renderer-output arguments.

Reads the235 completed original algorithms. Never constructs, packs, optimizes,
restarts, or measures a method. Every original result/status is immutable.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import inspect
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import FunctionType

from tools import run_fixed_budget_full_cohort as previous


ROOT = previous.ROOT
MODULE = "tools.fixed_budget_full_qa_v2"
VERSION = "fixed-budget-full47-supplemental-qa-v2"
SOURCE_SHA256 = "01320c96add1bcb3144eed07d42c3e3b8592962949d222e2adea7459626ef4f3"
if hashlib.sha256(Path(previous.__file__).read_bytes()).hexdigest() != SOURCE_SHA256:
    raise RuntimeError("The immutable measured v1 controller changed")
load, save, digest, hashes, atomic = previous.load, previous.save, previous.digest, previous.hashes, previous.atomic


def corrected_certifier_ast():
    tree = ast.parse(inspect.getsource(previous.certify_output))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "evaluate_surface_metrics"]
    if len(calls) != 1:
        raise ValueError("Expected exactly the reviewed single common metric call")
    paths = {"reference_render_output": "reference.png", "test_render_output": "reconstructed.png", "flip_output": "flip.png"}
    if any(keyword.arg in paths for keyword in calls[0].keywords):
        raise ValueError("Refuse an already-patched or changed original call")
    for name, filename in paths.items():
        calls[0].keywords.append(ast.keyword(arg=name,
            value=ast.BinOp(left=ast.Name(id="directory", ctx=ast.Load()), op=ast.Div(), right=ast.Constant(filename))))
    return ast.fix_missing_locations(tree)


_private = dict(vars(previous))
_tree = corrected_certifier_ast()
_tree.body.insert(0, ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0))
exec(compile(ast.fix_missing_locations(_tree), str(Path(__file__).resolve())+":private-certifier", "exec"), _private)
certify_output = _private["certify_output"]
for _name in ("evaluate", "independent_envelope"):
    _function = getattr(previous, _name)
    _clone = FunctionType(_function.__code__, _private, _function.__name__, _function.__defaults__, _function.__closure__)
    _clone.__kwdefaults__ = copy.copy(_function.__kwdefaults__)
    _clone.__annotations__ = dict(_function.__annotations__)
    _private[_name] = _clone
evaluate = _private["evaluate"]
independent_envelope = _private["independent_envelope"]


def checked(config):
    expected = {"version": VERSION, "source_control": "build/experiments/fixed_budget_full47_v1",
        "source_runner_sha256": SOURCE_SHA256, "output_root": "build/experiments/fixed_budget_full47_qa_v2",
        "expected_attempts": 235, "workers": 1, "algorithm_reruns": False,
        "method_costs_remeasured": False, "old_results_modified": False}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Only the unchanged235 algorithms' independent QA is authorized")


def prepare(config_path):
    config = load(config_path)
    checked(config)
    source, target = ROOT/config["source_control"], ROOT/config["output_root"]
    if target.exists():
        raise FileExistsError("Preserve every prior supplemental QA attempt")
    progress = load(source/"progress.json")
    if progress.get("state") != "completed_frozen" or progress.get("algorithm_completed") != 235 or progress.get("qa_completed") != 235:
        raise ValueError("Wait for the original coordinator to finish and freeze; do not race its live QA")
    frozen_path = source/"frozen_manifest.json"
    frozen, original_config = load(frozen_path), load(source/"configuration.json")
    if len(original_config["plans"]) != 235 or len({entry["index"] for entry in original_config["plans"]}) != 235:
        raise ValueError("All235 original attempts must be represented exactly once")
    ended = load(source/"all_algorithms_terminated.json")
    if ended.get("count") != 235 or not ended.get("all_algorithm_processes_exited") or ended.get("systemic_failure_halt"):
        raise ValueError("Only an already-completed full algorithm cohort can receive supplemental QA")
    watch = {str(config_path.resolve()): digest(config_path), str(frozen_path): digest(frozen_path)}
    for path in (source/"configuration.json", source/"lock.json", source/"summary.json", source/"all_algorithms_terminated.json"):
        if frozen["artifacts"].get(str(path)) != digest(path):
            raise ValueError("Original final control evidence changed")
        watch[str(path)] = digest(path)
    case_inputs, plans = {}, sorted(original_config["plans"], key=lambda row: row["index"])
    for entry in plans:
        worker = Path(entry["worker"])
        manifest = worker/"frozen_manifest.json"
        if frozen["worker_manifests"].get(str(worker)) != digest(manifest):
            raise ValueError("The original completed algorithm manifest changed")
        inputs = {**load(manifest)["artifacts"], str(manifest): digest(manifest)}
        for path in (Path(entry["plan"]), Path(entry["qa_plan"]), source/"q"/f"{entry['index']:03d}.json"):
            if frozen["artifacts"].get(str(path)) != digest(path):
                raise ValueError("Original plan/reference/QA status changed")
            inputs[str(path)] = digest(path)
        case_inputs[str(entry["index"])] = inputs
    original_lock = load(source/"lock.json")
    watch.update(original_lock["qa_reference_inputs"])
    watch.update(original_lock["preparation_provenance_only"])
    for mapping in original_lock["algorithm_inputs_by_plan"].values():
        watch.update(mapping)
    hashes(watch)
    target.mkdir(parents=True)
    for name in ("q", "logs", "snapshot"):
        (target/name).mkdir()
    configuration = {**original_config, **config, "plans": plans, "source_control": str(source),
        "original_manifest_sha256": digest(frozen_path), "original_QA_statuses_preserved": True}
    save(target/"configuration.json", configuration)
    watch[str(target/"configuration.json")] = digest(target/"configuration.json")
    implementations, snapshots = {}, {}
    relative_paths = (*previous.IMPLEMENTATIONS, "python/tools/fixed_budget_full_qa_v2.py", "python/tests/test_fixed_budget_full_qa_v2.py")
    for index, name in enumerate(relative_paths):
        path = ROOT/name
        destination = target/"snapshot"/f"{index:02d}_{path.name}"
        shutil.copy2(path, destination)
        implementations[str(path)] = digest(path)
        snapshots[str(destination)] = digest(destination)
    save(target/"lock.json", {"watch": watch, "case_inputs": case_inputs,
        "implementations": implementations, "snapshots": snapshots,
        "original_manifest_sha256": digest(frozen_path)})
    save(target/"progress.json", {"state": "prepared_awaiting_authorization", "completed": 0, "total": 235})
    return target


def evaluate_case(control, index):
    configuration, lock = load(control/"configuration.json"), load(control/"lock.json")
    entry = next(row for row in configuration["plans"] if row["index"] == index)
    hashes({**lock["implementations"], **lock["snapshots"], **lock["case_inputs"][str(index)]})
    original_qa = load(Path(configuration["source_control"])/"q"/f"{index:03d}.json")
    begun = time.perf_counter()
    result = evaluate(control, entry)
    result.update(original_QA_status=original_qa["status"], original_QA_status_modified=False,
        source_algorithm_rerun=False, original_method_cost_remeasured=False,
        supplemental_QA_seconds_not_method_time=time.perf_counter()-begun,
        source_worker_manifest_sha256=digest(Path(entry["worker"])/"frozen_manifest.json"))
    hashes(lock["case_inputs"][str(index)])
    save(control/"q"/f"{index:03d}.json", result)
    return result


def run(control, authorization):
    config, lock, auth = load(control/"configuration.json"), load(control/"lock.json"), load(authorization)
    if (not auth.get("root_approved") or auth.get("configuration_sha256") != digest(control/"configuration.json")
            or auth.get("lock_sha256") != digest(control/"lock.json")):
        raise ValueError("Root authorization must bind this exact supplemental config and lock")
    if (control/"started.json").exists():
        raise FileExistsError("No duplicate or implicit retry of supplemental QA")
    hashes({**lock["watch"], **lock["implementations"], **lock["snapshots"]})
    save(control/"started.json", {"pid": os.getpid(), "command": sys.argv, "serial_QA_only": True, "algorithm_reruns": False})
    environment = dict(os.environ, PYTHONPATH=str(ROOT/"python"), **dict.fromkeys(previous.THREAD_ENV, "2"))
    results = []
    for entry in sorted(config["plans"], key=lambda row: row["index"]):
        log = control/"logs"/f"{entry['index']:03d}.log"
        result_path = control/"q"/f"{entry['index']:03d}.json"
        with log.open("x", encoding="utf-8") as stream:
            completed = subprocess.run([sys.executable, "-B", "-m", MODULE, "evaluate", "--control", str(control),
                "--index", str(entry["index"])], cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        if completed.returncode or not result_path.is_file():
            performance = load(Path(entry["worker"])/"performance.json")
            original_qa = load(Path(config["source_control"])/"q"/f"{entry['index']:03d}.json")
            save(result_path, {**entry, "status": "supplemental_QA_execution_failed", "log": str(log),
                "original_QA_status": original_qa["status"], "original_QA_status_modified": False,
                "runtime_seconds": performance.get("runtime_seconds"), "peak_memory_mib": performance.get("peak_memory_mb"),
                "measurement_complete": performance.get("measurement_complete", False), "source_algorithm_rerun": False})
        results.append(load(result_path))
        atomic(control/"progress.json", {"state": "serial_supplemental_QA", "completed": len(results), "total": 235})
    datasets = {dataset: {method: previous.aggregate([row for row in results if row["dataset"] == dataset and row["method"] == method])
        for method in previous.METHODS} for dataset in config["datasets"]}
    save(control/"summary.json", {"version": VERSION, "planned_n": 235, "attempted_n": 235,
        "all_original_algorithms_preserved": True, "original_QA_statuses_modified": False,
        "algorithm_reruns": False, "method_measurement_reruns": False,
        "original_manifest_sha256": config["original_manifest_sha256"], "datasets": datasets, "results": results})
    hashes({**lock["watch"], **lock["implementations"], **lock["snapshots"]})
    atomic(control/"progress.json", {"state": "completed_supplemental_QA_frozen", "completed": 235, "total": 235})
    save(control/"frozen_manifest.json", {"artifacts": {str(path): digest(path) for path in control.rglob("*")
        if path.is_file() and path.name not in ("progress.json", "progress.tmp", "frozen_manifest.json")},
        "source_manifest_sha256": config["original_manifest_sha256"], "algorithm_reruns": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "evaluate"))
    parser.add_argument("--config", type=Path, default=ROOT/"configs/fixed_budget_full_qa_v2.json")
    parser.add_argument("--control", type=Path, default=ROOT/"build/experiments/fixed_budget_full47_qa_v2")
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(args.config.resolve()))
    elif args.command == "run":
        run(args.control.resolve(), args.authorization.resolve())
    else:
        evaluate_case(args.control.resolve(), args.index)


if __name__ == "__main__":
    main()
