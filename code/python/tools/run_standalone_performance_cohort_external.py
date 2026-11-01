"""External-observer revision of the frozen standalone performance replay.

The original runner, source helper, recipe budgets and pilot artifacts remain
unchanged. Only this new process-local instrumentation and new control root
replace the in-algorithm polling thread, which substantially perturbed packing.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from typing import Iterator

from tools import run_standalone_performance_cohort as original


REPOSITORY = Path(__file__).resolve().parents[2]
THIS_MODULE = "tools.run_standalone_performance_cohort_external"
EXTERNAL_SUPPORT = "python/sharedatlas/standalone_perf_measurement_external.py"


def prepare(root: Path, original_control: Path, *, sample_interval_s: float = .05) -> Path:
    root, original_control = root.resolve(), original_control.resolve()
    if root != (REPOSITORY / "build/experiments/perf22v2").resolve():
        raise ValueError("Use the explicit new short perf22v2 root")
    if root.exists():
        raise FileExistsError("Preserve previous performance evidence; a fresh v2 control root is required")
    if sample_interval_s not in (.01, .05, .1):
        raise ValueError("Use one of the declared 10/50/100 ms measurement controls")
    suffix = "" if sample_interval_s == .01 else str(round(1000 * sample_interval_s))
    control_root = REPOSITORY / "build/experiments" / f"perf_overhead{suffix}"
    control_path = control_root / "summary.json"
    control = original.load(control_path)
    if (control.get("sample_interval_seconds") != sample_interval_s
            or control.get("same_frontier_geometry_all_four") is not True
            or control.get("timings_corrected") is not False
            or control.get("monitored_over_unmonitored_ratio", float("inf")) > 1.15):
        raise ValueError("Declared observer control failed the preset 15 percent overhead check")
    old_config = original.load(original_control / "configuration.json")
    old_lock = original.load(original_control / "lock.json")
    original.assert_hashes({**old_lock["watched_inputs"], **old_lock["implementations"], **old_lock["snapshots"]})
    if (len(old_config["asset_ids"]) != 22 or old_config["asset_ids"] != sorted(set(old_config["asset_ids"]))
            or old_config["workers"] != 2 or old_config.get("external_baseline_inputs_during_algorithm") != []):
        raise ValueError("The unchanged 22-input, two-worker proposal configuration is required")
    root.mkdir(parents=True, exist_ok=False)
    for directory in ("p", "w", "q", "logs", "snapshot", "pilot"):
        (root / directory).mkdir(exist_ok=False)
    watched = dict(old_lock["watched_inputs"])
    watched[str(original_control / "lock.json")] = original.digest(original_control / "lock.json")
    watched[str(control_path)] = original.digest(control_path)
    watched[str(control_root / "configuration.json")] = original.digest(control_root / "configuration.json")
    plans = []
    for entry in old_config["plans"]:
        if original.load(Path(entry["plan"])).get("external_baseline_inputs") != []:
            raise ValueError("The frozen proposal plan includes competing inputs")
        target = root / "p" / f"{entry['index']:02d}.json"
        shutil.copy2(entry["plan"], target)
        if original.digest(target) != original.digest(Path(entry["plan"])):
            raise ValueError("Frozen CPU source recipe or packing budget changed")
        watched[str(target)] = original.digest(target)
        plans.append({**entry, "plan": str(target)})
    config = {**old_config, "version": "standalone-frozen-proposal-external-performance-v2",
        "plans": plans, "original_control": str(original_control),
        "instrumentation": "independent observer process; no polling thread contends with algorithm Python GIL",
        "performance_sample_interval_seconds": sample_interval_s,
        "memory": f"{1000 * sample_interval_s:.0f} ms target externally sampled simultaneous parent-plus-descendant Windows working sets with exact individual-native-peak floor; MiB",
        "instrumentation_control": {"path": str(control_path), "sha256": original.digest(control_path),
            "order": control["order"], "preset_maximum_observed_overhead_fraction": .15,
            "observed_monitored_over_unmonitored_ratio": control["monitored_over_unmonitored_ratio"],
            "timing_correction_applied": False,
            "scope": "four-run overhead diagnostic, not a guarantee against changing OS load or thermal drift"},
        "algorithm_cli_module": THIS_MODULE,
        "source_recipe_origin": {"path": str(original_control / "configuration.json"),
            "sha256": original.digest(original_control / "configuration.json")},
        "source_and_packing_budgets_unchanged": True}
    implementations, snapshots = {}, {}
    paths = (*original.IMPLEMENTATIONS,
        "python/tools/run_standalone_performance_cohort_external.py", EXTERNAL_SUPPORT)
    for index, relative in enumerate(paths):
        source = REPOSITORY / relative
        target = root / "snapshot" / f"{index:02d}_{source.name}"
        implementations[str(source)] = original.digest(source)
        shutil.copy2(source, target)
        snapshots[str(target)] = original.digest(target)
    original.save_new(root / "configuration.json", config)
    watched[str(root / "configuration.json")] = original.digest(root / "configuration.json")
    original.save_new(root / "lock.json", {"watched_inputs": watched, "implementations": implementations,
        "snapshots": snapshots, "asset_ids": config["asset_ids"]})
    original.save_new(root / "progress.json", {"state": "prepared", "completed": 0, "total": 22})
    return root


def algorithm(plan_path: Path, worker: Path, lock_path: Path) -> None:
    from sharedatlas.standalone_perf_measurement_external import ExternalPerformanceSession

    previous = original.PerformanceSession
    interval = original.load(lock_path.parent / "configuration.json")["performance_sample_interval_seconds"]
    # A fresh algorithm process changes only the in-memory measurement factory;
    # original Python source, old locks, recipes, search and output logic remain.
    original.PerformanceSession = lambda **options: ExternalPerformanceSession(
        monitor_directory=worker / "monitor", **{**options, "sample_interval_s": interval})
    try:
        original.algorithm(plan_path, worker, lock_path)
    finally:
        original.PerformanceSession = previous


def worker_commands(root: Path, entry: dict, *, pilot: bool = False) -> tuple[Path, str, list[list[str]]]:
    index = entry["index"]
    worker = root / ("pilot" if pilot else "w") / f"{index:02d}"
    prefix = f"pilot_{index:02d}" if pilot else f"{index:02d}"
    common = [sys.executable, "-B", "-m", THIS_MODULE]
    commands = [[*common, "algorithm", "--plan", entry["plan"], "--worker", str(worker), "--root", str(root)],
        [*common, "verify", "--plan", entry["plan"], "--worker", str(worker), "--root", str(root),
            "--result", str(root / "q" / f"{prefix}.json")]]
    return worker, prefix, commands


def run_one(root: Path, entry: dict, *, pilot: bool = False) -> dict:
    config = original.load(root / "configuration.json")
    worker, prefix, commands = worker_commands(root, entry, pilot=pilot)
    log = root / "logs" / f"{prefix}.log"
    result = {"asset_id": entry["asset_id"], "index": entry["index"], "state": "execution_failed", "worker": str(worker)}
    environment = dict(os.environ, PYTHONPATH=str(REPOSITORY / "python"), PYTHONUNBUFFERED="1")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[name] = str(config["blas_threads_per_worker"])
    try:
        with log.open("x", encoding="utf-8") as stream:
            for command in commands:
                completed = subprocess.run(command, cwd=REPOSITORY, env=environment,
                    stdout=stream, stderr=subprocess.STDOUT)
                if completed.returncode:
                    raise RuntimeError(f"Fresh v2 process failed {completed.returncode}; see {log}")
        evidence = original.load(root / "q" / f"{prefix}.json")
        result.update(state="completed" if evidence["measurement_complete"] else "measurement_incomplete", verification=evidence)
    except Exception as error:
        result.update(error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    original.save_new(root / "q" / f"{prefix}_execution.json", result)
    print(f"{entry['asset_id']}: {result['state']}", flush=True)
    return result


@contextmanager
def coordinator_worker_factory() -> Iterator[None]:
    previous = original.run_one
    original.run_one = run_one
    try:
        yield
    finally:
        original.run_one = previous


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "pilot", "run", "algorithm", "verify"))
    parser.add_argument("--root", type=Path, default=REPOSITORY / "build/experiments/perf22v2")
    parser.add_argument("--original-control", type=Path, default=REPOSITORY / "build/experiments/perf22")
    parser.add_argument("--asset", default="seamster_knot")
    parser.add_argument("--sample-interval", type=float, choices=(.01, .05, .1), default=.05,
        help="Freeze the observer target interval during prepare; never changes packing budgets")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "prepare":
        print(prepare(root, args.original_control, sample_interval_s=args.sample_interval), flush=True)
    elif args.command in ("pilot", "run"):
        with coordinator_worker_factory():
            original.run(root, pilot_asset=args.asset if args.command == "pilot" else None)
    elif args.command == "algorithm":
        algorithm(args.plan.resolve(), args.worker.resolve(), root / "lock.json")
    else:
        original.verify(args.plan.resolve(), args.worker.resolve(),
            Path(original.load(root / "configuration.json")["n22"]), args.result.resolve())


if __name__ == "__main__":
    main()
