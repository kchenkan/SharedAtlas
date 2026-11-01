"""Fresh-process ABBA packing-only instrumentation control; not paper results.

Use knot source 0 and exactly its frozen n22 packing budget. A is unmonitored,
B uses the separate-process working-set observer. Observer startup/teardown,
imports, input loading and geometry fingerprinting are outside packing time.
All four runs are sequential; no duration is adjusted by an overhead factor.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import ctypes
from ctypes import wintypes
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
ORDER = (False, True, True, False)
THREAD_ENV = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS")
CODE = ("python/tools/check_standalone_monitor_overhead.py",
        "python/sharedatlas/standalone_perf_measurement_external.py",
        "python/sharedatlas/standalone_perf_measurement.py",
        "python/sharedatlas/packing_aware_carving.py",
        "python/sharedatlas/stored_texture.py")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def verify(hashes: dict[str, str]) -> None:
    for path, expected in hashes.items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Control input or implementation changed: {path}")


def packing_kwargs(plan: dict) -> dict:
    return {"maximum_texels": plan["maximum_texels"], "maximum_dimension": 2048,
        "gutter_px": 4, "tile_sizes_px": plan["tile_sizes"],
        "container_widths": plan["container_widths"], "maximum_orders": plan["maximum_orders"],
        "allow_quarter_turns": plan["allow_quarter_turns"],
        "packing_workers": plan["packing_workers"], "stop_after_first_feasible": False,
        "maximum_carved_pieces": plan["maximum_carved_pieces"],
        "placement_beam_width": plan["placement_beam_width"], "placement_branching": 2,
        "maximum_candidates": plan["maximum_candidates"]}


class SystemTimes:
    """Read whole-machine CPU busy time solely to expose concurrent load."""

    def __init__(self) -> None:
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.GetSystemTimes.argtypes = (ctypes.POINTER(wintypes.FILETIME),) * 3
        self.kernel.GetSystemTimes.restype = wintypes.BOOL

    def read(self) -> tuple[int, int]:
        idle, kernel, user = (wintypes.FILETIME() for _ in range(3))
        if not self.kernel.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            raise ctypes.WinError(ctypes.get_last_error())
        def convert(item):
            return (int(item.dwHighDateTime) << 32) + int(item.dwLowDateTime)
        return convert(idle), convert(kernel) + convert(user)


def prepare(output: Path, sample_interval_s: float = .01) -> None:
    if not math.isfinite(sample_interval_s) or sample_interval_s <= 0:
        raise ValueError("A positive finite observer sampling interval is required")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    old_plan = ROOT / "build/experiments/n22/w/19/plan.json"
    source = load(old_plan)["source_plans"][0]
    uv = Path(source["source_document"])
    hashes = {str(path.resolve()): digest(path) for path in (old_plan, uv, *(ROOT / item for item in CODE))}
    save(output / "configuration.json", {"version": "packing-external-observer-abba-v1",
        "asset_id": "seamster_knot", "source_index": 0, "order": list(ORDER),
        "source_uv": str(uv), "source_plan": source, "packing_kwargs": packing_kwargs(source),
        "sample_interval_seconds": sample_interval_s,
        "input_hashes": hashes, "thread_environment": {name: "2" for name in THREAD_ENV},
        "runtime_scope": "packing_aware_carve_frontier call only; observer startup/teardown excluded",
        "formal_cohort_result": False, "external_baseline_inputs": [],
        "warning": "Requires no concurrent cohort or pilot. Timings are never corrected by a ratio."})


def worker(output: Path, index: int) -> None:
    configuration = load(output / "configuration.json")
    verify(configuration["input_hashes"])
    if any(os.environ.get(name) != "2" for name in THREAD_ENV):
        raise ValueError("All four BLAS/OMP environment limits must be set before Python starts")
    if not 0 <= index < len(ORDER):
        raise ValueError("One of the four declared ABBA runs is required")
    from sharedatlas.packing_aware_carving import packing_aware_carve_frontier
    from sharedatlas.standalone_perf_measurement_external import ExternalPerformanceSession
    from sharedatlas.stored_texture import geometry_sha256

    directory = output / f"r{index}"
    directory.mkdir(exist_ok=False)
    document = load(Path(configuration["source_uv"]))
    kwargs = configuration["packing_kwargs"]
    monitored = ORDER[index]
    context = (ExternalPerformanceSession(monitor_directory=directory / "monitor",
                                         sample_interval_s=configuration["sample_interval_seconds"])
               if monitored else nullcontext())
    system = SystemTimes()
    with context as session:
        before = system.read()
        started = time.perf_counter()
        frontier = packing_aware_carve_frontier(document, **kwargs)
        seconds = time.perf_counter() - started
        after = system.read()
    # Everything below is outside the packing interval in both A and B.
    fingerprints = [{"geometry_sha256": geometry_sha256(candidate.document),
        "texels": candidate.output_texels, "pieces": candidate.carved_chart_count,
        "tile_size": candidate.tile_size_px, "order_index": candidate.order_index}
        for candidate in frontier]
    total = after[1] - before[1]
    busy = None if total <= 0 else 100. * (1 - (after[0] - before[0]) / total)
    save(directory / "result.json", {"index": index, "label": "B" if monitored else "A",
        "external_monitor": monitored, "algorithm_pid": os.getpid(), "packing_seconds": seconds,
        "system_cpu_busy_percent": busy, "frontier": fingerprints,
        "frontier_sha256": hashlib.sha256(json.dumps(fingerprints, sort_keys=True).encode()).hexdigest(),
        "packing_kwargs": kwargs, "performance": session.report() if monitored else None,
        "observer_startup_and_teardown_in_packing_seconds": False,
        "external_baseline_inputs": [], "formal_cohort_result": False})
    print(f"{index} {'B' if monitored else 'A'} packing={seconds:.6f}s CPU={busy:.2f}% frontier={len(frontier)}", flush=True)


def run(output: Path) -> None:
    configuration = load(output / "configuration.json")
    verify(configuration["input_hashes"])
    environment = dict(os.environ, PYTHONPATH=str(ROOT / "python"), PYTHONUNBUFFERED="1")
    for name in THREAD_ENV:
        environment[name] = "2"
    for index in range(len(ORDER)):
        command = [sys.executable, "-B", "-m", "tools.check_standalone_monitor_overhead",
                   "worker", "--output", str(output), "--index", str(index)]
        completed = subprocess.run(command, cwd=ROOT, env=environment, check=False)
        if completed.returncode:
            raise RuntimeError(f"ABBA run {index} failed; do not discard or replace it")
    records = [load(output / f"r{index}/result.json") for index in range(len(ORDER))]
    plain = [r["packing_seconds"] for r in records if not r["external_monitor"]]
    observed = [r["packing_seconds"] for r in records if r["external_monitor"]]
    ratio = statistics.fmean(observed) / statistics.fmean(plain)
    save(output / "summary.json", {"records": records, "order": "ABBA",
        "sample_interval_seconds": configuration["sample_interval_seconds"],
        "same_frontier_geometry_all_four": len({r["frontier_sha256"] for r in records}) == 1,
        "unmonitored_mean_seconds": statistics.fmean(plain), "monitored_mean_seconds": statistics.fmean(observed),
        "monitored_over_unmonitored_ratio": ratio, "observed_difference_percent": (ratio - 1) * 100,
        "individual_run_range_seconds": [min(r["packing_seconds"] for r in records),
                                         max(r["packing_seconds"] for r in records)],
        "timings_corrected": False, "formal_cohort_result": False,
        "interpretation": "Four-run control, not a guarantee against OS load or thermal drift; no time correction applied."})
    print(f"ABBA complete: observed/plain ratio={ratio:.6f}; difference={(ratio - 1) * 100:.3f}%", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "worker"))
    parser.add_argument("--output", type=Path, default=ROOT / "build/experiments/perf_overhead")
    parser.add_argument("--index", type=int)
    parser.add_argument("--sample-interval", type=float, default=.01,
                        help="New-control external-observer interval; never changes a prior configuration")
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    if arguments.command == "prepare":
        prepare(output, arguments.sample_interval)
    elif arguments.command == "run":
        run(output)
    else:
        worker(output, arguments.index)


if __name__ == "__main__":
    main()
