"""Resume-safe, quiet 30-second gate for the post-standalone 68-case replay.

All mutable waiting/status logs live OUTSIDE the baseline control directory,
so they cannot change an artifact after the baseline cohort is frozen. A named
Windows mutex prevents duplicate coordinators. A crashed partial baseline run
is retained and reported, never silently restarted into existing worker dirs.
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from sharedatlas.standalone_perf_measurement_external import IdentityWindowsBackend
from tools import replay_sketchfab_baseline_performance as replay


def atomic_status(path: Path, document: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    os.replace(temporary, path)


class CoordinatorMutex:
    def __init__(self, root: Path):
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateMutexW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
        self.kernel.CreateMutexW.restype = wintypes.HANDLE
        self.kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        self.kernel.WaitForSingleObject.restype = wintypes.DWORD
        self.kernel.ReleaseMutex.argtypes = (wintypes.HANDLE,)
        self.kernel.ReleaseMutex.restype = wintypes.BOOL
        self.kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        self.name = "Local\\SharedAtlasSketchfabBaselineWait_"+hashlib.sha256(str(root).encode()).hexdigest()[:24]

    def __enter__(self):
        self.handle = self.kernel.CreateMutexW(None, False, self.name)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        result = self.kernel.WaitForSingleObject(self.handle, 0)
        if result not in (0, 128):  # WAIT_OBJECT_0 or abandoned owner recovered.
            self.kernel.CloseHandle(self.handle)
            raise RuntimeError("Another conditional baseline coordinator already owns this root")
        return self

    def __exit__(self, *_):
        self.kernel.ReleaseMutex(self.handle)
        self.kernel.CloseHandle(self.handle)


def standalone_gate(standalone: Path, ids: list[str]) -> tuple[str, dict | None]:
    path = standalone/"progress.json"
    if not path.is_file():
        return "waiting_for_standalone_progress", None
    progress = replay.load(path)
    state = str(progress.get("state", ""))
    if state == "terminal_with_failures":
        raise RuntimeError("Standalone ended with failures; preserve evidence and request root direction")
    completed_states = {"completed_and_frozen", "completed_frozen_and_compared",
                        "frozen_awaiting_comparison", "completed_frozen"}
    if state not in completed_states:
        return "waiting_for_standalone_cpu_to_finish", None
    replay.assert_standalone_frozen(standalone, ids)
    frozen = replay.load(standalone/"frozen_manifest.json")
    if frozen.get("all_complete") is False:
        raise RuntimeError("Standalone freeze explicitly reports incomplete execution")
    return "ready", {"progress_state": state, "asset_ids": ids,
        "manifest_sha256": replay.digest(standalone/"frozen_manifest.json")}


def process_identity(pid: int) -> dict | None:
    backend = IdentityWindowsBackend()
    try:
        handle = backend.open_process(pid)
    except OSError:
        return None
    try:
        if backend.exited(handle):
            return None
        return {"pid": pid, "creation_time": backend.creation_time(handle)}
    finally:
        backend.close_handle(handle)


def audited_summary(control: Path) -> dict:
    """Only emit means after the complete frozen cohort and old refs verify."""
    frozen = replay.load(control/"frozen_manifest.json")
    summary = replay.load(control/"summary.json")
    if frozen.get("all_68_same_output_verified") is not True or summary.get("all_68_same_output_verified") is not True:
        raise ValueError("Not all 68 baseline outputs passed same-output QA")
    config, lock = replay.load(control/"configuration.json"), replay.load(control/"lock.json")
    hashes = {}
    for document in (frozen["artifacts"], lock["algorithm_inputs"], lock["implementations"], lock["snapshots"]):
        for path, expected in document.items():
            if path in hashes and hashes[path] != expected:
                raise ValueError("Inconsistent frozen artifact identity")
            hashes[path] = expected
    for entry in config["plans"]:
        plan = replay.load(Path(entry["plan"]))
        for path, expected in plan["reference_files"].items():
            if path in hashes and hashes[path] != expected:
                raise ValueError("Original reference identity differs")
            hashes[path] = expected
    replay.assert_hashes(hashes)
    if len(summary["executions"]) != 68 or len(summary["original_failures"]) != 7:
        raise ValueError("Incomplete replay or lost original failures")
    expected_pairs = {(row["asset_id"], row["method"]) for row in config["plans"]}
    actual_pairs = [(row["asset_id"], row["method"]) for row in summary["executions"]]
    if len(expected_pairs) != 68 or len(set(actual_pairs)) != 68 or set(actual_pairs) != expected_pairs:
        raise ValueError("Duplicate, missing or substituted replay in the declared baseline population")
    means = []
    for method, expected_n in replay.EXPECTED_VALID.items():
        rows = [row for row in summary["executions"] if row["method"] == method]
        old_invalid = [row for row in summary["original_failures"] if row["method"] == method]
        if (len(rows) != expected_n or len(rows)+len(old_invalid) != 25
                or any(row["state"] != "completed" for row in rows)
                or any(row.get("replayed") is not False or row.get("original_failure_preserved") is not True for row in old_invalid)):
            raise ValueError("Do not shrink or relabel the declared baseline populations")
        proof = [row["verification"] for row in rows]
        for row in proof:
            if not all(row.get(key) is True for key in ("same_output_verified", "geometry_sha256_matches",
                    "topology_sha256_matches", "atlas_dimensions_match", "all_actual_rgb8_pixels_identical", "measurement_complete")):
                raise ValueError("Failed or changed baseline cannot supply publication costs")
        mean_time = statistics.fmean(row["runtime_seconds"] for row in proof)
        mean_peak = statistics.fmean(row["peak_memory_mb"] for row in proof)
        recorded = next(row for row in summary["methods"] if row["method"] == method)
        if not (math.isclose(mean_time, recorded["runtime_seconds"], abs_tol=1e-10)
                and math.isclose(mean_peak, recorded["peak_memory_mb"], abs_tol=1e-10)):
            raise ValueError("Baseline summary means differ from per-case proof")
        means.append({"method": method, "attempted_n": 25, "valid_n": expected_n,
            "original_invalid_n": len(old_invalid), "runtime_seconds": mean_time, "peak_memory_mib": mean_peak})
    return {"all_68_same_output_verified": True, "all_seven_original_failures_preserved": True,
        "verified_unique_file_count": len(hashes), "means": means,
        "memory_unit": "MiB", "scope": summary["scope"], "sample_interval_seconds": .1,
        "baseline_manifest_sha256": replay.digest(control/"frozen_manifest.json")}


def wait_and_run(control: Path, standalone: Path, wait_root: Path, interval: float = 30.) -> None:
    control, standalone, wait_root = (path.resolve() for path in (control, standalone, wait_root))
    if (wait_root.parent != replay.ROOT/"build/experiments" or not wait_root.name.startswith("sbperf25_wait")
            or interval < 30 or not math.isfinite(interval)):
        raise ValueError("Use an explicit sbperf25_wait* root and a polling interval of at least 30 seconds")
    if wait_root.exists() and (not wait_root.is_dir() or wait_root.is_symlink() or wait_root.is_junction()):
        raise ValueError("Waiting evidence root must be an ordinary directory")
    wait_root.mkdir(parents=True, exist_ok=True)
    config = replay.load(control/"configuration.json")
    profile = {"control": str(control), "standalone": str(standalone), "asset_ids": config["asset_ids"],
        "configuration_sha256": replay.digest(control/"configuration.json"), "poll_seconds": interval,
        "launcher_sha256": replay.digest(Path(__file__)), "baseline_command": [sys.executable, "-B", "-m",
            "tools.replay_sketchfab_baseline_performance", "run", "--control", str(control),
            "--standalone-control", str(standalone)]}
    with CoordinatorMutex(wait_root):
        profile_path = wait_root/"configuration.json"
        if profile_path.is_file():
            if replay.load(profile_path) != profile:
                raise ValueError("Resume only the identical frozen waiting configuration")
        else:
            replay.save(profile_path, profile)
        status_path = wait_root/"status.json"

        def status(state: str, **extra):
            document = {"state": state, "coordinator_pid": os.getpid(),
                "updated_utc": datetime.now(timezone.utc).isoformat(), **extra}
            atomic_status(status_path, document)

        try:
            launch_path = wait_root/"baseline_launch.json"
            if launch_path.is_file():
                launch = replay.load(launch_path)
                identity = launch["identity"]
                while process_identity(identity["pid"]) == identity:
                    status("baseline_running", baseline_pid=identity["pid"], resumed_wait=True)
                    time.sleep(interval)
                if not (control/"frozen_manifest.json").is_file():
                    raise RuntimeError("Previous baseline process stopped without a full freeze; keep partial data, do not overwrite")
            else:
                previous = None
                while True:
                    state, evidence = standalone_gate(standalone, config["asset_ids"])
                    if state == "ready":
                        break
                    status(state, poll_seconds=interval)
                    if previous != state:
                        print(state, flush=True)
                        previous = state
                    time.sleep(interval)
                if (control/"summary.json").exists() or any((control/"w").iterdir()):
                    raise RuntimeError("Unexpected partial/completed baseline data; do not silently restart")
                environment = dict(os.environ, PYTHONPATH=str(replay.ROOT/"python"), PYTHONUNBUFFERED="1")
                log = wait_root/"baseline_run.log"
                with log.open("x", encoding="utf-8") as stream:
                    child = subprocess.Popen(profile["baseline_command"], cwd=replay.ROOT, env=environment,
                        stdout=stream, stderr=subprocess.STDOUT)
                    identity = process_identity(child.pid)
                    if identity is None:
                        child.wait()
                        raise RuntimeError("Baseline process exited before its identity could be recorded")
                    replay.save(launch_path, {"identity": identity, "standalone_freeze": evidence,
                        "command": profile["baseline_command"], "log": str(log)})
                    while child.poll() is None:
                        status("baseline_running", baseline_pid=child.pid, resumed_wait=False)
                        time.sleep(interval)
                    if child.returncode:
                        raise RuntimeError(f"Baseline process failed {child.returncode}; keep all evidence and log")
            audit = audited_summary(control)
            target = wait_root/"verified_means.json"
            if not target.exists():
                replay.save(target, audit)
            elif replay.load(target) != audit:
                raise ValueError("Earlier audited means changed")
            status("completed_frozen_and_audited", verified_means=str(target))
            print(json.dumps(audit, indent=2), flush=True)
        except Exception as error:
            status("stopped_requires_attention", error=f"{type(error).__name__}: {error}")
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, default=replay.ROOT/"build/experiments/sbperf25")
    parser.add_argument("--standalone", type=Path, default=replay.ROOT/"build/experiments/s25")
    parser.add_argument("--wait-root", type=Path, default=replay.ROOT/"build/experiments/sbperf25_wait")
    parser.add_argument("--poll-seconds", type=float, default=30.)
    args = parser.parse_args()
    wait_and_run(args.control, args.standalone, args.wait_root, args.poll_seconds)


if __name__ == "__main__":
    main()
