"""Separate-process working-set observer, leaving algorithm Python GIL alone.

Version one is deliberately not changed. This adapter retains its exact native
parent/child handle ledger with background sampling disabled and process-list
discovery disabled inside the algorithm. An independent Python process samples
the real algorithm tree, explicitly excluding itself and its descendants.

Observer startup, readiness waits, stop/join, and report serialization are not
algorithm runtime. Windows per-process peaks are still lifetime counters; the
algorithm must be a fresh process with final common quality evaluation outside.
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

from sharedatlas.standalone_perf_measurement import (
    MIB, PerformanceSession, WindowsMemoryBackend,
)


VERSION = "windows-standalone-external-performance-v2"


def _write_new(path: Path, document: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(path.name+".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")
    # Windows rename is atomic and refuses an existing destination; ready/stop
    # readers must never observe a partially serialized JSON document.
    temporary.rename(path)


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def descendant_ids(parents: dict[int, int], roots: set[int]) -> set[int]:
    result = set(roots)
    while True:
        expanded = result | {pid for pid, parent in parents.items() if parent in result}
        if expanded == result:
            return result
        result = expanded


class IdentityWindowsBackend(WindowsMemoryBackend):
    """Reject stale ParentProcessId links after Windows PID reuse."""

    def __init__(self) -> None:
        super().__init__()
        self.kernel.GetProcessTimes.argtypes = (wintypes.HANDLE,
            ctypes.POINTER(wintypes.FILETIME), ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME), ctypes.POINTER(wintypes.FILETIME))
        self.kernel.GetProcessTimes.restype = wintypes.BOOL

    def open_process(self, pid: int, process_handle: Any = None) -> Any:
        if process_handle is not None:
            return super().open_process(pid, process_handle)
        # Modern GetProcessMemoryInfo/GetProcessTimes need query access, not
        # VM_READ; unnecessarily requesting VM_READ can deny otherwise valid
        # creation-time queries on an unrelated older PID-reuse artifact.
        handle = self.kernel.OpenProcess(0x1000 | 0x100000, False, pid)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        return handle

    def creation_time(self, handle: Any) -> int:
        created, exited, kernel, user = (wintypes.FILETIME() for _ in range(4))
        if not self.kernel.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exited),
                ctypes.byref(kernel), ctypes.byref(user)):
            raise ctypes.WinError(ctypes.get_last_error())
        return (int(created.dwHighDateTime) << 32) | int(created.dwLowDateTime)


class ExplicitOnlyWindowsBackend(IdentityWindowsBackend):
    """Never enumerate processes inside the measured algorithm interpreter."""

    def process_parents(self) -> dict[int, int]:
        return {}


class ExternalTreeObserver:
    """Run only in the observer process, never in an algorithm Python thread."""

    def __init__(self, root_pid: int, *, observer_pid: int | None = None,
                 backend: Any = None, sample_interval_s: float = .01) -> None:
        if sample_interval_s <= 0 or not math.isfinite(sample_interval_s):
            raise ValueError("positive finite sampling interval required")
        self.root_pid = int(root_pid)
        self.observer_pid = os.getpid() if observer_pid is None else int(observer_pid)
        if self.root_pid <= 0 or self.root_pid == self.observer_pid:
            raise ValueError("observer must be a different process from the algorithm")
        self.backend = backend if backend is not None else IdentityWindowsBackend()
        self.sample_interval_s = float(sample_interval_s)
        self.handles: dict[int, Any] = {}
        self.creation_times: dict[int, int] = {}
        self.preexisting_pids: set[int] = set()
        self.stale_parent_links: dict[int, dict] = {}
        self.native_peaks: dict[int, int] = {}
        self.unopened: dict[int, str] = {}
        self.query_errors: dict[int, list[str]] = {}
        self.discovery_errors: list[str] = []
        self.excluded = {self.observer_pid}
        self.seen = {self.root_pid}
        self.peak: int | None = None
        self.sample_count = 0
        self.last_sample_at: float | None = None
        self.max_gap_s = 0.
        self.max_duration_s = 0.
        self.started = False
        self.stopped = False

    def start(self) -> None:
        if self.started:
            raise RuntimeError("external observer is single use")
        self.handles[self.root_pid] = self.backend.open_process(self.root_pid)
        self.creation_times[self.root_pid] = self.backend.creation_time(self.handles[self.root_pid])
        # The algorithm is still waiting for our readiness handshake, hence
        # any unrelated PID already present cannot be a newly created native
        # child of its measured phase. Creation times remain the primary test.
        self.preexisting_pids = set(self.backend.process_parents())-{self.root_pid, self.observer_pid}
        self.started = True
        self.sample()

    def sample(self) -> None:
        if not self.started or self.stopped:
            raise RuntimeError("external observer is not running")
        started = time.perf_counter()
        if self.last_sample_at is not None:
            self.max_gap_s = max(self.max_gap_s, started-self.last_sample_at)
        self.last_sample_at = started
        try:
            parents = self.backend.process_parents()
            self.excluded |= descendant_ids(parents, {self.observer_pid})
            members, considered = {self.root_pid}, set()
            while True:
                candidates = {pid for pid, parent in parents.items()
                    if parent in members and pid not in members and pid not in self.excluded}-considered
                if not candidates:
                    break
                considered |= candidates
                for pid in sorted(candidates):
                    parent = parents[pid]
                    try:
                        if pid not in self.handles:
                            handle = self.backend.open_process(pid)
                            try:
                                created = self.backend.creation_time(handle)
                            except BaseException:
                                self.backend.close_handle(handle)
                                raise
                            if created < self.creation_times[parent]:
                                self.stale_parent_links[pid] = {"parent_pid": parent,
                                    "child_created": created, "parent_created": self.creation_times[parent],
                                    "reason": "child predates the alleged parent: stale PID-reuse link"}
                                self.backend.close_handle(handle)
                                continue
                            self.handles[pid], self.creation_times[pid] = handle, created
                        members.add(pid)
                        self.unopened.pop(pid, None)
                    except OSError as error:
                        if pid in self.preexisting_pids:
                            self.stale_parent_links[pid] = {"parent_pid": parent,
                                "reason": "unqueryable process existed before readiness, not a measured-phase child"}
                        else:
                            self.unopened[pid] = str(error)
            self.seen |= members
        except OSError as error:
            self.discovery_errors.append(str(error))
        simultaneous = []
        for pid, handle in self.handles.items():
            try:
                value = self.backend.read(handle)
                if value.working_set_bytes < 0 or value.peak_working_set_bytes <= 0:
                    raise OSError("native working-set counters unavailable")
                self.native_peaks[pid] = max(self.native_peaks.get(pid, 0), value.peak_working_set_bytes)
                if not self.backend.exited(handle):
                    simultaneous.append(value.working_set_bytes)
            except OSError as error:
                self.query_errors.setdefault(pid, []).append(str(error))
        if simultaneous:
            self.peak = max(self.peak or 0, sum(simultaneous))
        self.sample_count += 1
        self.max_duration_s = max(self.max_duration_s, time.perf_counter()-started)

    def stop(self) -> None:
        if not self.started or self.stopped:
            raise RuntimeError("stop a running observer exactly once")
        self.sample()
        for handle in self.handles.values():
            self.backend.close_handle(handle)
        self.stopped = True

    def report(self) -> dict[str, Any]:
        if not self.stopped:
            raise RuntimeError("stop the observer before reporting")
        return {"version": VERSION, "algorithm_pid": self.root_pid, "observer_pid": self.observer_pid,
            "observer_is_excluded_from_algorithm_tree": True, "excluded_pids": sorted(self.excluded),
            "seen_algorithm_pids": sorted(self.seen), "sample_count": self.sample_count,
            "ignored_stale_parent_links": {str(pid): value for pid, value in self.stale_parent_links.items()},
            "sample_interval_seconds": self.sample_interval_s,
            "maximum_observed_sample_gap_seconds": self.max_gap_s,
            "maximum_observed_sample_duration_seconds": self.max_duration_s,
            "sampled_tree_peak_working_set_mib": None if self.peak is None else self.peak/MIB,
            "native_peak_working_set_mib_by_pid": {str(pid): value/MIB for pid, value in self.native_peaks.items()},
            "unopened_processes": {str(pid): error for pid, error in self.unopened.items()},
            "query_errors": {str(pid): errors for pid, errors in self.query_errors.items()},
            "discovery_errors": self.discovery_errors,
            "root_observation_complete": self.root_pid in self.native_peaks
                and self.root_pid not in self.query_errors and not self.discovery_errors and self.peak is not None,
            "unit": "MiB (2**20 bytes)",
            "tree_metric": "maximum sampled simultaneous sum of live algorithm-tree WorkingSetSize, excluding observer and its descendants",
            "sampling_interval_semantics": "10 ms default target; actual scheduling gaps are recorded, not assumed"}


def combine_measurements(native: dict, external: dict) -> dict:
    """Keep exact process peaks distinct from the externally sampled tree peak."""
    result = dict(native)
    processes = native.get("processes", [])
    parent = next((process for process in processes if process.get("role") == "parent"), None)
    native_ids = {process["pid"] for process in processes}
    seen = set(external.get("seen_algorithm_pids", []))
    unknown_seen = sorted(seen-native_ids)
    errors = {int(pid) for pid in external.get("unopened_processes", {})}
    errors |= {int(pid) for pid in external.get("query_errors", {})}
    # An exited short child can be missed between observer snapshots. Its
    # retained native handle in the algorithm independently certifies its peak;
    # the published metric then uses that exact individual peak as a floor.
    resolved_child_errors = sorted(errors & (native_ids-({parent["pid"]} if parent else set())))
    unresolved_errors = sorted(errors-set(resolved_child_errors))
    tree_peak = external.get("sampled_tree_peak_working_set_mib")
    complete = bool(native.get("measurement_complete") is True and parent
        and external.get("root_observation_complete") is True
        and external.get("algorithm_pid") == parent["pid"]
        and external.get("observer_is_excluded_from_algorithm_tree") is True
        and external.get("observer_pid") not in seen and not unknown_seen and not unresolved_errors
        and isinstance(tree_peak, (int, float)) and math.isfinite(tree_peak) and tree_peak > 0)
    peaks = [tree_peak, *[process.get("native_peak_working_set_mib") for process in processes]]
    valid_peaks = all(isinstance(value, (int, float)) and math.isfinite(value) and value > 0 for value in peaks)
    complete &= valid_peaks
    result.update(measurement_version=VERSION, measurement_complete=complete,
        native_ledger_sampling="boundary and registered-native-child events only; no sampling thread or Toolhelp enumeration in algorithm interpreter",
        boundary_observed_tree_peak_working_set_mib=native.get("sampled_tree_peak_working_set_mib"),
        sampled_tree_peak_working_set_mib=tree_peak if complete else None,
        observed_tree_peak_working_set_mib_lower_bound=tree_peak,
        peak_memory_mb=max(peaks) if complete else None,
        published_memory_metric="maximum of external sampled simultaneous tree working set and largest exact individual native lifetime peak; not an exact aggregate high-water mark",
        sample_interval_seconds=external.get("sample_interval_seconds"),
        sample_count=external.get("sample_count"),
        maximum_observed_sample_gap_seconds=external.get("maximum_observed_sample_gap_seconds"),
        maximum_observed_sample_duration_seconds=external.get("maximum_observed_sample_duration_seconds"),
        tree_metric=external.get("tree_metric"), sampling_interval_semantics=external.get("sampling_interval_semantics"),
        external_observer=external, unknown_algorithm_pids=unknown_seen,
        observer_child_query_errors_resolved_by_native_peak_floor=resolved_child_errors,
        unresolved_observer_query_pids=unresolved_errors)
    return result


def run_observer(root_pid: int, directory: Path, sample_interval_s: float = .01) -> None:
    observer = ExternalTreeObserver(root_pid, sample_interval_s=sample_interval_s)
    observer.start()
    _write_new(directory/"ready.json", {"algorithm_pid": root_pid, "observer_pid": os.getpid(), "ready": True})
    try:
        while not (directory/"stop.json").exists():
            if observer.backend.exited(observer.handles[root_pid]):
                raise RuntimeError("algorithm exited before requesting observer stop")
            time.sleep(sample_interval_s)
            if not (directory/"stop.json").exists():
                observer.sample()
    finally:
        observer.stop()
    _write_new(directory/"observer_report.json", observer.report())


class ExternalPerformanceSession(PerformanceSession):
    """Compatible adapter for the frozen worker, with an out-of-process observer.

    Supply ``monitor_directory`` inside the new worker root to retain every
    readiness/stop/raw-report/log artifact in the worker freeze. A temporary
    directory is permitted for isolated sampler-overhead controls only.
    """

    def __init__(self, sample_interval_s: float = .01, *, monitor_directory: Path | None = None,
                 readiness_timeout_s: float = 15., **options: Any) -> None:
        if not math.isfinite(sample_interval_s) or sample_interval_s <= 0:
            raise ValueError("positive finite sampling interval required")
        if not math.isfinite(readiness_timeout_s) or readiness_timeout_s <= 0:
            raise ValueError("positive finite readiness timeout required")
        if "memory_backend" in options or "background_sampling" in options:
            raise ValueError("external session owns its explicit-only native backend")
        super().__init__(sample_interval_s, memory_backend=ExplicitOnlyWindowsBackend(),
                         background_sampling=False, **options)
        self.monitor_directory = Path(monitor_directory).resolve() if monitor_directory is not None else None
        self.readiness_timeout_s = float(readiness_timeout_s)
        self._observer_process: subprocess.Popen | None = None
        self._observer_log: Any = None
        self._observer_report: dict | None = None
        self._observer_error: str | None = None

    def __enter__(self) -> ExternalPerformanceSession:
        if self.monitor_directory is None:
            self.monitor_directory = Path(tempfile.mkdtemp(prefix="sharedatlas_perf_external_"))
        else:
            self.monitor_directory.mkdir(parents=True, exist_ok=False)
        self._observer_log = (self.monitor_directory/"observer.log").open("x", encoding="utf-8")
        command = [sys.executable, "-B", "-m", "sharedatlas.standalone_perf_measurement_external",
            "monitor", "--pid", str(os.getpid()), "--directory", str(self.monitor_directory),
            "--sample-interval", str(self.memory.sample_interval_s)]
        self._observer_process = subprocess.Popen(command, stdout=self._observer_log, stderr=subprocess.STDOUT)
        deadline = time.perf_counter()+self.readiness_timeout_s
        try:
            while not (self.monitor_directory/"ready.json").is_file():
                if self._observer_process.poll() is not None:
                    raise RuntimeError("external observer exited before readiness; inspect observer.log")
                if time.perf_counter() >= deadline:
                    raise TimeoutError("external observer did not become ready")
                time.sleep(.005)
            ready = _load(self.monitor_directory/"ready.json")
            if ready != {"algorithm_pid": os.getpid(), "observer_pid": self._observer_process.pid, "ready": True}:
                raise ValueError("external observer readiness identity mismatch")
            # Only now start the algorithm clock. The ledger never sees the
            # observer: no background thread and no in-process enumeration.
            super().__enter__()
        except BaseException:
            if self._observer_process.poll() is None:
                self._observer_process.kill()
            self._observer_process.wait()
            self._observer_log.close()
            raise
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        # The parent timer stops before sampler teardown or IPC waits.
        super().__exit__(exc_type, exc_value, traceback)
        _write_new(self.monitor_directory/"stop.json", {"algorithm_pid": os.getpid(), "stop": True})
        try:
            self._observer_process.wait(timeout=self.readiness_timeout_s)
            if self._observer_process.returncode:
                raise RuntimeError("external observer failed; inspect observer.log")
            self._observer_report = _load(self.monitor_directory/"observer_report.json")
        except Exception as error:
            self._observer_error = f"{type(error).__name__}: {error}"
            if self._observer_process.poll() is None:
                self._observer_process.kill()
                self._observer_process.wait()
        finally:
            self._observer_log.close()

    def report(self) -> dict[str, Any]:
        native = super().report()
        external = self._observer_report or {"error": self._observer_error,
            "algorithm_pid": os.getpid(), "root_observation_complete": False}
        combined = combine_measurements(native, external)
        report_path = self.monitor_directory/"observer_report.json"
        combined.update(external_observer_directory=str(self.monitor_directory),
            external_observer_report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest()
                if report_path.is_file() else None,
            instrumentation_startup_and_teardown_in_algorithm_time=False,
            instrumentation_processes_in_algorithm_memory=False)
        return combined


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("monitor",))
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--sample-interval", type=float, default=.01)
    args = parser.parse_args()
    run_observer(args.pid, args.directory.resolve(), args.sample_interval)


if __name__ == "__main__":
    main()
