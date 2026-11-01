"""Windows performance evidence for a fresh standalone algorithm process.

This module does not run the experiment, choose candidates, or evaluate quality.
Use a new process for the algorithm and a *different* process for final common
SAE/FLIP reporting. A pause removes wall time only: Windows native memory peaks
are lifetime high-water marks and cannot be reset by pausing the timer.

The primary tree-memory observation is the maximum simultaneous sum of working
sets sampled every 10 ms. It is explicitly sampled, not an exact native tree
peak. Native ``PeakWorkingSetSize`` is also retained separately for each process.
Never substitute the sum of those individual peaks for a simultaneous tree peak.
All native children must be launched through ``run_native`` (or explicitly
registered and finalized) so short-lived processes retain queryable handles.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
from dataclasses import dataclass, field
import os
import platform
import subprocess
import sys
import threading
import time
from typing import Any, Iterator


MIB = 2**20
MEASUREMENT_VERSION = "windows-standalone-performance-v1"


@dataclass(frozen=True)
class MemoryReading:
    working_set_bytes: int
    peak_working_set_bytes: int


class WindowsMemoryBackend:
    """Minimal PSAPI backend; no psutil dependency and no allocator surrogate."""

    def __init__(self) -> None:
        if os.name != "nt":
            raise OSError("Native Windows working-set measurement requires Windows")
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.psapi = ctypes.WinDLL("psapi", use_last_error=True)

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

        class ProcessEntry(ctypes.Structure):
            _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                ("th32ProcessID", wintypes.DWORD), ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", wintypes.LONG),
                ("dwFlags", wintypes.DWORD), ("szExeFile", wintypes.WCHAR*260)]

        self.counters_type, self.process_entry_type = Counters, ProcessEntry
        self.kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        self.kernel.OpenProcess.restype = wintypes.HANDLE
        self.kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        self.kernel.CloseHandle.restype = wintypes.BOOL
        self.kernel.GetCurrentProcess.argtypes = ()
        self.kernel.GetCurrentProcess.restype = wintypes.HANDLE
        self.kernel.DuplicateHandle.argtypes = (wintypes.HANDLE, wintypes.HANDLE,
            wintypes.HANDLE, ctypes.POINTER(wintypes.HANDLE), wintypes.DWORD,
            wintypes.BOOL, wintypes.DWORD)
        self.kernel.DuplicateHandle.restype = wintypes.BOOL
        self.kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        self.kernel.WaitForSingleObject.restype = wintypes.DWORD
        self.kernel.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
        self.kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        for name in ("Process32FirstW", "Process32NextW"):
            function = getattr(self.kernel, name)
            function.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessEntry))
            function.restype = wintypes.BOOL
        self.psapi.GetProcessMemoryInfo.argtypes = (wintypes.HANDLE,
            ctypes.POINTER(Counters), wintypes.DWORD)
        self.psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

    def open_process(self, pid: int, process_handle: Any = None) -> Any:
        # Popen's handle remains available even if the child exits immediately.
        # Keep our own duplicate until its final native peak has been queried.
        if process_handle is not None:
            duplicate = wintypes.HANDLE()
            current = self.kernel.GetCurrentProcess()
            if not self.kernel.DuplicateHandle(current, int(process_handle), current,
                    ctypes.byref(duplicate), 0, False, 2):
                raise ctypes.WinError(ctypes.get_last_error())
            return duplicate.value
        handle = self.kernel.OpenProcess(0x1000 | 0x0010 | 0x100000, False, pid)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        return handle

    def close_handle(self, handle: Any) -> None:
        if not self.kernel.CloseHandle(handle):
            raise ctypes.WinError(ctypes.get_last_error())

    def read(self, handle: Any) -> MemoryReading:
        counters = self.counters_type()
        counters.cb = ctypes.sizeof(counters)
        if not self.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return MemoryReading(int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize))

    def exited(self, handle: Any) -> bool:
        state = self.kernel.WaitForSingleObject(handle, 0)
        if state == 0:
            return True
        if state == 258:
            return False
        raise ctypes.WinError(ctypes.get_last_error())

    def process_parents(self) -> dict[int, int]:
        snapshot = self.kernel.CreateToolhelp32Snapshot(2, 0)
        if snapshot == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        result = {}
        try:
            entry = self.process_entry_type()
            entry.dwSize = ctypes.sizeof(entry)
            if not self.kernel.Process32FirstW(snapshot, ctypes.byref(entry)):
                raise ctypes.WinError(ctypes.get_last_error())
            while True:
                result[int(entry.th32ProcessID)] = int(entry.th32ParentProcessID)
                if not self.kernel.Process32NextW(snapshot, ctypes.byref(entry)):
                    error = ctypes.get_last_error()
                    if error != 18:  # ERROR_NO_MORE_FILES
                        raise ctypes.WinError(error)
                    break
        finally:
            self.close_handle(snapshot)
        return result


def machine_metadata() -> dict[str, Any]:
    """Local CPU/machine facts only; do not copy arbitrary environment data."""
    cpu_name = platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER")
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                    r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu_name = str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    ram_bytes = None
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("memory_load", wintypes.DWORD)] + [
                (name, ctypes.c_ulonglong) for name in ("total_phys", "avail_phys",
                    "total_pagefile", "avail_pagefile", "total_virtual", "avail_virtual",
                    "avail_extended_virtual")]
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GlobalMemoryStatusEx.argtypes = (ctypes.POINTER(MemoryStatus),)
        kernel.GlobalMemoryStatusEx.restype = wintypes.BOOL
        if kernel.GlobalMemoryStatusEx(ctypes.byref(status)):
            ram_bytes = int(status.total_phys)
    return {"operating_system": platform.platform(), "cpu": cpu_name,
        "logical_cpu_count": os.cpu_count(), "physical_memory_bytes": ram_bytes,
        "python_version": platform.python_version(), "python_executable": sys.executable,
        "thread_environment": {name: os.environ.get(name) for name in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}


@dataclass
class _ProcessRecord:
    pid: int
    handle: Any
    explicit: bool
    label: str
    peak_bytes: int | None = None
    largest_observed_working_set_bytes: int | None = None
    final_query_succeeded: bool = False
    exited_at_final_query: bool | None = None
    errors: list[str] = field(default_factory=list)


class NativeMemorySampler:
    """Track explicit native children and detect unregistered descendants.

    A missing child final query makes the measurement incomplete even when an
    earlier lower-bound peak exists. The report retains that evidence, but the
    publishable tree-peak field is then None rather than a fabricated zero.
    """

    def __init__(self, sample_interval_s: float = .01, *, backend: Any = None,
                 root_pid: int | None = None, background_sampling: bool = True) -> None:
        if sample_interval_s <= 0:
            raise ValueError("positive sample interval required")
        self.sample_interval_s = float(sample_interval_s)
        self.backend = backend if backend is not None else WindowsMemoryBackend()
        self.root_pid = os.getpid() if root_pid is None else int(root_pid)
        self.background_sampling = background_sampling
        self._records: dict[int, _ProcessRecord] = {}
        self._unopened: dict[int, str] = {}
        self._discovery_errors: list[str] = []
        self._sampling_errors: list[str] = []
        self._observed_tree_peak: int | None = None
        self._sample_count = 0
        self._last_sample_at: float | None = None
        self._largest_sample_gap_seconds = 0.
        self._largest_sample_duration_seconds = 0.
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = False
        self._stopped = False

    def start(self) -> None:
        if self._started:
            raise RuntimeError("memory sampler cannot be reused")
        self._started = True
        self._register(self.root_pid, None, explicit=True, label="algorithm_parent")
        self.sample_now()
        if self.background_sampling:
            self._thread = threading.Thread(target=self._sample_loop,
                name="standalone-memory-sampler", daemon=True)
            self._thread.start()

    def _register(self, pid: int, handle: Any, *, explicit: bool, label: str) -> None:
        with self._lock:
            if pid in self._records:
                self._records[pid].explicit |= explicit
                if explicit:
                    self._records[pid].label = label
                return
            try:
                opened = self.backend.open_process(pid, handle)
            except OSError as error:
                self._unopened[pid] = str(error)
                return
            self._unopened.pop(pid, None)
            self._records[pid] = _ProcessRecord(pid, opened, explicit, label)

    def register_child(self, process: subprocess.Popen, *, label: str = "native_child") -> None:
        if not self._started or self._stopped:
            raise RuntimeError("register children only inside a running measurement")
        self._register(int(process.pid), getattr(process, "_handle", None), explicit=True, label=label)
        self.sample_now()

    def _discover(self) -> None:
        try:
            parents = self.backend.process_parents()
        except OSError as error:
            self._discovery_errors.append(str(error))
            return
        descendants = {self.root_pid}
        while True:
            expanded = descendants | {pid for pid, parent in parents.items() if parent in descendants}
            if expanded == descendants:
                break
            descendants = expanded
        for pid in sorted(descendants-{self.root_pid}):
            self._register(pid, None, explicit=False, label="automatically_discovered_child")

    def _read_record(self, record: _ProcessRecord, *, final: bool = False) -> tuple[int | None, bool | None]:
        try:
            reading = self.backend.read(record.handle)
            exited = bool(self.backend.exited(record.handle))
            if reading.working_set_bytes < 0 or reading.peak_working_set_bytes <= 0:
                raise OSError("native working-set counters were unavailable or invalid")
            record.peak_bytes = max(record.peak_bytes or 0, reading.peak_working_set_bytes)
            record.largest_observed_working_set_bytes = max(
                record.largest_observed_working_set_bytes or 0, reading.working_set_bytes)
            if final:
                record.final_query_succeeded = True
                record.exited_at_final_query = exited
            return int(reading.working_set_bytes), exited
        except OSError as error:
            record.errors.append(str(error))
            if final:
                record.final_query_succeeded = False
            return None, None

    def sample_now(self) -> None:
        if not self._started or self._stopped:
            raise RuntimeError("memory sampler is not running")
        with self._lock:
            started = time.perf_counter()
            if self._last_sample_at is not None:
                self._largest_sample_gap_seconds = max(
                    self._largest_sample_gap_seconds, started-self._last_sample_at)
            self._last_sample_at = started
            self._discover()
            working_sets = []
            complete_sample = True
            for record in self._records.values():
                if record.final_query_succeeded and record.exited_at_final_query:
                    continue
                working_set, exited = self._read_record(record)
                if working_set is None:
                    complete_sample = False
                elif not exited:
                    working_sets.append(working_set)
            if working_sets:
                observed = sum(working_sets)
                self._observed_tree_peak = max(self._observed_tree_peak or 0, observed)
            self._sample_count += 1
            if not complete_sample:
                self._sampling_errors.append("one_or_more_process_queries_failed")
            self._largest_sample_duration_seconds = max(
                self._largest_sample_duration_seconds, time.perf_counter()-started)

    def _sample_loop(self) -> None:
        while not self._stop_event.wait(self.sample_interval_s):
            try:
                self.sample_now()
            except Exception as error:
                with self._lock:
                    self._sampling_errors.append(f"sampling thread failed: {type(error).__name__}: {error}")
                self._stop_event.set()
                break

    def finish_child(self, process: subprocess.Popen) -> None:
        """Call after communicate/wait, while Popen's and our handles survive."""
        with self._lock:
            record = self._records.get(int(process.pid))
            if record is None:
                self._unopened[int(process.pid)] = "child was not successfully registered"
                return
            self._read_record(record, final=True)
            if record.final_query_succeeded and record.exited_at_final_query is not True:
                record.errors.append("child is still running at final query")
                record.final_query_succeeded = False
            self.sample_now()

    def stop(self) -> None:
        if not self._started or self._stopped:
            raise RuntimeError("stop a running memory sampler exactly once")
        self._stop_event.set()
        if self._thread:
            self._thread.join()
        with self._lock:
            self.sample_now()
            for record in self._records.values():
                if not record.final_query_succeeded:
                    self._read_record(record, final=True)
                if record.pid != self.root_pid and record.exited_at_final_query is not True:
                    record.final_query_succeeded = False
                    record.errors.append("child not confirmed exited when measurement ended")
            for record in self._records.values():
                try:
                    self.backend.close_handle(record.handle)
                except OSError as error:
                    record.errors.append(f"handle close failed: {error}")
            self._stopped = True

    def report(self) -> dict[str, Any]:
        if not self._stopped:
            raise RuntimeError("stop memory sampling before reporting")
        records = []
        for record in sorted(self._records.values(), key=lambda r: (r.pid != self.root_pid, r.pid)):
            records.append({"pid": record.pid, "role": "parent" if record.pid == self.root_pid else "child",
                "label": record.label, "explicit_registration": record.explicit,
                "native_peak_working_set_mib": None if record.peak_bytes is None else record.peak_bytes/MIB,
                "largest_observed_working_set_mib": None if record.largest_observed_working_set_bytes is None
                    else record.largest_observed_working_set_bytes/MIB,
                "final_native_query_succeeded": record.final_query_succeeded,
                "exited_at_final_query": record.exited_at_final_query,
                "errors": record.errors})
        complete = bool(records) and not self._unopened and not self._discovery_errors
        complete &= all(r["final_native_query_succeeded"] and r["explicit_registration"] for r in records)
        complete &= not self._sampling_errors and self._observed_tree_peak is not None
        parent = next((r for r in records if r["role"] == "parent"), None)
        native_peaks = [r["native_peak_working_set_mib"] for r in records]
        native_sum = sum(native_peaks) if native_peaks and all(p is not None for p in native_peaks) and all(
            r["final_native_query_succeeded"] for r in records) else None
        observed = None if self._observed_tree_peak is None else self._observed_tree_peak/MIB
        return {"measurement_complete": bool(complete), "unit": "MiB (2**20 bytes)",
            "sample_interval_seconds": self.sample_interval_s, "sample_count": self._sample_count,
            "sampling_interval_semantics": "target delay between background samples, not an OS scheduling guarantee",
            "maximum_observed_sample_gap_seconds": self._largest_sample_gap_seconds,
            "maximum_observed_sample_duration_seconds": self._largest_sample_duration_seconds,
            "sampled_tree_peak_working_set_mib": observed if complete else None,
            "observed_tree_peak_working_set_mib_lower_bound": observed,
            "parent_native_peak_working_set_mib": None if parent is None or not parent["final_native_query_succeeded"]
                else parent["native_peak_working_set_mib"],
            "sum_process_native_peaks_mib_upper_bound": native_sum,
            "processes": records, "unopened_processes": self._unopened,
            "discovery_errors": self._discovery_errors, "sampling_errors": self._sampling_errors,
            "tree_metric": "maximum sampled simultaneous sum of live process WorkingSetSize; shared pages count per process",
            "native_metric": "per-process lifetime PeakWorkingSetSize; not an exact simultaneous tree peak",
            "coverage_contract": "every algorithm child must be launched with run_native or explicitly registered and finalized",
            "memory_scope": "fresh algorithm process and its registered descendants; includes all in-process work, even while timing is paused"}


class PerformanceSession:
    """Wall-clock stages plus the explicitly sampled native process-tree memory.

    Stage records are inclusive (nested stages must not be summed). ``pause``
    excludes time, never memory. Quality work needed to break an actual selection
    tie belongs in the algorithm and must not be paused. Final report evaluation
    belongs in a separate fresh process outside this session.
    """

    def __init__(self, sample_interval_s: float = .01, *, memory_backend: Any = None,
                 clock: Any = time.perf_counter, background_sampling: bool = True) -> None:
        self.clock = clock
        self.memory = NativeMemorySampler(sample_interval_s, backend=memory_backend,
            background_sampling=background_sampling)
        self._started_at: float | None = None
        self._finished_at: float | None = None
        self._paused_at: float | None = None
        self._pause_depth = 0
        self._excluded_seconds = 0.
        self._stages: list[dict] = []
        self._pauses: list[dict] = []
        self._machine: dict | None = None

    def __enter__(self) -> PerformanceSession:
        if self._started_at is not None:
            raise RuntimeError("performance sessions are single use")
        self._machine = machine_metadata()
        self._started_at = self.clock()
        self.memory.start()
        return self

    def _active_elapsed(self) -> float:
        if self._started_at is None:
            raise RuntimeError("performance session has not started")
        end = self.clock() if self._finished_at is None else self._finished_at
        paused = 0. if self._paused_at is None else end-self._paused_at
        return end-self._started_at-self._excluded_seconds-paused

    def _require_running(self) -> None:
        if self._started_at is None or self._finished_at is not None:
            raise RuntimeError("operation requires a running performance session")

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        self._require_running()
        if not name:
            raise ValueError("stage name is required")
        started = self._active_elapsed()
        status = "completed"
        try:
            yield
        except BaseException:
            status = "failed"
            raise
        finally:
            self._stages.append({"name": name, "runtime_seconds": self._active_elapsed()-started,
                "status": status, "timing": "inclusive, excluding explicit pauses"})

    @contextmanager
    def pause(self, reason: str) -> Iterator[None]:
        self._require_running()
        if not reason:
            raise ValueError("pause reason is required")
        started = self.clock()
        if self._pause_depth == 0:
            self._paused_at = started
        self._pause_depth += 1
        try:
            yield
        finally:
            finished = self.clock()
            self._pause_depth -= 1
            if self._pause_depth == 0:
                self._excluded_seconds += finished-self._paused_at
                self._paused_at = None
            self._pauses.append({"reason": reason, "wall_seconds": finished-started,
                "memory_excluded": False})

    def run_native(self, command: Any, *, check: bool = False, capture_output: bool = False,
                   timeout: float | None = None, input: Any = None,
                   label: str = "native_child", **popen_options: Any) -> subprocess.CompletedProcess:
        self._require_running()
        if capture_output:
            if "stdout" in popen_options or "stderr" in popen_options:
                raise ValueError("capture_output cannot be combined with stdout/stderr")
            popen_options.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if input is not None:
            if "stdin" in popen_options:
                raise ValueError("input cannot be combined with stdin")
            popen_options["stdin"] = subprocess.PIPE
        process = subprocess.Popen(command, **popen_options)
        self.memory.register_child(process, label=label)
        try:
            stdout, stderr = process.communicate(input=input, timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            stdout, stderr = process.communicate()
            raise subprocess.TimeoutExpired(command, timeout, output=stdout, stderr=stderr)
        except BaseException:
            process.kill()
            process.communicate()
            raise
        finally:
            self.memory.finish_child(process)
        result = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
        if check:
            result.check_returncode()
        return result

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self._finished_at = self.clock()
        self.memory.stop()

    def report(self) -> dict[str, Any]:
        if self._finished_at is None:
            raise RuntimeError("finish the performance session before reporting")
        memory = self.memory.report()
        return {"measurement_version": MEASUREMENT_VERSION,
            "runtime_seconds": self._active_elapsed(),
            "total_observed_wall_seconds": self._finished_at-self._started_at,
            "excluded_wall_seconds": self._excluded_seconds,
            "runtime_scope": "algorithm process: load, own-source construction, RGB8 fitting, packing, native validity and selection; includes any quality work required for selection ties",
            "final_common_quality_evaluation": "must run in a different fresh process outside this measurement",
            "fresh_process_required": True, "stages": self._stages, "pauses": self._pauses,
            "machine": self._machine, **memory}
