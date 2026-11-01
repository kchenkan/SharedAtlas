"""Full fresh baseline-conditioned search, not a selected-candidate replay.

All raw-input baseline construction, quality-envelope evaluation, proposal
generation, feedback, repair, packing, and selection execute inside the clock.
Only the final render_sota_dataset presentation command is suppressed. Five
initial native commands retain their historical flags (notably xatlas without
free rotation); all later branches are determined by newly measured states.
The exact row-dominance provider reduces greedy position ranking without
changing a correlation, search budget, transform, state, frontier or beam rule.
The current implementation is explicitly identified, not called the old v10
code. Its cost can accompany old quality only after independent exact-output
QA. A changed valid result is kept separately, never relabelled a reproduction.
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import threading
import time
from typing import Any

from tools import replay_external_baseline_performance as base
from sharedatlas import packing_aware_carving as carving
from sharedatlas import packing_aware_carving_accelerated as accelerated


ROOT = Path(__file__).resolve().parents[2]
VERSION = "full-conditioned-search-original-initial-flags-exact-accelerated-v3"
INITIAL_IDS = (*base.METHODS, "sharedatlas_8start", "sharedatlas_8start_adaptive")
LEGACY_SCRIPT = "b7731dffd76c867d63d6089a2a6d960a0918dc8308bb49e27f09c613ac1e65e1"
KNOBS = {"texture_scale": .5, "texture_scale_steps": 64, "maximum_sander_l2": 1.55,
    "maximum_sander_linf": 3., "gutter_px": 4, "maximum_dimension": 2048,
    "sae_samples": 200000, "render_size": 512, "pixels_per_degree": 67.,
    "packing_starts": 8, "coarse_denominator": 64, "fine_denominator": 1024,
    "axis_denominator": 64, "rotation_degrees": [-2., 2.], "rotation_step": .005,
    "carving_tile_policy": "round(res*300/2048),res/8,3res/16,res/4; each at least 32",
    "carving_orders": 8, "carving_workers": 4, "carving_width_candidates": 7,
    "carving_beam": 1, "carving_branching": 2, "carving_provisional_candidates": 1,
    "outer_workers": 2, "blas_threads": 2, "sample_interval_seconds": .1}
KNOBS["native_subprocess_timeout_seconds"] = 600
IMPLEMENTATIONS = ("python/tools/profile_conditioned_full_pipeline_accelerated.py",
    "python/sharedatlas/run_sota_dataset.py", "python/sharedatlas/packing_aware_carving.py",
    "python/sharedatlas/packing_aware_carving_accelerated.py",
    "python/tests/test_carving_accelerated_exact.py",
    "python/sharedatlas/paper_surface_metrics.py", "python/sharedatlas/paper_l2_stretch.py",
    "python/sharedatlas/stored_texture.py", "python/sharedatlas/render_textured_model.py",
    "python/sharedatlas/render_atlas.py", "python/tools/transfer_obj_uv.py",
    "python/sharedatlas/standalone_perf_measurement_external.py",
    "python/sharedatlas/standalone_perf_measurement.py",
    "python/tools/replay_external_baseline_performance.py",
    "python/tools/wait_sketchfab_baseline_performance.py",
    "python/tests/test_profile_conditioned_full_pipeline_accelerated.py",
    "build_fill/sharedatlas_eval.exe", "build/external/UVAtlas-build/bin/Release/uvatlastool.exe")
load, save, digest, assert_hashes = base.load, base.save, base.digest, base.assert_hashes


def initial_prefix(command: list[str], method_id: str, *, mesh: Path, resolution: int,
                   executable: Path) -> list[str]:
    """Only discard output filenames and bind the fresh executable/raw input."""
    command = list(map(str, command))
    expected = {"--resolution": 2048, "--input-resolution": resolution, "--gutter": 4,
        "--texture-scale": .5, "--texture-scale-steps": 64, "--max-paper-l2": 1.55,
        "--max-paper-linf": 3., "--packing-starts": 1 if method_id in base.METHODS else 8}
    for flag, value in expected.items():
        if command.count(flag) != 1 or float(command[command.index(flag)+1]) != value:
            raise ValueError(f"Historical initial command differs at {flag}")
    if "--texture-size-protocol" not in command or command.count("--mesh") != 1:
        raise ValueError("A source-UV texture-size command is required")
    if Path(command[command.index("--mesh")+1]).resolve() != mesh.resolve():
        raise ValueError("Historical initial command does not use the same raw mesh")
    oracle = base.METHODS.get(method_id, "quality-ensemble")
    if command.count("--packing-oracle") != 1 or command[command.index("--packing-oracle")+1] != oracle:
        raise ValueError("Initial native oracle differs from the declared method")
    if method_id == "xatlas_official" and "--free-rotation" in command:
        raise ValueError("The historical xatlas baseline has no free-rotation flag")
    if any("repeat" in flag or "merge" in flag for flag in command if flag.startswith("--")):
        raise ValueError("The evaluated full pipeline does not merge or reuse charts")
    if ("--adaptive-chart-scales" in command) != (method_id == "sharedatlas_8start_adaptive"):
        raise ValueError("Uniform/adaptive initial recipe mismatch")
    drop = set()
    for flag in ("--output", "--uv-output", "--diagnostic-output"):
        if command.count(flag) != 1:
            raise ValueError("Ambiguous historical output destination")
        index = command.index(flag)
        drop.update((index, index+1))
    prefix = [value for index, value in enumerate(command) if index not in drop]
    prefix[0] = str(executable.resolve())
    prefix[prefix.index("--mesh")+1] = str(mesh.resolve())
    return prefix


def historical_initial(row: dict, source: dict, source_path: Path) -> tuple[dict, Path, str]:
    """A failed timed-out initial attempt has a command, not a completed provenance."""
    if row.get("provenance"):
        path = Path(row["provenance"])
        return load(path), path, "completed initial native provenance"
    error = str(row.get("error", ""))
    if row.get("status") != "failed" or not error.startswith("Command '") or not error.endswith("timed out after 600 seconds"):
        raise ValueError("Missing historical command provenance cannot be guessed from a selected atlas")
    start, end = error.find("["), error.rfind("]")
    command = ast.literal_eval(error[start:end+1])
    if not isinstance(command, list) or not all(isinstance(value, str) for value in command):
        raise ValueError("The historical timed-out command must be a literal argument list")
    return {"command": command, "implementations": source["experiment"]["implementation_fingerprints"]}, source_path, "archived timed-out command; original 600-second failure retained as evidence"


def cli_arguments(plan: dict, output: Path) -> list[str]:
    return ["run_sota_dataset", "--config", plan["raw_config"], "--prepared-root", plan["prepared_root"],
        "--executable", plan["executable"], "--uvatlas-tool", plan["uvatlas_tool"], "--output", str(output),
        "--protocol", "texture-size", "--resolution", "1024", "--max-output-dimension", "2048",
        "--gutter", "4", "--texture-scale", "0.5", "--texture-scale-steps", "64",
        "--max-paper-l2", "1.55", "--max-paper-linf", "3.0", "--sae-samples", "200000",
        "--quality-render-size", "512", "--timeout", "600", "--paper-core", "--force"]


def prepare(control: Path) -> None:
    control = control.resolve()
    if control != ROOT/"build/experiments/guarded47c" or control.exists() or (ROOT/"build/g47c").exists():
        raise ValueError("Use the fresh explicit guarded47c control root")
    definition_path = ROOT/"configs/standalone_corpora_v1.json"
    suite_path = ROOT/"configs/paper_benchmark_suite.json"
    definition, suite = load(definition_path), load(suite_path)
    control.mkdir(parents=True)
    for name in ("p", "qplan", "raw", "q", "logs", "snapshot"):
        (control/name).mkdir()
    implementations, snapshots = {}, {}
    for index, relative in enumerate(IMPLEMENTATIONS):
        source = ROOT/relative
        target = control/"snapshot"/f"{index:02d}_{source.name}"
        shutil.copy2(source, target)
        implementations[str(source)] = digest(source)
        snapshots[str(target)] = digest(target)
    watched = {str(path): digest(path) for path in (definition_path, suite_path)}
    plans, algorithm_inputs = [], {}
    for dataset in ("boxcutter67", "sketchfab64"):
        spec = next(row for row in definition["datasets"] if row["id"] == dataset)
        source_path = ROOT/"build/experiments/paper_corpora"/dataset/"texture-size-final-v10/dataset_results.json"
        source = load(source_path)
        raw_config_path = ROOT/spec["config"]
        raw_config = load(raw_config_path)
        watched.update({str(source_path): digest(source_path), str(raw_config_path): digest(raw_config_path)})
        ids = spec["source_valid_assets"]
        if len(ids) != (22 if dataset == "boxcutter67" else 25) or ids != sorted(set(ids)):
            raise ValueError("Preserve the exact predeclared 22+25 inputs")
        for asset_id in ids:
            asset = next(row for row in source["assets"] if row["id"] == asset_id)
            configured = copy.deepcopy(next(row for row in raw_config["assets"] if row["id"] == asset_id))
            if (asset.get("input_validity", {}).get("valid") is not True or asset.get("repeat_groups") != 0
                    or configured.get("repeat_manifest") or configured.get("merge_orbits")):
                raise ValueError("Only the original valid, no-merge/no-reuse source-UV cohort is allowed")
            mesh = Path(asset["mesh"]).resolve()
            if digest(mesh) != asset["common_input"]["physical_obj_sha256"]:
                raise ValueError("Raw input changed")
            index = len(plans)
            prepared_root = (ROOT/spec["prepared_root"]).resolve()
            configured_texture = (prepared_root/configured["source_texture"]).resolve() if configured.get("source_texture") else None
            original_texture = Path(asset["common_input"]["source_texture"]).resolve() if asset["common_input"].get("source_texture") else None
            if ((prepared_root/configured["mesh"]).resolve() != mesh
                    or configured_texture != original_texture
                    or int(configured.get("input_resolution", 1024)) != int(asset["input_resolution"])
                    or int(configured.get("input_texture_texels", int(asset["input_resolution"])**2)) != int(asset["input_texture_texels"])):
                raise ValueError("Fresh raw configuration must preserve the original mesh, albedo and real texture denominator")
            metadata = prepared_root/configured.get("metadata", f"{asset_id}.json")
            legacy_repeat = prepared_root/f"{asset_id}_repeats.json"
            ignored_repeat = None
            if legacy_repeat.is_file():
                ignored_repeat = {"path": str(legacy_repeat), "sha256": digest(legacy_repeat),
                    "original_declared_repeat_groups": 0,
                    "ignored_group_count": len(load(legacy_repeat).get("repeat_groups", [])),
                    "reason": "undeclared optional repeat manifest added after the original repeat_groups=0 experiment; original no-reuse protocol is preserved"}
            one = {**raw_config, "assets": [configured], "input_mode": "source-uv"}
            one_path = control/"raw"/f"{index:02d}.json"
            save(one_path, one)
            initial = {}
            for method_id in INITIAL_IDS:
                row = next(row for row in asset["methods"] if row["id"] == method_id)
                provenance, provenance_path, provenance_kind = historical_initial(row, source, source_path)
                if (provenance["implementations"].get("run_sota_dataset") != LEGACY_SCRIPT
                        or provenance["implementations"].get("sharedatlas_eval") != base.OLD_BINARY):
                    raise ValueError("Original initial method provenance is not the declared v10 implementation")
                prefix = initial_prefix(provenance["command"], method_id, mesh=mesh,
                    resolution=int(asset["input_resolution"]), executable=ROOT/"build_fill/sharedatlas_eval.exe")
                initial[method_id] = {"prefix": prefix,
                    "identity": {key: row[key] for key in ("id", "label", "classification", "ranking_comparable", "comparison_scope")},
                    "original_command_sha256": hashlib.sha256(json.dumps(provenance["command"]).encode()).hexdigest(),
                    "original_provenance": str(provenance_path), "original_provenance_sha256": digest(provenance_path),
                    "original_provenance_kind": provenance_kind, "original_status": row["status"]}
                watched[str(provenance_path)] = digest(provenance_path)
            plan = {"index": index, "dataset": dataset, "asset_id": asset_id, "raw_config": str(one_path),
                "prepared_root": str(prepared_root), "mesh": str(mesh),
                "mesh_sha256": digest(mesh), "source_texture": asset["common_input"].get("source_texture"),
                "source_texture_sha256": asset["common_input"].get("source_texture_sha256"),
                "input_resolution": asset["input_resolution"], "input_texture_texels": asset["input_texture_texels"],
                "executable": str(ROOT/"build_fill/sharedatlas_eval.exe"),
                "uvatlas_tool": str(ROOT/"build/external/UVAtlas-build/bin/Release/uvatlastool.exe"),
                "initial_methods": initial, "search_knobs": KNOBS,
                "ignored_implicit_repeat": ignored_repeat,
                "candidate_generation": "execute the current complete paper-core main from raw inputs; no old candidates or selected transforms",
                "algorithm_reads_old_quality_or_uv": False}
            plan_path = control/"p"/f"{index:02d}.json"
            save(plan_path, plan)
            per_algorithm_inputs = {str(path): digest(path) for path in (one_path, plan_path, mesh)}
            for additional_input in (metadata, legacy_repeat):
                if additional_input.is_file():
                    per_algorithm_inputs[str(additional_input)] = digest(additional_input)
                    watched[str(additional_input)] = digest(additional_input)
            if plan["source_texture"]:
                per_algorithm_inputs[str(Path(plan["source_texture"]))] = plan["source_texture_sha256"]
            algorithm_inputs[str(plan_path)] = per_algorithm_inputs
            selected = next(row for row in asset["methods"] if row["id"] == "sharedatlas_quality_guarded")
            quality_path = Path(selected["quality_metrics"])
            quality = load(quality_path)
            old_uv = Path(selected["provenance"]).parent/"uv.json"
            old_png = Path(quality["artifacts"]["atlas"])
            qa_path = control/"qplan"/f"{index:02d}.json"
            save(qa_path, {"index": index, "asset_id": asset_id, "dataset": dataset,
                "old_selected_id": selected["selected_candidate_id"], "old_selected_uv": str(old_uv),
                "old_selected_png": str(old_png), "old_quality": selected,
                "old_source_script_sha256": LEGACY_SCRIPT,
                "reference_files": {str(path): digest(path) for path in (source_path, old_uv, old_png, quality_path)}})
            watched.update({str(path): digest(path) for path in (one_path, plan_path, qa_path, mesh)})
            if plan["source_texture"]:
                texture = Path(plan["source_texture"])
                if digest(texture) != plan["source_texture_sha256"]:
                    raise ValueError("Raw albedo changed")
                watched[str(texture)] = digest(texture)
            plans.append({"index": index, "asset_id": asset_id, "dataset": dataset,
                "plan": str(plan_path), "qa_plan": str(qa_path)})
    config = {"version": VERSION, "plans": plans, "count": 47, "search_knobs": KNOBS,
        "implementation_status": "current frozen code with original initial native flags; NOT identical historical v10 source",
        "exact_acceleration": {"version": accelerated.VERSION,
            "provider": "python/sharedatlas/packing_aware_carving_accelerated.py",
            "scope": "greedy row-dominance ranking and impossible-box bound only; original full correlation, rotations, beam, order and frontier unchanged",
            "original_frontier_reference_captured_before_process_local_routing": True},
        "original_source_sha256": LEGACY_SCRIPT,
        "current_source_sha256": implementations[str(ROOT/"python/sharedatlas/run_sota_dataset.py")],
        "declared_original_texture_size_protocol": suite["modes"]["texture-size"],
        "scope": "raw input and preflight, 3 baseline layouts+envelope SAE/FLIP, all generated states and decision quality, packing, repair, cutting, selection and RGB8, including per-candidate previews; excludes only the final common presentation report",
        "pilot_assets": [["boxcutter67", "seamster_knot"], ["sketchfab64", "abra"]],
        "full_gate": "both full-pipeline pilots must reproduce the old geometry and every RGB8 pixel; then all 47 must match before any mean is reassigned",
        "worker_root": str(ROOT/"build/g47c"), "old_results_modified": False,
        "optional_repeat_policy": "all original records have repeat_groups=0; ignore exact later undeclared legacy manifest paths (including empty declarations) so all algorithm and quality calls receive repeat_manifest=None",
        "barriers": {"standalone": str(ROOT/"build/experiments/s25a"),
            "baseline": str(ROOT/"build/experiments/sbperf25"),
            "baseline_audit": str(ROOT/"build/experiments/sbperf25_wait_a/verified_means.json")}}
    save(control/"configuration.json", config)
    watched[str(control/"configuration.json")] = digest(control/"configuration.json")
    save(control/"lock.json", {"watched_inputs": watched, "algorithm_inputs_by_plan": algorithm_inputs,
        "implementations": implementations, "snapshots": snapshots})
    save(control/"status.json", {"state": "prepared", "completed": 0, "total": 47})


class ProgressWriter:
    """Synchronous, bounded-rate observation: never changes candidate order."""

    def __init__(self, worker: Path, interval_seconds: float = 5.):
        self.path = worker/"algorithm_progress.json"
        self.interval_seconds = interval_seconds
        self.last_write = -math.inf
        self.events = 0
        self.frontiers = 0
        self.lock = threading.Lock()

    def __call__(self, event: dict) -> None:
        from tools.wait_sketchfab_baseline_performance import atomic_status

        with self.lock:
            self.events += 1
            self.frontiers += event.get("event") == "frontier_start"
            now = time.perf_counter()
            if (event.get("event") not in ("frontier_start", "frontier_done")
                    and now-self.last_write < self.interval_seconds):
                return
            atomic_status(self.path, {"algorithm_pid": os.getpid(),
                "updated_utc": datetime.now(timezone.utc).isoformat(),
                "event_count": self.events, "frontier_count": self.frontiers, **event})
            self.last_write = now


@contextmanager
def instrument_pipeline(pipeline: Any, plan: dict, perf: Any, *, progress: Any = None):
    original_methods, original_result, original_run, original_argv = (
        pipeline.METHODS, pipeline.method_result, subprocess.run, sys.argv)
    original_frontier = carving.packing_aware_carve_frontier
    accelerated.assert_original_implementation()
    if original_frontier is not accelerated._ORIGINAL_FRONTIER:
        raise ValueError("A fresh process with the genuine original frontier is required before isolated routing")

    def routed_frontier(source_document, **options):
        if "progress" in options:
            raise ValueError("Legacy algorithm must not replace the independent progress observer")
        return accelerated.packing_aware_carve_frontier(source_document, **options, progress=progress)
    calls, commands, report_skips = [], [], []
    active_initial = [None]
    original_is_file = Path.is_file
    ignored_repeat = plan.get("ignored_implicit_repeat")
    ignored_path = Path(ignored_repeat["path"]) if ignored_repeat else None
    ignored_reads = []

    def protocol_is_file(path, *args, **kwargs):
        if ignored_path is not None and path == ignored_path:
            ignored_reads.append(str(path))
            return False
        return original_is_file(path, *args, **kwargs)

    def method_result(asset_directory, method, mesh, repeat_manifest, common, **options):
        if repeat_manifest is not None:
            raise ValueError("The original no-reuse protocol must not pass a repeat manifest to native or quality evaluation")
        identity = method["id"]
        if identity in plan["initial_methods"]:
            declared = plan["initial_methods"][identity]
            method = {**method, **declared["identity"], "arguments": []}
            common = list(declared["prefix"])
            calls.append(identity)
        previous = active_initial[0]
        active_initial[0] = identity if identity in plan["initial_methods"] else None
        try:
            result = original_result(asset_directory, method, mesh, repeat_manifest, common, **options)
            for record in commands:
                if record["method_id"] == identity:
                    record["status"] = result.get("status")
            return result
        finally:
            active_initial[0] = previous

    def tracked_run(command, **options):
        if isinstance(command, list) and "sharedatlas.render_sota_dataset" in command:
            report_skips.append(command)
            return subprocess.CompletedProcess(command, 0)
        record = None
        if (active_initial[0] is not None and isinstance(command, list)
                and "--packing-oracle" in command and Path(command[0]).resolve() == Path(plan["executable"]).resolve()):
            identity = active_initial[0]
            prefix = initial_prefix(command, identity, mesh=Path(plan["mesh"]),
                resolution=int(plan["input_resolution"]), executable=Path(plan["executable"]))
            if prefix != plan["initial_methods"][identity]["prefix"]:
                raise ValueError("Fresh initial native command differs from its frozen historical flags")
            record = {"method_id": identity, "command": list(command), "historical_flags_identical": True}
            commands.append(record)
        try:
            completed = perf.run_native(command, label="full_pipeline_subprocess", **options)
            if record is not None:
                record["returncode"] = completed.returncode
            return completed
        except Exception as error:
            if record is not None:
                record["exception"] = f"{type(error).__name__}: {error}"
            raise

    pipeline.METHODS = [copy.deepcopy(row) for row in original_methods
        if row["id"] in (*base.METHODS, "sharedatlas_8start")]
    pipeline.method_result = method_result
    subprocess.run = tracked_run
    Path.is_file = protocol_is_file
    # Legacy generators import this export inside their functions.  The
    # provider has already saved the genuine function, so there is no recursive
    # self-clone. This routing exists only in this fresh algorithm process.
    carving.packing_aware_carve_frontier = routed_frontier
    evidence = {"initial_methods_executed": calls, "initial_native_commands": commands,
        "final_report_commands_excluded": report_skips,
        "ignored_later_implicit_repeat_manifest": ignored_repeat,
        "ignored_implicit_repeat_file_checks": ignored_reads,
        "exact_acceleration_version": accelerated.VERSION,
        "full_original_correlation_and_search_budgets_preserved": True}
    try:
        yield evidence
    finally:
        pipeline.METHODS, pipeline.method_result, subprocess.run, sys.argv = (
            original_methods, original_result, original_run, original_argv)
        Path.is_file = original_is_file
        carving.packing_aware_carve_frontier = original_frontier


def algorithm(control: Path, plan_path: Path, worker: Path) -> None:
    from sharedatlas.standalone_perf_measurement_external import ExternalPerformanceSession

    lock = load(control/"lock.json")
    # Only the coordinator/independent QA reads old comparison records. The
    # fresh algorithm receives raw inputs, frozen command flags and code only.
    assert_hashes({**lock["algorithm_inputs_by_plan"][str(plan_path)], **lock["implementations"]})
    if worker.exists():
        raise FileExistsError("Fresh raw-input full-pipeline worker required")
    if any(os.environ.get(name) != "2" for name in base.THREAD_ENV):
        raise ValueError("Set BLAS/OMP limits before starting the algorithm process")
    worker.mkdir(parents=True)
    pipeline = importlib.import_module("sharedatlas.run_sota_dataset")
    plan = load(plan_path)
    output = worker/"o"
    with ExternalPerformanceSession(sample_interval_s=.1, monitor_directory=worker/"monitor") as perf:
        with instrument_pipeline(pipeline, plan, perf, progress=ProgressWriter(worker)) as activity:
            sys.argv = cli_arguments(plan, output)
            with perf.stage("complete_baseline_conditioned_generation_and_feedback"):
                pipeline.main()
            document = load(output/"dataset_results.json")
            if len(document["assets"]) != 1 or document["assets"][0]["id"] != plan["asset_id"]:
                raise ValueError("The full pipeline must execute exactly this declared raw asset")
            selected = next(row for row in document["assets"][0]["methods"] if row["id"] == "sharedatlas_quality_guarded")
            if (sorted(activity["initial_methods_executed"]) != sorted(INITIAL_IDS)
                    or sorted(row["method_id"] for row in activity["initial_native_commands"]) != sorted(INITIAL_IDS)):
                raise ValueError("The full method did not execute every initial source exactly once")
    performance = perf.report()
    performance.update(version=VERSION, asset_id=plan["asset_id"], dataset=plan["dataset"],
        runtime_scope=load(control/"configuration.json")["scope"],
        all_baseline_initialization_and_envelope_quality_included=True,
        all_candidate_generation_and_decision_quality_included=True,
        exact_acceleration_version=accelerated.VERSION,
        progress_observation="synchronous bounded-rate events, included in elapsed time; no altered result order",
        final_common_quality_evaluation="decision SAE/FLIP INCLUDED; only final common presentation and independent proof excluded",
        old_selected_output_replayed=False, old_candidate_portfolio_used=False, activity=activity)
    save(worker/"performance.json", performance)
    save(worker/"selected.json", selected)
    save(worker/"frozen_manifest.json", {"asset_id": plan["asset_id"], "dataset": plan["dataset"],
        "artifacts": {str(path.resolve()): digest(path) for path in worker.rglob("*") if path.is_file()},
        "selected": selected, "old_quality_or_layout_read_for_algorithm": False,
        "performance": str(worker/"performance.json")})


def topology_hash(document: dict, mesh: Path, stored_charts: int) -> str:
    """Reconstruct the packed partition: repair cuts may split source charts."""
    physical_faces, _source_partition = base.load_source_chart_topology(mesh)
    return base.topology_sha256(document, mesh_faces=physical_faces,
        allow_implicit_identity=True, expected_chart_count=stored_charts)


def quality_checks(new: dict, old: dict) -> dict[str, bool]:
    exact = ("atlas_width", "atlas_height", "texture_texels", "stored_charts",
        "canonical_charts", "physical_charts", "flip_count", "degenerate_3d_count",
        "degenerate_uv_count", "geometric_self_overlap_pair_count",
        "inter_chart_overlap_pixels", "out_of_bounds_pixels")
    floating = ("l2_stretch", "linf_stretch", "sae_rgb255", "flip_mean", "occupancy",
        "texture_texel_ratio")
    checks = {name: new.get(name) == old.get(name) for name in exact if name in old}
    checks.update({name: (name in new and math.isfinite(float(new[name]))
        and math.isclose(float(new[name]), float(old[name]), rel_tol=1e-9, abs_tol=1e-8))
        for name in floating if name in old})
    return checks


def rgb8_png(path: Path) -> bool:
    with path.open("rb") as stream:
        header = stream.read(33)
    return (len(header) == 33 and header[:8] == b"\x89PNG\r\n\x1a\n"
        and header[12:16] == b"IHDR" and header[24:26] == b"\x08\x02")


def verify(control: Path, entry: dict, worker: Path, target: Path) -> dict:
    import numpy as np
    from PIL import Image
    from sharedatlas.stored_texture import geometry_sha256

    qa = load(Path(entry["qa_plan"]))
    plan = load(Path(entry["plan"]))
    frozen = load(worker/"frozen_manifest.json")
    assert_hashes(frozen["artifacts"])
    assert_hashes(qa["reference_files"])
    selected = frozen["selected"]
    performance = load(worker/"performance.json")
    if selected.get("status") != "ok":
        result = {"asset_id": entry["asset_id"], "dataset": entry["dataset"],
            "compatible_with_old_quality": False, "state": "blocked_compatible_no_cost_reassignment",
            "reason": "Fresh full search did not produce a certified selected atlas; preserve the new result separately",
            "new_result": selected, "old_selected_id": qa["old_selected_id"],
            "new_execution_cost": {"runtime_seconds": performance["runtime_seconds"],
                "peak_memory_mib": performance["peak_memory_mb"]},
            "runtime_seconds_for_old_row": None, "peak_memory_mib_for_old_row": None,
            "measurement_complete": performance["measurement_complete"], "old_results_modified": False,
            "worker_manifest_sha256": digest(worker/"frozen_manifest.json")}
        save(target, result)
        return result
    new_uv = Path(selected["provenance"]).parent/"uv.json"
    quality = load(Path(selected["quality_metrics"]))
    new_png = Path(quality["artifacts"]["atlas"])
    new, old = load(new_uv), load(Path(qa["old_selected_uv"]))
    old_png = Path(qa["old_selected_png"])
    with Image.open(new_png) as actual_image, Image.open(old_png) as expected_image:
        same_pixels = actual_image.mode == expected_image.mode == "RGB" and np.array_equal(
            np.asarray(actual_image), np.asarray(expected_image))
    topology_error = None
    try:
        same_topology = topology_hash(new, Path(plan["mesh"]), int(selected["stored_charts"])) == topology_hash(
            old, Path(plan["mesh"]), int(qa["old_quality"]["stored_charts"]))
    except ValueError as error:
        same_topology, topology_error = False, str(error)
    checks = {"geometry_identical": geometry_sha256(new) == geometry_sha256(old),
        "physical_canonical_chart_partition_identical": same_topology,
        "dimensions_identical": (new["atlas_width"], new["atlas_height"]) == (old["atlas_width"], old["atlas_height"]),
        "actual_rgb8_encoding_confirmed": rgb8_png(new_png) and rgb8_png(old_png),
        "actual_rgb8_pixels_identical": bool(same_pixels)}
    metric_checks = quality_checks(selected, qa["old_quality"])
    checks["reported_quality_storage_identical_within_numeric_tolerance"] = all(metric_checks.values())
    matched = all(checks.values()) and performance.get("measurement_complete") is True
    result = {"asset_id": entry["asset_id"], "dataset": entry["dataset"], **checks,
        "compatible_with_old_quality": matched, "old_selected_id": qa["old_selected_id"],
        "new_selected_id": selected["selected_candidate_id"], "new_result": selected,
        "state": "compatible" if matched else "blocked_compatible_no_cost_reassignment",
        "new_execution_cost": {"runtime_seconds": performance["runtime_seconds"], "peak_memory_mib": performance["peak_memory_mb"]},
        "runtime_seconds_for_old_row": performance["runtime_seconds"] if matched else None,
        "peak_memory_mib_for_old_row": performance["peak_memory_mb"] if matched else None,
        "measurement_complete": performance["measurement_complete"], "old_results_modified": False,
        "implementation_identical_to_v10": False, "current_code_old_declared_initial_flags": True,
        "metric_checks": metric_checks, "metric_tolerances": {"absolute": 1e-8, "relative": 1e-9},
        "topology_validation_error": topology_error,
        "worker_manifest_sha256": digest(worker/"frozen_manifest.json")}
    save(target, result)
    return result


def run_one(control: Path, entry: dict, *, pilot: bool) -> dict:
    token = ("p" if pilot else "w")+f"{entry['index']:02d}"
    worker = ROOT/"build/g47c"/token
    target = control/"q"/f"{token}.json"
    environment = dict(os.environ, PYTHONPATH=str(ROOT/"python"), PYTHONUNBUFFERED="1")
    environment.update({name: "2" for name in base.THREAD_ENV})
    command = [sys.executable, "-B", "-m", "tools.profile_conditioned_full_pipeline_accelerated", "algorithm",
        "--control", str(control), "--plan", entry["plan"], "--worker", str(worker)]
    result = {**entry, "worker": str(worker), "state": "execution_failed"}
    try:
        with (control/"logs"/f"{token}.log").open("x", encoding="utf-8") as stream:
            completed = subprocess.run(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
            if completed.returncode:
                raise RuntimeError(f"Full pipeline process failed {completed.returncode}; preserve {token}.log")
        command = [sys.executable, "-B", "-m", "tools.profile_conditioned_full_pipeline_accelerated", "verify",
            "--control", str(control), "--plan", entry["plan"], "--worker", str(worker), "--result", str(target)]
        with (control/"logs"/f"{token}_qa.log").open("x", encoding="utf-8") as stream:
            completed = subprocess.run(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
            if completed.returncode:
                raise RuntimeError(f"Independent proof process failed {completed.returncode}; preserve {token}_qa.log")
        proof = load(target)
        result.update(state=proof["state"], verification=proof)
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    save(control/"q"/f"{token}_execution.json", result)
    return result


def barriers_ready() -> bool:
    from tools.wait_sketchfab_baseline_performance import standalone_gate

    s25 = ROOT/"build/experiments/s25a"
    status_path = ROOT/"build/experiments/sbperf25_wait_a/status.json"
    if not (s25/"progress.json").is_file() or not status_path.is_file():
        return False
    source, baseline = load(s25/"progress.json"), load(status_path)
    if source.get("state") == "terminal_with_failures" or baseline.get("state") == "stopped_requires_attention":
        raise RuntimeError("Earlier experiment ended with failures; do not start a new measurement phase")
    completed_source_states = {"completed_and_frozen", "completed_frozen_and_compared",
        "frozen_awaiting_comparison", "completed_frozen"}
    if source.get("state") not in completed_source_states or baseline.get("state") != "completed_frozen_and_audited":
        return False
    definition = load(ROOT/"configs/standalone_corpora_v1.json")
    ids = next(row["source_valid_assets"] for row in definition["datasets"] if row["id"] == "sketchfab64")
    state, _evidence = standalone_gate(s25, ids)
    source_freeze = load(s25/"frozen_manifest.json")
    baseline_proof = load(ROOT/"build/experiments/sbperf25_wait_a/verified_means.json")
    if (state != "ready" or source_freeze.get("asset_ids") != ids or source_freeze.get("external_baselines_read") is not False
            or baseline_proof.get("all_68_same_output_verified") is not True
            or baseline_proof.get("baseline_manifest_sha256") != digest(ROOT/"build/experiments/sbperf25/frozen_manifest.json")):
        raise ValueError("Earlier complete population freezes/proofs are missing")
    return True


def status(control: Path, state: str, **extra) -> None:
    from tools.wait_sketchfab_baseline_performance import atomic_status

    atomic_status(control/"status.json", {"state": state,
        "updated_utc": datetime.now(timezone.utc).isoformat(), **extra})


def execution_artifacts(control: Path, results: list[dict]) -> dict[str, str]:
    paths = {str(path.resolve()): digest(path) for path in control.rglob("*")
        if path.is_file() and path.name not in ("status.json", "status.tmp", "frozen_manifest.json")}
    for result in results:
        manifest = Path(result["worker"])/"frozen_manifest.json"
        if manifest.is_file():
            paths[str(manifest.resolve())] = digest(manifest)
            recorded = load(manifest)["artifacts"]
            assert_hashes(recorded)
            paths.update(recorded)
    return paths


def complete_compatible(results: list[dict], entries: list[dict]) -> bool:
    expected = {(row["index"], row["dataset"], row["asset_id"]) for row in entries}
    observed = [(row["index"], row["dataset"], row["asset_id"]) for row in results]
    return (len(expected) == len(entries) == len(observed) == len(set(observed))
        and set(observed) == expected and all(row.get("state") == "compatible"
            and row.get("verification", {}).get("compatible_with_old_quality") is True
            and row.get("verification", {}).get("measurement_complete") is True for row in results))


def run_cohort(control: Path, *, pilot: bool) -> list[dict]:
    config, lock = load(control/"configuration.json"), load(control/"lock.json")
    assert_hashes({**lock["watched_inputs"], **lock["implementations"], **lock["snapshots"]})
    if not barriers_ready():
        raise ValueError("Wait for standalone25 and its 68 baseline constructions to stop and freeze")
    if (control/("pilot_results.json" if pilot else "summary.json")).exists():
        raise FileExistsError("A completed or partial cohort is evidence, not a destination for silent replay")
    entries = config["plans"]
    if pilot:
        entries = [entry for entry in entries if [entry["dataset"], entry["asset_id"]] in config["pilot_assets"]]
    else:
        proof = load(control/"pilot_results.json")
        if proof.get("both_compatible") is not True or proof.get("configuration_sha256") != digest(control/"configuration.json"):
            raise ValueError("Both same-configuration full-pipeline pilots must reproduce the old outputs")
        assert_hashes(load(control/"pilot_freeze_manifest.json")["artifacts"])
    results = []
    queue = iter(entries)
    stop = False
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {}
        for _ in range(min(2, len(entries))):
            entry = next(queue)
            futures[pool.submit(run_one, control, entry, pilot=pilot)] = entry
        while futures:
            future = next(as_completed(futures))
            futures.pop(future)
            result = future.result()
            results.append(result)
            stop |= result["state"] != "compatible"
            status(control, "pilot_running" if pilot else "full_running", completed=len(results), total=len(entries),
                encountered_incompatibility=stop)
            if not stop:
                entry = next(queue, None)
                if entry:
                    futures[pool.submit(run_one, control, entry, pilot=pilot)] = entry
    results.sort(key=lambda row: row["index"])
    if pilot:
        passed = len(entries) == 2 and complete_compatible(results, entries)
        save(control/"pilot_results.json", {"results": results, "both_compatible": passed,
            "configuration_sha256": digest(control/"configuration.json")})
        save(control/"pilot_freeze_manifest.json", {"both_compatible": passed,
            "artifacts": execution_artifacts(control, results)})
        if not passed:
            status(control, "blocked_compatible_no_cost_reassignment", results=results)
            raise RuntimeError("Changed or failed pilot preserved; no old quality receives new execution costs")
    else:
        passed = len(entries) == 47 and complete_compatible(results, entries)
        means = []
        if passed:
            for dataset in ("boxcutter67", "sketchfab64"):
                rows = [row["verification"] for row in results if row["dataset"] == dataset]
                means.append({"dataset": dataset, "n": len(rows),
                    "runtime_seconds": statistics.fmean(row["runtime_seconds_for_old_row"] for row in rows),
                    "peak_memory_mib": statistics.fmean(row["peak_memory_mib_for_old_row"] for row in rows)})
        save(control/"summary.json", {"all_47_compatible": passed, "means_for_old_rows": means,
            "results": results, "old_results_modified": False, "scope": config["scope"]})
        reference_hashes = {}
        for entry in config["plans"]:
            reference_hashes.update(load(Path(entry["qa_plan"]))["reference_files"])
        assert_hashes(reference_hashes)
        assert_hashes({**lock["watched_inputs"], **lock["implementations"], **lock["snapshots"]})
        save(control/"frozen_manifest.json", {"all_47_compatible": passed, "completed": len(results),
            "total": 47, "artifacts": execution_artifacts(control, results),
            "old_reference_hashes": reference_hashes, "old_results_modified": False})
        status(control, "completed_all_47_compatible" if passed else "blocked_compatible_no_cost_reassignment",
            completed=len(results), total=47)
        if not passed:
            raise RuntimeError("At least one new result differs; no partial mean can be assigned to old quality")
    return results


def wait_queue(control: Path) -> None:
    from tools.wait_sketchfab_baseline_performance import CoordinatorMutex

    with CoordinatorMutex(control):
        try:
            while not barriers_ready():
                status(control, "waiting_for_existing_experiments", poll_seconds=30)
                time.sleep(30)
            if (control/"summary.json").is_file():
                raise FileExistsError("A full cohort result already exists; it must not be overwritten")
            pilot_path = control/"pilot_results.json"
            if pilot_path.is_file():
                proof = load(pilot_path)
                if (proof.get("both_compatible") is not True
                        or proof.get("configuration_sha256") != digest(control/"configuration.json")):
                    raise ValueError("Existing incompatible pilot must not be tuned or silently replayed")
            else:
                run_cohort(control, pilot=True)
            run_cohort(control, pilot=False)
        except Exception as error:
            state = load(control/"status.json").get("state")
            if state not in ("blocked_compatible_no_cost_reassignment", "completed_all_47_compatible"):
                status(control, "stopped_requires_attention", error=f"{type(error).__name__}: {error}")
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "wait", "pilot", "run", "algorithm", "verify"))
    parser.add_argument("--control", type=Path, default=ROOT/"build/experiments/guarded47c")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    control = args.control.resolve()
    if args.command == "prepare":
        prepare(control)
    elif args.command == "algorithm":
        algorithm(control, args.plan.resolve(), args.worker.resolve())
    elif args.command == "verify":
        entry = next(row for row in load(control/"configuration.json")["plans"]
            if Path(row["plan"]).resolve() == args.plan.resolve())
        verify(control, entry, args.worker.resolve(), args.result.resolve())
    elif args.command == "wait":
        wait_queue(control)
    else:
        run_cohort(control, pilot=args.command == "pilot")


if __name__ == "__main__":
    main()


