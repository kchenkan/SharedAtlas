"""Exact accelerated replay of the frozen Sketchfab standalone search.

Only original own integer-oracle commands and raw inputs enter preparation.
The new size experiment has neither competitor initialization nor own-A SAE or
FLIP gates.  Old compact experiments, fitted proposals and pixels are not read.
Each asset is a fresh measured construction followed by separate common quality
reporting. Existing BoxCutter experiments and their implementations are untouched.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback
from typing import Any

import numpy as np

from sharedatlas.content_adaptive_density import (
    ChartDensityOption, assemble_density_document, unique_chart_geometry,
)
from sharedatlas.packing_aware_carving_accelerated import packing_aware_carve_frontier
from sharedatlas.paper_l2_stretch import l2_stretch, load_obj_face_uvs
from sharedatlas.paper_surface_metrics import (
    bake_layout_texture, evaluate_surface_metrics, prepare_surface_reference, save_rgb8,
)
from sharedatlas.standalone_perf_measurement_external import ExternalPerformanceSession
from sharedatlas.stored_texture import geometry_sha256, stored_texture_descriptor
from sharedatlas.texture_reconstruction import fit_rgb8_texture
from tools.replay_standalone_performance_sources import prepare_fitting_reference, validated_native_command


REPOSITORY = Path(__file__).resolve().parents[2]
MODULE = "tools.run_sketchfab_standalone_cohort_accelerated"
OWN_METHODS = ("sharedatlas_standalone_integer", "sharedatlas_standalone_integer_free")
IMPLEMENTATIONS = (
    "python/tools/run_sketchfab_standalone_cohort_accelerated.py",
    "python/tools/run_sketchfab_standalone_cohort.py",
    "python/sharedatlas/packing_aware_carving_accelerated.py",
    "python/tools/replay_standalone_performance_sources.py",
    "python/sharedatlas/standalone_perf_measurement_external.py",
    "python/sharedatlas/standalone_perf_measurement.py",
    "python/sharedatlas/content_adaptive_density.py",
    "python/sharedatlas/chart_phase_refinement.py",
    "python/sharedatlas/microchart_shelf_repack.py",
    "python/sharedatlas/packing_aware_carving.py",
    "python/sharedatlas/paper_l2_stretch.py",
    "python/sharedatlas/paper_surface_metrics.py",
    "python/sharedatlas/texture_reconstruction.py",
    "python/sharedatlas/stored_texture.py",
    "python/sharedatlas/stored_texture_retile.py",
    "python/sharedatlas/render_textured_model.py",
    "build_fill/sharedatlas_eval.exe",
)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def save_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def pid_alive(pid: int) -> bool:
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.OpenProcess.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
        kernel.GetExitCodeProcess.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32))
        kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
        handle = kernel.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        try:
            code = ctypes.c_uint32()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                raise OSError("Cannot safely establish whether previous coordinator is alive")
            return code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False


def assert_hashes(values: dict[str, str]) -> None:
    for name, expected in values.items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Frozen input or implementation changed: {name}")


def checked_config(config: dict) -> None:
    if (config["version"] != "sketchfab-independent-uniform-cpu-exact-accelerated-v1"
            or config["acceleration"] != {"algorithm": "greedy-row-minimum-exact-v1",
                "progress_piece_interval": 32, "progress_min_interval_seconds": 2.0,
                "search_budget_unchanged": True, "full_correlation_unchanged": True}):
        raise ValueError("Only the declared equivalent greedy accelerator is allowed")
    if (config["external_baseline_inputs"] != [] or config["own_anchor_quality_constraints"]
            or config["repeat_or_merge_operations"] or config["workers"] != 2
            or config["blas_threads_per_worker"] != 2
            or config["sample_interval_seconds"] != .1
            or config["maximum_l2"] != 1.55 or config["maximum_linf"] != 3.
            or config["source_density_cap"] != 1.
            or config["sae_hard_limit"] is not None or config["flip_hard_limit"] is not None):
        raise ValueError("The independent geometry-constrained 2-worker protocol must not change")
    if (config["solver"]["maximum_iterations"] != 48 or config["solver"]["samples_per_axis"] != 2
            or config["solver"]["quantization_passes"] != 2
            or config["solver"]["training_samples"] != 1500000
            or config["solver"]["training_seed"] != 20261029
            or config["solver"]["training_domain"] != "quadrature"
            or config["solver"]["generic_view_weight"] != 0):
        raise ValueError("Uniform predeclared CPU solver parameters are required")
    if (config["density_target_stretch"] != 1.5 or config["density_grid"] != 64
            or config["density_extra_intervals"] != [0, 2] or config["density_phase"] != [0., 0.]
            or config["maximum_source_geometries"] != 2 or config["maximum_dimension"] != 2048
            or config["gutter_px"] != 4
            or config["packing"] != {"tile_sizes_px": [128, 256], "maximum_orders": 8,
                "maximum_candidates": 2, "maximum_carved_pieces": 1024, "allow_quarter_turns": True,
                "placement_beam_width": 1, "placement_branching": 2, "packing_workers": 2}
            or config["evaluation"] != {"sae_samples": 200000, "render_size": 512,
                "pixels_per_degree": 67., "padding": 2}):
        raise ValueError("Uniform proposal, packing, density and reporting budgets must remain declared")


def prepare(config_path: Path) -> Path:
    config_path = config_path.resolve()
    config = load(config_path)
    checked_config(config)
    root = (REPOSITORY / config["output_root"]).resolve()
    if root != (REPOSITORY / "build/experiments/s25a").resolve() or root.exists():
        raise FileExistsError("Use the fresh short s25a root; preserve all previous experiments")
    fixed_path = (REPOSITORY / config["fixed_input"]).resolve()
    definition_path = (REPOSITORY / config["cohort_definition"]).resolve()
    fixed, definition = load(fixed_path), load(definition_path)
    expected = sorted(next(dataset["source_valid_assets"] for dataset in definition["datasets"]
                           if dataset["id"] == config["dataset_id"]))
    observed = [asset["id"] for asset in fixed["assets"] if asset.get("input_validity", {}).get("valid") is True]
    if len(expected) != 25 or sorted(observed) != expected or len(set(observed)) != 25:
        raise ValueError("The entire previously declared valid 25-input cohort is required")
    if fixed.get("experiment", {}).get("standalone_no_external_oracles") is not True:
        raise ValueError("Own integer inputs must be declared independent")
    root.mkdir(parents=True, exist_ok=False)
    for name in ("p", "w", "q", "logs", "pilot", "snapshot"):
        (root / name).mkdir(exist_ok=False)
    watched = {str(path): digest(path) for path in (config_path, fixed_path, definition_path)}
    plans = []
    for index, asset_id in enumerate(expected):
        asset = next(asset for asset in fixed["assets"] if asset["id"] == asset_id)
        mesh, texture = Path(asset["mesh"]).resolve(), Path(asset["common_input"]["source_texture"]).resolve()
        if (digest(mesh) != asset["common_input"]["source_obj_sha256"]
                or digest(texture) != asset["common_input"]["source_texture_sha256"]):
            raise ValueError("Original input bytes changed")
        watched.update({str(path): digest(path) for path in (mesh, texture)})
        anchors = []
        for method_id in OWN_METHODS:
            rows = [row for row in asset["methods"] if row["id"] == method_id]
            if len(rows) != 1 or rows[0].get("status") != "ok":
                raise ValueError("Each input requires exactly the two original valid integer proposals")
            provenance_path = Path(rows[0]["provenance"]).resolve()
            provenance = load(provenance_path)
            command = validated_native_command(provenance)
            if (provenance.get("repeat_manifest_sha256", "missing") is not None
                    or any(flag in command for flag in ("--repeat-manifest", "--reuse", "--merge"))
                    or Path(command[command.index("--mesh") + 1]).resolve() != mesh
                    or provenance["mesh_sha256"] != digest(mesh)
                    or int(command[command.index("--resolution") + 1]) != int(asset["input_resolution"])):
                raise ValueError("Own proposals must use original unique geometry and true input budget")
            if provenance["implementations"]["sharedatlas_eval"] != digest(REPOSITORY / "build_fill/sharedatlas_eval.exe"):
                raise ValueError("The native implementation differs from the original own proposal recipe")
            watched[str(provenance_path)] = digest(provenance_path)
            anchors.append({"method_id": method_id, "command": command,
                            "provenance": str(provenance_path), "provenance_sha256": digest(provenance_path)})
        plan = {"asset_id": asset_id, "index": index, "mesh": str(mesh), "mesh_sha256": digest(mesh),
                "source_texture": str(texture), "source_texture_sha256": digest(texture),
                "input_resolution": int(asset["input_resolution"]),
                "input_texture_texels": int(asset["input_texture_texels"]), "anchors": anchors,
                "configuration": str(root / "configuration.json"), "external_baseline_inputs": [],
                "old_compact_or_quality_metrics_read_for_selection": False}
        path = root / "p" / f"{index:02d}.json"
        save_new(path, plan)
        watched[str(path)] = digest(path)
        plans.append({"asset_id": asset_id, "index": index, "plan": str(path)})
    config.update(asset_ids=expected, plans=plans,
        performance_scope="raw own layouts, uniform CPU density proposal generation and fits, full declared packing and validity; common final quality reporting excluded",
        source_sampling_reference="prepared square-embedded original UVs times input_resolution; original input_texture_texels remains storage denominator")
    save_new(root / "configuration.json", config)
    watched[str(root / "configuration.json")] = digest(root / "configuration.json")
    implementations, snapshots = {}, {}
    for index, relative in enumerate(IMPLEMENTATIONS):
        source = REPOSITORY / relative
        target = root / "snapshot" / f"{index:02d}_{source.name}"
        shutil.copy2(source, target)
        implementations[str(source)] = digest(source)
        snapshots[str(target)] = digest(target)
    save_new(root / "lock.json", {"watched_inputs": watched, "implementations": implementations,
                                 "snapshots": snapshots, "asset_ids": expected})
    save_new(root / "progress.json", {"state": "prepared", "completed": 0, "total": 25})
    return root


def source_jacobian_singular_values(input_faces: list, document: dict, resolution: int) -> np.ndarray:
    """Actual pixel-space forward Jacobians, with prepared UV embedding intact."""
    original = np.asarray(input_faces, dtype=np.float64) * resolution
    entries = sorted(document["faces"], key=lambda face: int(face["face"]))
    if [int(face["face"]) for face in entries] != list(range(len(input_faces))):
        raise ValueError("Exactly one packed triangle per original physical face is required")
    pixels = np.asarray([face["uv"] for face in entries], dtype=np.float64)
    pixels *= np.asarray((document["atlas_width"], document["atlas_height"]))
    source_edges = np.stack((original[:, 1] - original[:, 0], original[:, 2] - original[:, 0]), axis=2)
    packed_edges = np.stack((pixels[:, 1] - pixels[:, 0], pixels[:, 2] - pixels[:, 0]), axis=2)
    if not np.all(np.isfinite(packed_edges)) or np.any(np.abs(np.linalg.det(source_edges)) <= 1e-14):
        raise ValueError("Nonfinite or degenerate UV parameterization")
    return np.linalg.svd(packed_edges @ np.linalg.inv(source_edges), compute_uv=False)


def density_assignments(input_faces: list, document: dict, resolution: int, config: dict) -> list[tuple[str, list, list]]:
    _, groups = unique_chart_geometry(document)
    singular = source_jacobian_singular_values(input_faces, document, resolution)
    result = []
    for extra in config["density_extra_intervals"]:
        choices = []
        for group in groups:
            minimum = float(np.min(singular[group, 1]))
            maximum = float(np.max(singular[group, 0]))
            lower = 1. / (config["density_target_stretch"] * minimum)
            cap = min(1., config["source_density_cap"] / maximum)
            factor = min(cap, (math.ceil(lower * config["density_grid"]) + extra) / config["density_grid"])
            if factor <= 0 or lower > cap + 1e-8:
                raise ValueError("Own layout cannot satisfy the predeclared density and stretch frontier")
            choices.append(ChartDensityOption(factor, *config["density_phase"], 0, 0, 0, 0, 1))
        result.append((f"g{extra:02d}", groups, choices))
    return result


def container_widths(resolution: int) -> list[int]:
    return sorted({max(4, min(2048, math.ceil(resolution * ratio / 4) * 4))
                   for ratio in (.5, .75, 1, 1.25, 1.5, 2)})


def own_widths(document: dict, covered: int) -> list[int]:
    roots = math.sqrt(covered), math.sqrt(document["atlas_width"] * document["atlas_height"])
    widths = {int(document["atlas_width"]), int(document["atlas_height"])}
    widths.update(max(1, math.ceil(value * ratio / 4) * 4)
                  for value in roots for ratio in (.75, 1, 1.25, 1.5, 2))
    return sorted(width for width in widths if width <= 2048)


def native_anchor(anchor: dict, output: Path, perf: Any) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    command = list(anchor["command"])
    command[0] = str(REPOSITORY / "build_fill/sharedatlas_eval.exe")
    for flag, name in (("--output", "metrics.json"), ("--uv-output", "uv.json"), ("--diagnostic-output", "validity.json")):
        command[command.index(flag) + 1] = str(output / name)
    result = perf.run_native(command, cwd=REPOSITORY, capture_output=True, text=True,
        encoding="utf-8", errors="replace", check=False, label=anchor["method_id"])
    save_new(output / "native_process.json", {"command": command, "exit_code": result.returncode,
                                              "stdout": result.stdout, "stderr": result.stderr})
    if result.returncode or load(output / "validity.json").get("valid") is not True:
        raise ValueError("Raw-input own native proposal is invalid")
    return load(output / "uv.json")


def qualify_geometry(document: dict, directory: Path, plan: dict, config: dict, input_faces: list, perf: Any,
                     candidate_id: str) -> dict:
    directory.mkdir(parents=True, exist_ok=False)
    uv, validity = directory / "uv.json", directory / "validity.json"
    save_new(uv, document)
    completed = perf.run_native([str(REPOSITORY / "build_fill/sharedatlas_eval.exe"), "--mesh", plan["mesh"],
        "--gutter", str(config["gutter_px"]), "--validate-packed-uv", str(uv), "--diagnostic-output", str(validity)],
        cwd=REPOSITORY, capture_output=True, text=True, encoding="utf-8", errors="replace",
        check=False, label=f"validate_{candidate_id}")
    record = {"asset_id": plan["asset_id"], "id": candidate_id, "status": "execution_failed",
        "uv_path": str(uv), "geometry_sha256": geometry_sha256(document),
        "atlas_width": int(document["atlas_width"]), "atlas_height": int(document["atlas_height"]),
        "texture_texels": int(document["atlas_width"]) * int(document["atlas_height"]),
        "validator_exit_code": completed.returncode, "validity_path": str(validity)}
    if completed.returncode not in (0, 2) or not validity.is_file():
        record["error"] = completed.stderr or completed.stdout
    elif load(validity).get("valid") is not True:
        record["status"] = "geometry_rejected"
    else:
        certificate = load(validity)
        paper = l2_stretch(input_faces, document, plan["input_resolution"])
        singular = source_jacobian_singular_values(input_faces, document, plan["input_resolution"])
        covered = int(certificate["unique_covered_pixels"])
        record.update(l2_stretch=float(paper["l2_stretch"]), linf_stretch=float(paper["linf_stretch"]),
            maximum_forward_source_scale=float(np.max(singular)), unique_covered_pixels=covered,
            occupancy=covered / record["texture_texels"], texture_texel_ratio=record["texture_texels"] / plan["input_texture_texels"],
            canonical_charts=len({face["chart"] for face in document["faces"]}),
            minimum_gutter_px=certificate["minimum_gutter_px"])
        tolerance = config["stretch_tolerance"]
        record["status"] = "ok" if (record["l2_stretch"] <= config["maximum_l2"] + tolerance
            and record["linf_stretch"] <= config["maximum_linf"] + tolerance
            and record["maximum_forward_source_scale"] <= config["source_density_cap"] + 1e-7) else "stretch_or_density_rejected"
        save_new(directory / "paper_metrics.json", paper)
    save_new(directory / "record.json", record)
    return record


def choose_source_geometries(records: list[dict], maximum: int) -> list[dict]:
    unique = {}
    for record in sorted((record for record in records if record["status"] == "ok"), key=lambda row: (
            row["unique_covered_pixels"], row["texture_texels"], row["id"], row["geometry_sha256"])):
        unique.setdefault(record["geometry_sha256"], record)
    return list(unique.values())[:maximum]


def quality_result(plan: dict, document: dict, uv_path: Path, output: Path, config: dict, reference: Any = None) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    metrics = evaluate_surface_metrics(Path(plan["mesh"]), uv_path,
        input_resolution=plan["input_resolution"], input_texture_texels=plan["input_texture_texels"],
        source_texture_path=Path(plan["source_texture"]), repeat_manifest_path=None,
        atlas_output=output / "atlas.png", reference_render_output=output / "reference.png",
        test_render_output=output / "test.png", flip_output=output / "flip.png",
        reference_cache=reference, **config["evaluation"])
    if not all(math.isfinite(float(value)) for value in (metrics["sae"]["sae_rgb255"], metrics["flip"]["mean"])):
        raise ValueError("Actual RGB8 quality metrics must be finite")
    save_new(output / "quality_metrics.json", metrics)
    return {"sae_rgb255": float(metrics["sae"]["sae_rgb255"]), "flip_mean": float(metrics["flip"]["mean"]),
            "atlas_path": str(output / "atlas.png"), "quality_metrics_path": str(output / "quality_metrics.json")}


def output_tie_key(record: dict) -> tuple:
    return record.get("sae_rgb255", 0.), record.get("flip_mean", 0.), record["id"]


def publishable_peak(report: dict) -> float | None:
    if report.get("measurement_complete") is not True or not report.get("processes"):
        return None
    values = [report["sampled_tree_peak_working_set_mib"]]
    values.extend(item["native_peak_working_set_mib"] for item in report["processes"])
    return max(values) if all(value is not None and value > 0 and math.isfinite(value) for value in values) else None


class PackingProgress:
    """Publish bounded, synchronous progress without changing search order."""

    def __init__(self, output: Path, asset_id: str, source_index: int,
                 minimum_interval: float = 2.) -> None:
        self.output = output
        self.asset_id = asset_id
        self.source_index = source_index
        self.minimum_interval = minimum_interval
        self.lock = threading.Lock()
        self.last_write = -math.inf
        self.sequence = 0
        self.orders: dict[str, dict] = {}

    def __call__(self, event: dict) -> None:
        with self.lock:
            self.sequence += 1
            now = time.monotonic()
            order_fields = ("tile_size_px", "container_width", "order_index")
            if (event.get("event") in {"order_start", "piece_start", "order_done"}
                    and all(key in event for key in order_fields)):
                key = ":".join(str(event[field]) for field in order_fields)
                previous = self.orders.get(key, {})
                self.orders[key] = {**previous, **event}
            final = event.get("event") == "frontier_done"
            if not final and now - self.last_write < self.minimum_interval:
                return
            self.last_write = now
            state = {"asset_id": self.asset_id, "source_index": self.source_index,
                "updated_unix_seconds": time.time(), "event_count": self.sequence,
                "last_event": event, "attempts_started": len(self.orders),
                "attempts_completed": sum(item.get("event") == "order_done"
                                          for item in self.orders.values()),
                "orders": self.orders,
                "search_budget_unchanged": True}
            atomic_json(self.output / "packing_progress.json", state)
            atomic_json(self.output.parent / "packing_progress.json", state)
            print("PACKING_PROGRESS " + json.dumps({key: value for key, value in state.items()
                  if key != "orders"}, allow_nan=False), flush=True)


def algorithm(plan_path: Path, output: Path, root: Path) -> None:
    lock, config = load(root / "lock.json"), load(root / "configuration.json")
    assert_hashes({**lock["watched_inputs"], **lock["implementations"], **lock["snapshots"]})
    output.mkdir(parents=True, exist_ok=False)
    save_new(output / "algorithm_started.json", {"pid": os.getpid(), "asset_id": load(plan_path)["asset_id"]})
    records, geometry_records = [], []
    with ExternalPerformanceSession(sample_interval_s=config["sample_interval_seconds"], monitor_directory=output / "monitor") as perf:
        with perf.stage("raw_input_loading"):
            plan = load(plan_path)
            input_faces = load_obj_face_uvs(Path(plan["mesh"]))
            reference = prepare_fitting_reference(Path(plan["mesh"]), Path(plan["source_texture"]))
        for anchor_index, anchor in enumerate(plan["anchors"]):
            with perf.stage(f"raw_own_native_layout_{anchor_index:02d}"):
                document = native_anchor(anchor, output / f"a{anchor_index:02d}", perf)
            with perf.stage(f"density_geometry_proposals_{anchor_index:02d}"):
                for proposal_id, groups, choices in density_assignments(input_faces, document, plan["input_resolution"], config):
                    candidate_id = f"density_a{anchor_index:02d}_{proposal_id}"
                    directory = output / "g" / f"a{anchor_index:02d}_{proposal_id}"
                    try:
                        transformed = assemble_density_document(document, groups, choices,
                            gutter_px=config["gutter_px"], maximum_dimension=config["maximum_dimension"],
                            container_widths=container_widths(plan["input_resolution"]), source_uv_sha256=digest(output / f"a{anchor_index:02d}" / "uv.json"))
                        geometry_records.append(qualify_geometry(transformed, directory, plan, config, input_faces, perf, candidate_id))
                    except (ValueError, RuntimeError) as error:
                        if directory.exists():
                            raise
                        directory.mkdir(parents=True, exist_ok=False)
                        record = {"id": candidate_id, "asset_id": plan["asset_id"], "status": "proposal_failed", "error": str(error)}
                        save_new(directory / "record.json", record)
                        geometry_records.append(record)
        chosen = choose_source_geometries(geometry_records, config["maximum_source_geometries"])
        save_new(output / "geometry_selection.json", {"candidates": geometry_records, "selected": chosen,
            "selection_uses_quality_metrics": False, "external_baseline_inputs": []})
        for source_index, geometry in enumerate(chosen):
            directory = output / f"s{source_index:02d}"
            directory.mkdir(exist_ok=False)
            with perf.stage(f"uniform_cpu_rgb8_fit_{source_index:02d}"):
                document = copy.deepcopy(load(Path(geometry["uv_path"])))
                entries = sorted(document["faces"], key=lambda face: int(face["face"]))
                pixels, statistics = fit_rgb8_texture(reference, np.asarray([face["uv"] for face in entries]),
                    document["atlas_width"], document["atlas_height"], **config["solver"])
                save_rgb8(directory / "source.png", pixels)
                document["stored_texture"] = stored_texture_descriptor(directory / "source.png", document)
                document["texture_reconstruction_optimization"] = {**statistics, "external_baseline_inputs": [],
                    "uniform_configuration": str(root / "configuration.json"), "old_pixels_used": False}
                source = qualify_geometry(document, directory / "input", plan, config, input_faces, perf, f"independent_source_{source_index:02d}")
                records.append(source)
            if source["status"] != "ok":
                continue
            with perf.stage(f"full_packing_frontier_{source_index:02d}"):
                progress = PackingProgress(directory, plan["asset_id"], source_index,
                    config["acceleration"]["progress_min_interval_seconds"])
                frontier = packing_aware_carve_frontier(document, maximum_texels=source["texture_texels"] - 1,
                    maximum_dimension=config["maximum_dimension"], gutter_px=config["gutter_px"],
                    container_widths=own_widths(document, source["unique_covered_pixels"]),
                    progress=progress,
                    progress_piece_interval=config["acceleration"]["progress_piece_interval"],
                    stop_after_first_feasible=False, **config["packing"])
                save_new(directory / "packing_outcome.json", {"candidate_count": len(frontier),
                    "candidates": [{"texels": item.output_texels, "pieces": item.carved_chart_count,
                        "tile_size": item.tile_size_px, "order_index": item.order_index} for item in frontier]})
            for rank, candidate in enumerate(frontier):
                with perf.stage(f"packed_geometric_certification_{source_index:02d}_{rank:02d}"):
                    record = qualify_geometry(candidate.document, directory / f"c{rank:02d}", plan, config, input_faces, perf,
                        f"independent_carved_{source_index:02d}_{rank:02d}")
                    records.append(record)
            print(f"source {source_index}: {source['texture_texels']} texels; {len(frontier)} packing candidates", flush=True)
        with perf.stage("minimum_actual_texels_selection"):
            admitted = [record for record in records if record["status"] == "ok"]
            selected = None
            if admitted:
                minimum = min(record["texture_texels"] for record in admitted)
                tied = [record for record in admitted if record["texture_texels"] == minimum]
                if len(tied) > 1:
                    tie_reference = prepare_surface_reference(Path(plan["mesh"]), None,
                        config["evaluation"]["sae_samples"], config["evaluation"]["render_size"], Path(plan["source_texture"]))
                    for index, record in enumerate(tied):
                        record.update(quality_result(plan, load(Path(record["uv_path"])), Path(record["uv_path"]),
                            output / "ties" / f"{index:02d}", config, tie_reference))
                selected = min(tied, key=output_tie_key)
                selected_document = load(Path(selected["uv_path"]))
                pixels, reconstruction = bake_layout_texture(reference, np.asarray([face["uv"] for face in selected_document["faces"]]),
                    selected["atlas_width"], selected["atlas_height"], config["evaluation"]["padding"], selected_document)
                save_rgb8(output / "selected.png", pixels)
                save_new(output / "selection.json", {"selected": selected, "candidates": records,
                    "texture_construction": reconstruction, "texture_path": str(output / "selected.png"),
                    "quality_tie_count": len(tied), "external_baseline_inputs": []})
            else:
                save_new(output / "selection.json", {"selected": None, "candidates": records,
                    "status": "no_feasible_output", "external_baseline_inputs": []})
    report = perf.report()
    report.update(asset_id=plan["asset_id"], peak_memory_mb=publishable_peak(report),
        selected_id=selected["id"] if selected else None, protocol_scope=config["performance_scope"],
        memory_unit="MiB", common_final_quality_reporting_inside_algorithm=False,
        old_candidate_or_RGB8_pixels_used_for_construction=False, external_baseline_inputs=[])
    save_new(output / "performance.json", report)
    assert_hashes({**lock["watched_inputs"], **lock["implementations"], **lock["snapshots"]})
    save_new(output / "frozen_manifest.json", {"asset_id": plan["asset_id"], "selected": selected,
        "artifacts": {str(path.resolve()): digest(path) for path in output.rglob("*") if path.is_file()},
        "external_baselines_read": False, "own_anchor_quality_constraints": False})
    print(f"FROZEN {plan['asset_id']}: {selected['texture_texels'] if selected else 'no feasible output'}; performance {report['measurement_complete']}", flush=True)


def evaluate(plan_path: Path, worker: Path, output: Path, root: Path) -> dict:
    plan, config, manifest = load(plan_path), load(root / "configuration.json"), load(worker / "frozen_manifest.json")
    assert_hashes(manifest["artifacts"])
    selected, performance = manifest["selected"], load(worker / "performance.json")
    result = {"asset_id": plan["asset_id"], "state": "no_feasible_output" if selected is None else "completed",
        "selected": selected, "runtime_seconds": performance["runtime_seconds"], "peak_memory_mb": performance["peak_memory_mb"],
        "measurement_complete": performance["measurement_complete"], "external_baselines_read": False}
    if selected:
        metrics = quality_result(plan, load(Path(selected["uv_path"])), Path(selected["uv_path"]),
            output.with_suffix(""), config)
        from PIL import Image
        with Image.open(worker / "selected.png") as original, Image.open(metrics["atlas_path"]) as reported:
            if original.mode != "RGB" or reported.mode != "RGB" or not np.array_equal(np.asarray(original), np.asarray(reported)):
                raise ValueError("Reported quality atlas differs from actual frozen RGB8 output")
        result["selected"] = {**selected, **metrics, "runtime_seconds": result["runtime_seconds"],
                              "peak_memory_mb": result["peak_memory_mb"]}
        result["actual_selected_RGB8_exact"] = True
    if result["measurement_complete"] is not True or result["peak_memory_mb"] is None:
        result["state"] = "measurement_incomplete"
    save_new(output, result)
    return result


def run_one(root: Path, entry: dict, *, pilot: bool = False) -> dict:
    config = load(root / "configuration.json")
    prefix = f"pilot_{entry['index']:02d}" if pilot else f"{entry['index']:02d}"
    worker = root / ("pilot" if pilot else "w") / f"{entry['index']:02d}"
    result_path = root / "q" / f"{prefix}.json"
    execution_path = root / "q" / f"{prefix}_execution.json"
    if execution_path.exists():
        return load(execution_path)
    environment = dict(os.environ, PYTHONPATH=str(REPOSITORY / "python"), PYTHONUNBUFFERED="1")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[name] = str(config["blas_threads_per_worker"])
    common = [sys.executable, "-B", "-m", MODULE]
    commands = [[*common, "algorithm", "--root", str(root), "--plan", entry["plan"], "--worker", str(worker)],
                [*common, "evaluate", "--root", str(root), "--plan", entry["plan"], "--worker", str(worker), "--result", str(result_path)]]
    result = {"asset_id": entry["asset_id"], "index": entry["index"], "state": "execution_failed", "worker": str(worker)}
    try:
        with (root / "logs" / f"{prefix}.log").open("a", encoding="utf-8") as stream:
            for index, command in enumerate(commands):
                if (index == 0 and (worker / "frozen_manifest.json").is_file()) or (index == 1 and result_path.is_file()):
                    continue
                completed = subprocess.run(command, cwd=REPOSITORY, env=environment, stdout=stream, stderr=subprocess.STDOUT)
                if completed.returncode:
                    raise RuntimeError(f"Fresh {command[4]} process failed {completed.returncode}; see {prefix}.log")
        evidence = load(result_path)
        result.update(state=evidence["state"], verification=evidence)
    except Exception as error:
        result.update(error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    save_new(execution_path, result)
    print(f"{entry['asset_id']}: {result['state']}", flush=True)
    return result


def aggregate(root: Path, results: list[dict]) -> dict:
    config, lock = load(root / "configuration.json"), load(root / "lock.json")
    all_complete = all(result["state"] == "completed" for result in results)
    summary = {"asset_ids": config["asset_ids"], "all_complete": all_complete, "assets": results,
        "tested_count": len(results), "valid_output_count": sum(result["state"] == "completed" for result in results),
        "means": None, "external_baselines_read": False, "own_anchor_quality_constraints": False,
        "performance_scope": config["performance_scope"], "memory_unit": "MiB"}
    if all_complete:
        keys = ("l2_stretch", "linf_stretch", "texture_texel_ratio", "texture_texels", "sae_rgb255", "flip_mean",
                "occupancy", "runtime_seconds", "peak_memory_mb", "atlas_width", "atlas_height", "canonical_charts")
        summary["means"] = {key: sum(result["verification"]["selected"][key] for result in results) / len(results) for key in keys}
    assert_hashes({**lock["watched_inputs"], **lock["implementations"], **lock["snapshots"]})
    save_new(root / "summary.json", summary)
    artifacts = {str(path): digest(path) for path in (root / "configuration.json", root / "lock.json", root / "summary.json")}
    for result in results:
        worker = Path(result["worker"])
        if (worker / "frozen_manifest.json").is_file():
            frozen = load(worker / "frozen_manifest.json")
            assert_hashes(frozen["artifacts"])
            artifacts.update(frozen["artifacts"])
            artifacts[str(worker / "frozen_manifest.json")] = digest(worker / "frozen_manifest.json")
        prefix = f"{result['index']:02d}"
        for path in (root / "q").glob(f"{prefix}*"):
            if path.is_file():
                artifacts[str(path)] = digest(path)
            elif path.is_dir():
                artifacts.update({str(item): digest(item) for item in path.rglob("*") if item.is_file()})
    save_new(root / "frozen_manifest.json", {"asset_ids": config["asset_ids"], "artifacts": artifacts,
        "all_complete": all_complete, "external_baselines_read": False, "own_anchor_quality_constraints": False})
    return summary


def run(root: Path, *, pilot_asset: str | None = None, resume: bool = False) -> None:
    config, lock = load(root / "configuration.json"), load(root / "lock.json")
    assert_hashes({**lock["watched_inputs"], **lock["implementations"], **lock["snapshots"]})
    if (root / "frozen_manifest.json").exists():
        raise FileExistsError("Cohort already frozen; never rerun or overwrite")
    if pilot_asset:
        entry = next(entry for entry in config["plans"] if entry["asset_id"] == pilot_asset)
        result = run_one(root, entry, pilot=True)
        if result["state"] != "completed":
            raise RuntimeError(f"Pilot failed; preserve its output: {result}")
        return
    pilot = load(root / "q" / "pilot_00_execution.json")
    if pilot["asset_id"] != "abra" or pilot["state"] != "completed":
        raise ValueError("The lexicographically first small-budget pilot must pass before all25")
    started = root / "coordinator_started.json"
    if started.exists():
        if not resume or pid_alive(load(started)["pid"]):
            raise ValueError("Previous coordinator exists or is alive; only explicit nonconcurrent resume is allowed")
        for worker in (root / "w").iterdir():
            marker = worker / "algorithm_started.json"
            if marker.is_file() and not (worker / "frozen_manifest.json").exists() and pid_alive(load(marker)["pid"]):
                raise ValueError("A previous unfrozen worker is still active; do not overlap or relabel it")
        sequence = len(list(root.glob("resume_started_*.json"))) + 1
        save_new(root / f"resume_started_{sequence:02d}.json", {"pid": os.getpid(), "workers": 2,
            "command": sys.argv, "preserve_terminal_results": True})
    else:
        save_new(started, {"pid": os.getpid(), "workers": 2, "command": sys.argv})
    states = {entry["asset_id"]: "pending" for entry in config["plans"]}
    mutex = threading.Lock()

    def work(entry):
        with mutex:
            states[entry["asset_id"]] = "running"
            atomic_json(root / "progress.json", {"state": "running", "assets": states,
                "completed": sum(value not in ("pending", "running") for value in states.values()), "total": 25})
        result = run_one(root, entry)
        with mutex:
            states[entry["asset_id"]] = result["state"]
            atomic_json(root / "progress.json", {"state": "running", "assets": states,
                "completed": sum(value not in ("pending", "running") for value in states.values()), "total": 25})
        return result

    results = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(work, entry): entry["asset_id"] for entry in config["plans"]}
        for future in as_completed(futures):
            results[futures[future]] = future.result()
    summary = aggregate(root, [results[asset_id] for asset_id in config["asset_ids"]])
    atomic_json(root / "progress.json", {"state": "completed_and_frozen" if summary["all_complete"] else "terminal_with_failures",
        "assets": states, "completed": 25, "total": 25, "summary": str(root / "summary.json")})
    print(f"COMPLETE {summary['all_complete']}: {root / 'summary.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "pilot", "run", "algorithm", "evaluate"))
    parser.add_argument("--root", type=Path, default=REPOSITORY / "build/experiments/s25a")
    parser.add_argument("--config", type=Path, default=REPOSITORY / "configs/sketchfab_standalone25_accelerated_v1.json")
    parser.add_argument("--asset", default="abra")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "prepare":
        print(prepare(args.config), flush=True)
    elif args.command in ("pilot", "run"):
        run(root, pilot_asset=args.asset if args.command == "pilot" else None, resume=args.resume)
    elif args.command == "algorithm":
        algorithm(args.plan.resolve(), args.worker.resolve(), root)
    else:
        evaluate(args.plan.resolve(), args.worker.resolve(), args.result.resolve(), root)


if __name__ == "__main__":
    main()


