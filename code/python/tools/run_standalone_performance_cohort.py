"""Measure frozen-proposal standalone execution, never historical exploration.

Prepare source recipes and implementation hashes, then run each algorithm in a
fresh process. Raw own-layout construction and the two CPU RGB8 fits are inside
the measured process. Formal SAE/FLIP and old-pixel equality checks are not.
No old result, old implementation, source_pilot, or publication file is changed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import traceback
from typing import Any

import numpy as np
from PIL import Image

from sharedatlas.packing_aware_carving import packing_aware_carve_frontier
from sharedatlas.paper_l2_stretch import l2_stretch, load_obj_face_uvs
from sharedatlas.paper_surface_metrics import bake_layout_texture, save_rgb8
from sharedatlas.standalone_perf_measurement import PerformanceSession
from sharedatlas.stored_texture import geometry_sha256
from tools.replay_standalone_performance_sources import (
    discover_source_recipes, prepare_fitting_reference, rebuild_own_anchor, replay_source, verify_replay,
)


REPOSITORY = Path(__file__).resolve().parents[2]
IMPLEMENTATIONS = (
    "python/tools/run_standalone_performance_cohort.py",
    "python/tools/replay_standalone_performance_sources.py",
    "python/sharedatlas/standalone_perf_measurement.py",
    "python/sharedatlas/packing_aware_carving.py",
    "python/sharedatlas/paper_surface_metrics.py",
    "python/sharedatlas/paper_l2_stretch.py",
    "python/sharedatlas/texture_reconstruction.py",
    "python/sharedatlas/stored_texture.py",
    "python/sharedatlas/stored_texture_retile.py",
    "python/sharedatlas/content_adaptive_density.py",
    "python/sharedatlas/chart_phase_refinement.py",
    "python/sharedatlas/microchart_shelf_repack.py",
    "python/sharedatlas/render_textured_model.py",
    "build_fill/sharedatlas_eval.exe",
)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def assert_hashes(values: dict[str, str]) -> None:
    for path, expected in values.items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Frozen input or implementation changed: {path}")


def own_widths(document: dict, covered: int) -> list[int]:
    roots = math.sqrt(covered), math.sqrt(document["atlas_width"] * document["atlas_height"])
    widths = {int(document["atlas_width"]), int(document["atlas_height"])}
    widths.update(max(1, math.ceil(value * ratio / 4) * 4)
                  for value in roots for ratio in (.75, 1, 1.25, 1.5, 2))
    return sorted(width for width in widths if width <= 2048)


def unique_min_texels(records: list[dict]) -> dict:
    candidates = [record for record in records if record.get("status") == "ok"]
    if not candidates:
        raise ValueError("No geometrically admissible output")
    minimum = min(record["texture_texels"] for record in candidates)
    winners = [record for record in candidates if record["texture_texels"] == minimum]
    if len(winners) != 1:
        raise ValueError("Actual texel tie requires quality-based selection; do not guess a winner")
    return winners[0]


def publishable_peak(performance: dict) -> float | None:
    """A sampled tree peak cannot be below any observed individual high water."""
    if performance.get("measurement_complete") is not True:
        return None
    values = [performance.get("sampled_tree_peak_working_set_mib")]
    values.extend(process.get("native_peak_working_set_mib") for process in performance.get("processes", []))
    if not performance.get("processes") or any(value is None or not math.isfinite(value) or value <= 0 for value in values):
        return None
    return max(values)


def qualify_geometry(document: dict, directory: Path, *, asset_id: str, candidate_id: str,
                     mesh: Path, executable: Path, input_faces: list, perf: Any) -> dict:
    directory.mkdir(parents=True, exist_ok=False)
    uv, validity = directory / "uv.json", directory / "validity.json"
    if any(len(str(path.resolve())) >= 240 for path in (mesh, uv, validity)):
        raise ValueError("Native input/output path exceeds the short-path limit")
    save_new(uv, document)
    completed = perf.run_native([str(executable), "--mesh", str(mesh), "--gutter", "4",
        "--validate-packed-uv", str(uv), "--diagnostic-output", str(validity)],
        cwd=REPOSITORY, capture_output=True, text=True, encoding="utf-8", errors="replace",
        check=False, label=f"validate_{candidate_id}")
    record = {"asset_id": asset_id, "id": candidate_id, "status": "execution_failed",
        "uv_path": str(uv), "validity_path": str(validity), "atlas_width": document["atlas_width"],
        "atlas_height": document["atlas_height"], "texture_texels": document["atlas_width"] * document["atlas_height"],
        "geometry_sha256": geometry_sha256(document), "validator_exit_code": completed.returncode}
    if completed.returncode not in (0, 2) or not validity.is_file():
        record["error"] = completed.stderr or completed.stdout
    else:
        certificate = load(validity)
        if certificate.get("valid") is not True:
            record["status"] = "geometry_rejected"
        else:
            paper = l2_stretch(input_faces, document, 1024)
            save_new(directory / "paper_metrics.json", paper)
            covered = int(certificate["unique_covered_pixels"])
            record.update(l2_stretch=float(paper["l2_stretch"]), linf_stretch=float(paper["linf_stretch"]),
                unique_covered_pixels=covered, occupancy=covered / record["texture_texels"],
                texture_texel_ratio=record["texture_texels"] / 1024**2,
                minimum_gutter_px=certificate["minimum_gutter_px"],
                canonical_charts=len({face["chart"] for face in document["faces"]}))
            record["status"] = "ok" if (all(math.isfinite(record[key]) for key in ("l2_stretch", "linf_stretch"))
                and record["l2_stretch"] <= 1.55005 and record["linf_stretch"] <= 3.00005) else "stretch_rejected"
    save_new(directory / "record.json", record)
    return record


def prepare(root: Path, n22: Path) -> Path:
    """Compile only the already declared own proposal recipes, not new search."""
    root, n22 = root.resolve(), n22.resolve()
    if root != (REPOSITORY / "build/experiments/perf22").resolve():
        raise ValueError("Use the explicit new short perf22 root")
    frozen_path = n22 / "frozen_manifest.json"
    frozen = load(frozen_path)
    ids = frozen["asset_ids"]
    if len(ids) != 22 or ids != sorted(set(ids)) or frozen.get("external_baselines_read") is not False:
        raise ValueError("Exactly the frozen 22 own inputs are required")
    if (root / "configuration.json").exists():
        raise FileExistsError("Performance cohort already prepared; preserve its evidence")
    root.mkdir(parents=True, exist_ok=True)
    for directory in ("p", "w", "q", "logs", "snapshot", "pilot"):
        (root / directory).mkdir(exist_ok=False)
    watched = {str(frozen_path): digest(frozen_path)}
    implementations, snapshots = {}, {}
    for index, relative in enumerate(IMPLEMENTATIONS):
        original = REPOSITORY / relative
        implementations[str(original)] = digest(original)
        target = root / "snapshot" / f"{index:02d}_{original.name}"
        shutil.copy2(original, target)
        snapshots[str(target)] = digest(target)
    plans = []
    for index, asset_id in enumerate(ids):
        source_root = n22 / "w" / f"{index:02d}"
        old_plan = load(source_root / "plan.json")
        recipes = discover_source_recipes(source_root)
        if len(recipes) != 2 or [recipe["source_index"] for recipe in recipes] != [0, 1]:
            raise ValueError("Exactly the two frozen own CPU recipes are required")
        selected = next(asset for asset in frozen["assets"] if asset["asset_id"] == asset_id)
        mesh = Path(selected["mesh_path"])
        if digest(mesh) != selected["mesh_sha256"] or any(recipe["asset_id"] != asset_id for recipe in recipes):
            raise ValueError("Frozen proposal/input mismatch")
        watched[str(mesh)] = digest(mesh)
        watched[str(source_root / "plan.json")] = digest(source_root / "plan.json")
        plan = {"asset_id": asset_id, "index": index, "mesh": str(mesh), "mesh_sha256": digest(mesh),
            "recipes": recipes, "packing": [{key: value for key, value in entry.items() if key in (
                "source_index", "container_widths", "maximum_texels", "tile_sizes", "maximum_orders",
                "maximum_candidates", "maximum_carved_pieces", "allow_quarter_turns", "placement_beam_width", "packing_workers")}
                for entry in old_plan["source_plans"]],
            "algorithm_selection_rule": "minimum actual texels; abort on a tie rather than using old quality",
            "formal_quality_evaluation_inside_algorithm": False,
            "external_baseline_inputs": [], "historical_candidate_exploration_included": False}
        path = root / "p" / f"{index:02d}.json"
        save_new(path, plan)
        watched[str(path)] = digest(path)
        plans.append({"asset_id": asset_id, "index": index, "plan": str(path)})
    config = {"version": "standalone-frozen-proposal-performance-v1", "asset_ids": ids, "workers": 2,
        "blas_threads_per_worker": 2, "n22": str(n22), "plans": plans,
        "scope": "fresh raw own-layout construction and two frozen CPU proposals, full declared repacking and validity; not historical exploration",
        "formal_common_quality_evaluation": "outside algorithm process; equality permits reuse of frozen n22 metrics",
        "memory": "10 ms target sampled simultaneous parent-plus-descendant Windows working sets; MiB",
        "cache_scope": "fresh processes; not a cold filesystem-cache benchmark",
        "external_baseline_inputs_during_algorithm": []}
    save_new(root / "configuration.json", config)
    watched[str(root / "configuration.json")] = digest(root / "configuration.json")
    save_new(root / "lock.json", {"watched_inputs": watched, "implementations": implementations,
        "snapshots": snapshots, "asset_ids": ids})
    save_new(root / "progress.json", {"state": "prepared", "completed": 0, "total": 22})
    return root


def algorithm(plan_path: Path, output: Path, lock_path: Path) -> None:
    lock = load(lock_path)
    assert_hashes({**lock["watched_inputs"], **lock["implementations"]})
    if output.exists():
        raise FileExistsError("Fresh algorithm worker directory required")
    output.mkdir(parents=True)
    save_new(output / "plan.json", load(plan_path))
    records, sources, anchor_cache = [], [], {}
    executable = REPOSITORY / "build_fill/sharedatlas_eval.exe"
    with PerformanceSession(sample_interval_s=.01) as perf:
        with perf.stage("input_loading_and_minimal_signal_reference"):
            plan = load(plan_path)
            mesh = Path(plan["mesh"])
            if digest(mesh) != plan["mesh_sha256"] or plan["external_baseline_inputs"] != []:
                raise ValueError("Raw mesh or no-external-input declaration changed")
            input_faces = load_obj_face_uvs(mesh)
            reference = prepare_fitting_reference(mesh)
        for recipe, packing in zip(plan["recipes"], plan["packing"], strict=True):
            index = recipe["source_index"]
            anchor_key = recipe["anchor"]["expected_uv_sha256"]
            if anchor_key not in anchor_cache:
                with perf.stage(f"own_raw_layout_{len(anchor_cache):02d}"):
                    anchor_cache[anchor_key] = rebuild_own_anchor(recipe["anchor"],
                        output / f"a{len(anchor_cache):02d}", executable,
                        repository=REPOSITORY, run_native=perf.run_native)
            directory = output / f"s{index:02d}"
            with perf.stage(f"cpu_source_geometry_and_rgb8_fit_{index:02d}"):
                source = replay_source(recipe, anchor_cache[anchor_key], reference, directory / "build", verify=False)
                document = source["document"]
                sources.append({"source_index": index, "uv_path": source["uv_path"], "png_path": source["png_path"]})
            with perf.stage(f"source_geometric_certification_{index:02d}"):
                record = qualify_geometry(document, directory / "input", asset_id=plan["asset_id"],
                    candidate_id=f"independent_source_{index:02d}", mesh=mesh, executable=executable,
                    input_faces=input_faces, perf=perf)
                records.append(record)
            print(f"source {index}: {record['status']}; {record['texture_texels']} texels", flush=True)
            if record["status"] != "ok":
                continue
            widths = own_widths(document, record["unique_covered_pixels"])
            if widths != packing["container_widths"] or document["atlas_width"] * document["atlas_height"] - 1 != packing["maximum_texels"]:
                raise ValueError("Fresh own footprint changes the declared n22 search budget")
            with perf.stage(f"full_declared_packing_frontier_{index:02d}"):
                frontier = packing_aware_carve_frontier(document, maximum_texels=packing["maximum_texels"],
                    maximum_dimension=2048, gutter_px=4, tile_sizes_px=packing["tile_sizes"], container_widths=widths,
                    maximum_orders=packing["maximum_orders"], allow_quarter_turns=packing["allow_quarter_turns"],
                    packing_workers=packing["packing_workers"], stop_after_first_feasible=False,
                    maximum_carved_pieces=packing["maximum_carved_pieces"], placement_beam_width=packing["placement_beam_width"],
                    placement_branching=2, maximum_candidates=packing["maximum_candidates"])
                save_new(directory / "packing_outcome.json", {"candidate_count": len(frontier),
                    "candidates": [{"texels": candidate.output_texels, "pieces": candidate.carved_chart_count,
                        "tile_size": candidate.tile_size_px, "order_index": candidate.order_index} for candidate in frontier]})
            for rank, candidate in enumerate(frontier):
                with perf.stage(f"packed_geometric_certification_{index:02d}_{rank:02d}"):
                    record = qualify_geometry(candidate.document, directory / f"c{rank:02d}", asset_id=plan["asset_id"],
                        candidate_id=f"independent_carved_{index:02d}_{rank:02d}", mesh=mesh, executable=executable,
                        input_faces=input_faces, perf=perf)
                    records.append(record)
                print(f"packed {index}/{rank}: {record['status']}; {record['texture_texels']} texels", flush=True)
        with perf.stage("unique_minimum_texels_selection_and_output_texture"):
            selected = unique_min_texels(records)
            selected_document = load(Path(selected["uv_path"]))
            entries = selected_document["faces"]
            pixels, reconstruction = bake_layout_texture(None, np.asarray([face["uv"] for face in entries]),
                selected["atlas_width"], selected["atlas_height"], 2, selected_document)
            save_rgb8(output / "selected.png", pixels)
            save_new(output / "selection.json", {"selected": selected, "candidates": records,
                "minimum_texels_unique": True, "quality_tie_evaluation_needed": False,
                "output_texture": str(output / "selected.png"), "texture_construction": reconstruction,
                "external_baseline_inputs": [], "old_quality_metrics_read_for_selection": False})
    performance = perf.report()
    performance.update(protocol_scope="frozen-proposal execution, not historical development exploration",
        raw_own_layout_rebuilt=True, cpu_source_recipes_rebuilt=2, source_replays=sources,
        final_formal_sae_flip_inside_algorithm=False, selected_id=selected["id"], asset_id=plan["asset_id"],
        peak_memory_mb=publishable_peak(performance),
        published_memory_metric="maximum of sampled simultaneous tree working set and largest individual native lifetime peak; not an exact aggregate high-water mark")
    save_new(output / "performance.json", performance)
    assert_hashes({**lock["watched_inputs"], **lock["implementations"]})
    artifacts = {str(path.resolve()): digest(path) for path in output.rglob("*") if path.is_file()}
    save_new(output / "frozen_manifest.json", {"asset_id": plan["asset_id"], "selected": selected,
        "artifacts": artifacts, "performance": str(output / "performance.json"),
        "external_baselines_read": False, "old_pixels_read_for_algorithm": False})
    print(f"FROZEN {plan['asset_id']}: {selected['id']}, {selected['texture_texels']} texels; performance {performance['measurement_complete']}", flush=True)


def verify(plan_path: Path, worker: Path, n22: Path, result_path: Path) -> dict:
    """Separate post-freeze process: compare actual geometry and every pixel."""
    plan, frozen = load(plan_path), load(worker / "frozen_manifest.json")
    assert_hashes(frozen["artifacts"])
    own = frozen["selected"]
    sources = []
    for recipe in plan["recipes"]:
        directory = worker / f"s{recipe['source_index']:02d}" / "build"
        sources.append(verify_replay(recipe, directory / "source_uv.json", directory / "source.png"))
    reference_manifest = load(n22 / "frozen_manifest.json")
    reference = next(asset for asset in reference_manifest["assets"] if asset["asset_id"] == plan["asset_id"])
    expected = reference["selected"]
    for path in (expected["uv_path"], expected["atlas_path"]):
        if digest(Path(path)) != reference_manifest["artifacts"][str(Path(path).resolve())]:
            raise ValueError("Frozen n22 comparison artifact changed")
    if expected["id"] != own["id"] or geometry_sha256(load(Path(expected["uv_path"]))) != own["geometry_sha256"]:
        raise ValueError("Performance execution selects different geometry from n22")
    for name in ("atlas_width", "atlas_height", "texture_texels", "unique_covered_pixels", "l2_stretch", "linf_stretch", "occupancy"):
        if abs(own[name] - expected[name]) > 1e-10:
            raise ValueError(f"Performance execution metric differs: {name}")
    with Image.open(worker / "selected.png") as actual_image, Image.open(expected["atlas_path"]) as expected_image:
        equal = actual_image.mode == expected_image.mode == "RGB" and np.array_equal(np.asarray(actual_image), np.asarray(expected_image))
    if not equal:
        raise ValueError("Selected RGB8 output differs from frozen n22 quality atlas")
    performance = load(worker / "performance.json")
    result = {"asset_id": plan["asset_id"], "verified": True, "selected_id": own["id"],
        "geometry_identical_to_n22": True, "selected_RGB8_pixels_identical_to_n22": True,
        "source_replay_proofs": sources, "quality_metrics_reused": {key: expected[key] for key in ("sae_rgb255", "flip_mean")},
        "runtime_seconds": performance["runtime_seconds"],
        "sampled_tree_peak_working_set_mib": performance["sampled_tree_peak_working_set_mib"],
        "peak_memory_mb": performance["peak_memory_mb"],
        "measurement_complete": performance["measurement_complete"],
        "performance_scope": "frozen-proposal execution: raw own layout, two fresh CPU source fits, full packing frontier and validity",
        "historical_development_exploration_included": False, "formal_common_quality_evaluation_inside_measurement": False,
        "worker_manifest_sha256": digest(worker / "frozen_manifest.json"), "external_baselines_read": False}
    save_new(result_path, result)
    return result


def run_one(root: Path, entry: dict, *, pilot: bool = False) -> dict:
    config = load(root / "configuration.json")
    index, asset_id = entry["index"], entry["asset_id"]
    worker = root / ("pilot" if pilot else "w") / f"{index:02d}"
    prefix = f"pilot_{index:02d}" if pilot else f"{index:02d}"
    log = root / "logs" / f"{prefix}.log"
    result = {"asset_id": asset_id, "index": index, "state": "execution_failed", "worker": str(worker)}
    environment = dict(os.environ, PYTHONPATH=str(REPOSITORY / "python"), PYTHONUNBUFFERED="1")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[name] = str(config["blas_threads_per_worker"])
    commands = [[sys.executable, "-B", "-m", "tools.run_standalone_performance_cohort", "algorithm",
        "--plan", entry["plan"], "--worker", str(worker), "--root", str(root)],
        [sys.executable, "-B", "-m", "tools.run_standalone_performance_cohort", "verify", "--plan", entry["plan"],
            "--worker", str(worker), "--root", str(root), "--result", str(root / "q" / f"{prefix}.json")]]
    try:
        with log.open("x", encoding="utf-8") as stream:
            for command in commands:
                completed = subprocess.run(command, cwd=REPOSITORY, env=environment, stdout=stream, stderr=subprocess.STDOUT)
                if completed.returncode:
                    raise RuntimeError(f"Fresh process failed {completed.returncode}; see {log}")
        evidence = load(root / "q" / f"{prefix}.json")
        result.update(state="completed" if evidence["measurement_complete"] else "measurement_incomplete", verification=evidence)
    except Exception as error:
        result.update(error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    save_new(root / "q" / f"{prefix}_execution.json", result)
    print(f"{asset_id}: {result['state']}", flush=True)
    return result


def run(root: Path, *, pilot_asset: str | None = None) -> None:
    config, lock = load(root / "configuration.json"), load(root / "lock.json")
    assert_hashes({**lock["watched_inputs"], **lock["implementations"], **lock["snapshots"]})
    if pilot_asset is not None:
        entry = next(entry for entry in config["plans"] if entry["asset_id"] == pilot_asset)
        result = run_one(root, entry, pilot=True)
        if result["state"] != "completed":
            raise RuntimeError(f"Pilot is not publication-complete: {result}")
        return
    # Root creates this only after reviewing the separate pilot evidence.
    approval = load(root / "pilot_accepted.json")
    if approval.get("accepted") is not True or approval.get("configuration_sha256") != digest(root / "configuration.json"):
        raise ValueError("Root pilot acceptance tied to this frozen configuration is required")
    save_new(root / "coordinator_started.json", {"pid": os.getpid(), "workers": 2, "command": sys.argv})
    states = {entry["asset_id"]: "pending" for entry in config["plans"]}
    results, state_lock = {}, threading.Lock()

    def work(entry):
        with state_lock:
            states[entry["asset_id"]] = "running"
            atomic_json(root / "progress.json", {"state": "running", "assets": states,
                "completed": sum(value not in ("pending", "running") for value in states.values()), "total": 22})
        result = run_one(root, entry)
        with state_lock:
            states[entry["asset_id"]] = result["state"]
            atomic_json(root / "progress.json", {"state": "running", "assets": states,
                "completed": sum(value not in ("pending", "running") for value in states.values()), "total": 22})
        return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(work, entry): entry["asset_id"] for entry in config["plans"]}
        for future in as_completed(futures):
            results[futures[future]] = future.result()
    assert_hashes({**lock["watched_inputs"], **lock["implementations"], **lock["snapshots"]})
    ordered = [results[asset_id] for asset_id in config["asset_ids"]]
    complete = all(result["state"] == "completed" for result in ordered)
    summary = {"asset_ids": config["asset_ids"], "all_complete": complete, "assets": ordered,
        "scope": config["scope"], "historical_development_exploration_included": False,
        "external_baselines_read": False, "runtime_seconds": None, "sampled_tree_peak_working_set_mib": None,
        "peak_memory_mb": None, "memory_unit": "MiB", "published_memory_metric": "sampled tree working set with an individual-native-peak floor"}
    if complete:
        summary["runtime_seconds"] = sum(result["verification"]["runtime_seconds"] for result in ordered) / 22
        summary["sampled_tree_peak_working_set_mib"] = sum(result["verification"]["sampled_tree_peak_working_set_mib"] for result in ordered) / 22
        summary["peak_memory_mb"] = sum(result["verification"]["peak_memory_mb"] for result in ordered) / 22
    save_new(root / "summary.json", summary)
    artifacts = {str(path): digest(path) for path in (root / "configuration.json", root / "lock.json", root / "summary.json")}
    for result in ordered:
        worker = Path(result["worker"])
        manifest = worker / "frozen_manifest.json"
        if manifest.is_file():
            artifacts[str(manifest)] = digest(manifest)
            artifacts.update(load(manifest)["artifacts"])
        for name in (f"{result['index']:02d}.json", f"{result['index']:02d}_execution.json"):
            path = root / "q" / name
            if path.is_file():
                artifacts[str(path)] = digest(path)
    save_new(root / "frozen_manifest.json", {"asset_ids": config["asset_ids"], "artifacts": artifacts,
        "external_baselines_read": False, "all_complete": complete})
    atomic_json(root / "progress.json", {"state": "completed_and_frozen" if complete else "terminal_with_failures",
        "assets": states, "completed": 22, "total": 22, "summary": str(root / "summary.json")})
    print(f"COMPLETE {complete}: {root / 'summary.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "pilot", "run", "algorithm", "verify"))
    parser.add_argument("--root", type=Path, default=REPOSITORY / "build/experiments/perf22")
    parser.add_argument("--n22", type=Path, default=REPOSITORY / "build/experiments/n22")
    parser.add_argument("--asset", default="seamster_knot")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "prepare":
        print(prepare(root, args.n22), flush=True)
    elif args.command in ("pilot", "run"):
        run(root, pilot_asset=args.asset if args.command == "pilot" else None)
    elif args.command == "algorithm":
        algorithm(args.plan.resolve(), args.worker.resolve(), root / "lock.json")
    else:
        verify(args.plan.resolve(), args.worker.resolve(), Path(load(root / "configuration.json")["n22"]), args.result.resolve())


if __name__ == "__main__":
    main()
