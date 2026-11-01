"""Bounded CPU standalone batch with isolated writers and immutable own anchors.

Selection and construction never open competing results. Every declared asset
is retained, including stage failures and fallback selections. The completed
batch is audited and frozen; post-hoc external comparison is a separate command.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any

from tools.standalone_small_experiment import (
    analyze, digest, freeze, load, prepare_experiment, save_new,
)


IMPLEMENTATIONS = (
    "python/tools/run_standalone_remaining_batch.py",
    "python/tools/refine_standalone_texture_reconstruction.py",
    "python/sharedatlas/texture_reconstruction.py",
    "python/sharedatlas/content_adaptive_density.py",
    "python/sharedatlas/paper_surface_metrics.py",
    "python/sharedatlas/paper_l2_stretch.py",
    "python/tools/register_standalone_candidate.py",
    "python/tools/refine_complex10_standalone_carving.py",
    "python/sharedatlas/packing_aware_carving.py",
    "python/sharedatlas/run_sota_dataset.py",
    "python/sharedatlas/stored_texture.py",
    "python/sharedatlas/stored_texture_retile.py",
    "build_fill/sharedatlas_eval.exe",
)


def remaining_ids(assets: list[dict], excluded: list[str], expected_count: int) -> list[str]:
    valid = [str(a["id"]) for a in assets if a.get("input_validity", {}).get("valid") is True]
    if len(set(valid)) != len(valid) or len(valid) != expected_count:
        raise ValueError("Original valid input population changed")
    if len(set(excluded)) != len(excluded) or not set(excluded).issubset(valid):
        raise ValueError("Excluded development IDs must be distinct original valid inputs")
    return sorted(set(valid)-set(excluded))


def midpoint_bracket(records: list[dict], initial_minimum: float) -> tuple[float, float] | None:
    initial = [r for r in records if r.get("relative_factor") == initial_minimum]
    if initial_minimum >= 1 or any(r.get("certified") is True for r in initial):
        return None
    if not any(r.get("status") == "quality_rejected" for r in initial):
        return None
    passed = [float(r["relative_factor"]) for r in records
              if r.get("certified") is True and r.get("relative_factor") is not None
              and float(r["relative_factor"]) > initial_minimum]
    upper = min([1., *passed])  # The original immutable A remains a valid fallback.
    failed = [float(r["relative_factor"]) for r in records
              if r.get("status") == "quality_rejected" and r.get("relative_factor") is not None
              and initial_minimum <= float(r["relative_factor"]) < upper]
    return max(failed), upper


def lowest_covered(records: list[dict]) -> dict | None:
    feasible = [r for r in records if r.get("certified") is True]
    def rank(record):
        covered = record.get("unique_covered_pixels")
        if covered is None:
            covered = round(float(record["output_texture_texels"])*float(record["occupancy"]))
        if not math.isfinite(float(covered)) or covered < 0:
            raise ValueError("Missing finite measured coverage")
        return int(covered), float(record["sae_rgb255"]), float(record["flip_mean"]), record["candidate_id"]
    return min(feasible, key=rank) if feasible else None


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    os.replace(temporary, path)


def assert_hashes(paths: dict[str, str]) -> None:
    for name, expected in paths.items():
        if digest(Path(name)) != expected:
            raise RuntimeError(f"Frozen source or implementation changed: {name}")


def prepare_batch(repository: Path, config_path: Path) -> Path:
    config = load(config_path)
    source_fixed = repository/config["source_root"]/"fixed_1024/dataset_results.json"
    exclusion = repository/config["exclude_config"]
    ids = remaining_ids(load(source_fixed)["assets"], load(exclusion)["expected_assets"],
                        config["expected_original_valid_count"])
    if ids != config["expected_assets"]:
        raise ValueError("Declared remainder is not the exact original-valid set difference")
    root = prepare_experiment(repository, config_path)
    save_new(root/"batch_configuration.json", config)
    fingerprints = {str((repository/p).resolve()): digest(repository/p) for p in IMPLEMENTATIONS}
    snapshot = root/"implementation_snapshot"
    snapshot.mkdir()
    for relative in IMPLEMENTATIONS:
        if relative.endswith(".py"):
            shutil.copy2(repository/relative, snapshot/relative.replace("/", "__"))
    save_new(root/"batch_lock.json", {
        "implementations": fingerprints,
        "config_sha256": digest(root/"batch_configuration.json"),
        "exclusion_config": str(exclusion), "exclusion_config_sha256": digest(exclusion),
        "selection": ids, "external_baselines_read": False,
    })
    for asset_id in ids:
        worker_config = copy.deepcopy(config)
        worker_config.update(expected_assets=[asset_id], profile_id=config["profile_id"]+"_"+asset_id,
                             selection_rule="Single-asset execution partition of the immutable full remainder declaration.")
        config_file = root/"worker_configs"/f"{asset_id}.json"
        save_new(config_file, worker_config)
        worker = prepare_experiment(repository, config_file, root/"asset_runs"/asset_id)
        generation = worker/"generation_inputs"
        generation.mkdir()
        for name, relative in (("fixed", "fixed_1024"), ("compact", "quality_compact")):
            shutil.copy2(worker/relative/"dataset_results.json", generation/f"{name}.json")
        save_new(worker/"generation_inputs_lock.json", {
            str((generation/f"{name}.json").resolve()): digest(generation/f"{name}.json")
            for name in ("fixed", "compact")})
        # Explicit empty repeat directory: no unrelated prepared corpus lookup.
        (worker/"no_repeats").mkdir()
        (worker/"logs").mkdir()
    save_new(root/"batch_status.json", {"state": "prepared", "asset_ids": ids,
        "completed": [], "pending": ids, "external_baselines_read": False})
    return root


def run_asset(repository: Path, root: Path, asset_id: str, config: dict, fingerprints: dict) -> dict:
    worker = root/"asset_runs"/asset_id
    pipeline = config["pipeline"]
    fixed = worker/"fixed_1024/dataset_results.json"
    compact = worker/"quality_compact/dataset_results.json"
    fixed_hash = digest(fixed)
    input_lock = load(worker/"generation_inputs_lock.json")
    environment = dict(os.environ, PYTHONPATH=str(repository/"python"), PYTHONUNBUFFERED="1")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[name] = str(pipeline["blas_threads_per_worker"])
    outcome: dict[str, Any] = {"asset_id": asset_id, "state": "running", "stages": [],
        "external_baselines_read": False, "measurement_scope": pipeline["measurement_scope"]}
    started = time.perf_counter()
    records, manifests = [], []

    def checkpoint():
        outcome["wall_seconds"] = time.perf_counter()-started
        atomic_json(worker/"batch_asset_status.json", outcome)

    def command(module: str, arguments: list[str], label: str) -> int:
        assert_hashes(fingerprints)
        assert_hashes(input_lock)
        if digest(fixed) != fixed_hash:
            raise RuntimeError("Immutable own anchor changed")
        argv = [sys.executable, "-B", "-m", module, *arguments]
        log_path = worker/"logs"/f"{label}.log"
        print(f"{asset_id}: start {label}", flush=True)
        stage_started = time.perf_counter()
        with log_path.open("x", encoding="utf-8") as stream:
            completed = subprocess.run(argv, cwd=repository, env=environment, stdout=stream,
                                       stderr=subprocess.STDOUT, check=False)
        outcome["stages"].append({"label": label, "command": argv, "log": str(log_path),
            "exit_code": completed.returncode, "wall_seconds": time.perf_counter()-stage_started})
        checkpoint()
        return completed.returncode

    def generate(label: str, factors: list[float] | None) -> tuple[list[dict], bool]:
        directory = worker/"reconstruction"/label
        namespace = "r17"+label.replace("_", "")
        arguments = ["--fixed", str(worker/"generation_inputs/fixed.json"),
            "--compact", str(worker/"generation_inputs/compact.json"), "--asset", asset_id,
            "--output", str(directory), "--candidate-namespace", namespace,
            "--maximum-iterations", str(pipeline["maximum_iterations"]),
            "--quadrature-per-axis", str(pipeline["quadrature_per_axis"]),
            "--quantization-passes", str(pipeline["quantization_passes"]),
            "--training-domain", pipeline["training_domain"], "--generic-view-weight", "0",
            "--sae-samples", str(pipeline["sae_samples"]),
            "--quality-render-size", str(pipeline["quality_render_size"])]
        arguments += (["--intrinsic-stretch-frontier"] if factors is None
                      else ["--relative-scales", *map(str, factors)])
        result = command("tools.refine_standalone_texture_reconstruction", arguments, label)
        manifest_path = directory/"search_manifest.json"
        if not manifest_path.is_file():
            return [], False
        manifest = load(manifest_path)
        batch = [{**r, "batch_manifest": str(manifest_path)} for r in manifest.get("candidates", [])]
        records.extend(batch)
        manifests.append({"path": str(manifest_path), "completed": manifest.get("completed") is True,
                          "search_seconds": float(manifest.get("search_seconds", 0))})
        return batch, result == 0 and manifest.get("completed") is True

    checkpoint()
    try:
        initial, completed = generate("initial", None)
        scales = [float(r["relative_factor"]) for r in initial if r.get("relative_factor") is not None]
        bracket = midpoint_bracket(initial, min(scales)) if completed and scales else None
        for round_index in range(pipeline["maximum_quality_boundary_midpoints"]):
            if bracket is None:
                break
            low, high = bracket
            middle = (low+high)/2
            if middle in [r.get("relative_factor") for r in records] or not low < middle < high:
                break
            batch, completed = generate(f"boundary{round_index+1}", [1., middle])
            measured = next((r for r in batch if r.get("relative_factor") == middle), None)
            if not completed or measured is None:
                break
            if measured.get("certified") is True:
                bracket = (low, middle)
            elif measured.get("status") == "quality_rejected":
                bracket = (middle, high)
            else:
                break
        # Failed and unregistered feasible candidates remain intact in every
        # generation manifest. Register only a completed, reproducible source.
        finished_paths = {m["path"] for m in manifests if m["completed"]}
        chosen = lowest_covered([r for r in records if r["batch_manifest"] in finished_paths])
        outcome["generation_manifests"] = manifests
        outcome["attempted_candidates"] = len(records)
        outcome["certified_intermediates"] = sum(r.get("certified") is True for r in records)
        outcome["reconstruction_source"] = chosen["candidate_id"] if chosen else None
        if chosen:
            arguments = ["--fixed", str(fixed), "--compact", str(compact), "--asset", asset_id,
                "--source-method", chosen["source_method_id"], "--candidate-id", chosen["candidate_id"],
                "--candidate-label", "SharedAtlas CPU reconstruction source",
                "--candidate-uv", chosen["uv"], "--candidate-metadata", chosen["batch_manifest"],
                "--generator", "standalone_reconstruction_density", "--quality-target", "own-fixed",
                "--preserve-fixed-anchor", "--retain-only", "--prepared-root", str(worker/"no_repeats"),
                "--search-seconds", str(sum(m["search_seconds"] for m in manifests)),
                "--sae-samples", str(pipeline["sae_samples"]),
                "--quality-render-size", str(pipeline["quality_render_size"])]
            registration = command("tools.register_standalone_candidate", arguments, "register_source")
            outcome["source_registered"] = registration == 0
        arguments = ["--fixed", str(fixed), "--compact", str(compact), "--only-asset", asset_id,
            "--source-policy", "sampling-diverse", "--maximum-sources", "1",
            "--maximum-orders", str(pipeline["maximum_orders"]),
            "--maximum-provisional-candidates", str(pipeline["maximum_provisional_candidates"]),
            "--maximum-carved-pieces", str(pipeline["maximum_carved_pieces"]),
            "--timeout", str(pipeline["carving_timeout_seconds"]), "--require-texel-improvement",
            "--prepared-root", str(worker/"no_repeats"),
            "--sae-samples", str(pipeline["sae_samples"]),
            "--quality-render-size", str(pipeline["quality_render_size"])]
        for tile in pipeline["tile_sizes"]:
            arguments.extend(("--tile-size", str(tile)))
        carving = command("tools.refine_complex10_standalone_carving", arguments, "carving")
        outcome["state"] = "completed" if all(s["exit_code"] == 0 for s in outcome["stages"]) else "completed_with_stage_failures"
        outcome["carving_completed"] = carving == 0
    except Exception as error:
        outcome.update(state="failed_with_original_portfolio_retained", error=f"{type(error).__name__}: {error}",
                       traceback=traceback.format_exc())
    finally:
        outcome["fixed_anchor_unchanged"] = digest(fixed) == fixed_hash
        assert_hashes(input_lock)
        checkpoint()
    print(f"{asset_id}: {outcome['state']}", flush=True)
    return outcome


def run_batch(repository: Path, root: Path) -> None:
    config = load(root/"batch_configuration.json")
    lock = load(root/"batch_lock.json")
    if digest(root/"batch_configuration.json") != lock["config_sha256"]:
        raise ValueError("Frozen batch configuration changed")
    if (root/"batch_started.json").exists():
        raise FileExistsError("Batch already started; do not overwrite previous stages")
    assert_hashes(lock["implementations"])
    save_new(root/"batch_started.json", {"command": sys.argv, "workers": config["pipeline"]["workers"]})
    ids, results = config["expected_assets"], {}
    with ThreadPoolExecutor(max_workers=config["pipeline"]["workers"]) as pool:
        futures = {pool.submit(run_asset, repository, root, asset_id, config, lock["implementations"]): asset_id for asset_id in ids}
        for future in as_completed(futures):
            asset_id = futures[future]
            try:
                results[asset_id] = future.result()
            except Exception as error:
                results[asset_id] = {"asset_id": asset_id, "state": "worker_failed", "error": repr(error)}
            atomic_json(root/"batch_status.json", {"state": "running", "asset_ids": ids,
                "completed": [i for i in ids if i in results], "pending": [i for i in ids if i not in results],
                "results": results, "external_baselines_read": False})
            print(f"BATCH {len(results)}/{len(ids)} assets finished", flush=True)
    # All writers stopped: merge each isolated portfolio into the batch copy.
    compact_path = root/"quality_compact/dataset_results.json"
    compact = load(compact_path)
    merged = []
    for asset_id in ids:
        worker = root/"asset_runs"/asset_id
        worker_document = load(worker/"quality_compact/dataset_results.json")
        if len(worker_document["assets"]) != 1 or worker_document["assets"][0]["id"] != asset_id:
            raise ValueError("Worker output identity changed")
        if digest(worker/"fixed_1024/dataset_results.json") != load(worker/"manifest.json")["frozen_fixed_json_sha256"]:
            raise ValueError("A worker modified its fixed anchor")
        merged.append(worker_document["assets"][0])
    compact["assets"] = merged
    compact["experiment"]["remaining_batch"] = {"configuration": str(root/"batch_configuration.json"),
        "worker_results": results, "external_baseline_inputs": [],
        "measurement_scope": config["pipeline"]["measurement_scope"]}
    atomic_json(compact_path, compact)
    analyze(root, "cpu_final_v1")
    frozen = freeze(root, "cpu_final_v1")
    atomic_json(root/"batch_status.json", {"state": "completed_and_frozen", "asset_ids": ids,
        "completed": ids, "pending": [], "results": results, "frozen_selection": str(frozen),
        "external_baselines_read": False})
    print(f"FROZEN {frozen}; external comparison has not run", flush=True)


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run"))
    parser.add_argument("--config", type=Path, default=repository/"configs/standalone_remaining17_v1.json")
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare_batch(repository, args.config.resolve()), flush=True)
    else:
        root = args.root or repository/load(args.config)["output_root"]
        run_batch(repository, root.resolve())


if __name__ == "__main__":
    main()
