"""Uniform supplemental QA of frozen D selections, never an atlas rerun.

Prepare is read-only with respect to D and creates a new isolated evidence root.
Run is explicit, serial, and permitted only after root releases the CPU window.
Original statuses, outputs, costs, baseline proofs and failures stay immutable.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
import subprocess
import sys
import time
import traceback

import numpy as np
from PIL import Image

from sharedatlas import carved_lineage_qa as contract
from sharedatlas.stored_texture import geometry_sha256, stored_texture_descriptor
from tools import run_conditioned_current_cohort as original
from tools.replay_external_baseline_performance import load_source_chart_topology


ROOT = Path(__file__).resolve().parents[2]
MODULE = "tools.posthoc_carved_selected_qa"
IMPLEMENTATIONS = ("python/tools/posthoc_carved_selected_qa.py", "python/sharedatlas/carved_lineage_qa.py",
    "python/tests/test_carved_lineage_qa.py", "python/tests/test_posthoc_carved_selected_qa.py",
    "python/tools/run_conditioned_current_cohort.py", "python/sharedatlas/paper_surface_metrics.py",
    "python/sharedatlas/paper_l2_stretch.py", "python/sharedatlas/stored_texture.py",
    "python/sharedatlas/run_sota_dataset.py", "python/tools/replay_external_baseline_performance.py",
    "build_fill/sharedatlas_eval.exe")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def assert_hashes(hashes: dict[str, str]) -> None:
    for name, expected in hashes.items():
        if not Path(name).is_file() or digest(Path(name)) != expected:
            raise ValueError(f"Immutable QA input changed: {name}")


def checked_config(config: dict) -> None:
    expected = {"version": contract.VERSION, "source_control": "build/experiments/guarded47d",
        "output_root": "build/experiments/guarded47d_carved_posthoc_v1", "expected_attempts": 47,
        "workers": 1, "required_gutter_px": 4, "reconstruction_padding_px": 2,
        "corner_tolerance_px": 1e-7, "global_overlap_normalized_uv_area_epsilon": 1e-12,
        "same_rule_for_every_carved_selected_output": True, "baseline_strict_topology_unchanged": True,
        "modify_selected_geometry_or_pixels": False, "rerun_algorithm_or_search": False,
        "old_D_statuses_overwritten": False, "new_method_costs_measured": False}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("This supplemental QA must not alter selection, validity, quality or measurement policy")


def prepare(config_path: Path) -> Path:
    config = load(config_path)
    checked_config(config)
    control, target = ROOT / config["source_control"], ROOT / config["output_root"]
    if target.exists():
        raise FileExistsError("A fresh supplemental QA root is required; preserve all previous reports")
    frozen_path = control / "frozen_manifest.json"
    frozen = load(frozen_path)
    source_config = load(control / "configuration.json")
    if len(source_config["plans"]) != config["expected_attempts"] or source_config["quality_reporting"] != config["quality_reporting"]:
        raise ValueError("Supplemental QA must retain the complete D population and metric protocol")
    for path in (control / "configuration.json", control / "summary.json", control / "lock.json"):
        if frozen["artifacts"].get(str(path)) != digest(path):
            raise ValueError("D cohort was not frozen or its control data changed")
    target.mkdir(parents=True, exist_ok=False)
    for name in ("p", "q", "logs", "snapshot"):
        (target / name).mkdir()
    watched = {str(config_path.resolve()): digest(config_path), str(frozen_path): digest(frozen_path),
        str(control / "configuration.json"): digest(control / "configuration.json"),
        str(control / "summary.json"): digest(control / "summary.json"),
        str(control / "lock.json"): digest(control / "lock.json")}
    d_implementations = load(control / "lock.json")["implementations"]
    plans = []
    for entry in source_config["plans"]:
        worker = Path(entry["worker"])
        execution = control / "q" / f"{entry['index']:02d}_execution.json"
        outcome, manifest = load(worker / "outcome.json"), load(worker / "frozen_manifest.json")
        raw_plan = load(Path(entry["plan"]))
        for field, hash_field in (("mesh", "mesh_sha256"), ("source_texture", "source_texture_sha256")):
            if raw_plan.get(field):
                path = Path(raw_plan[field])
                if digest(path) != raw_plan[hash_field]:
                    raise ValueError("Original D raw mesh/albedo changed")
                watched[str(path)] = digest(path)
        executable = Path(raw_plan["executable"])
        if d_implementations.get(str(executable)) != digest(executable):
            raise ValueError("Supplemental native validator differs from the frozen D evaluator")
        watched[str(executable)] = digest(executable)
        for path in (worker / "outcome.json", worker / "performance.json", worker / "frozen_manifest.json", execution, Path(entry["plan"])):
            if frozen["artifacts"].get(str(path)) != digest(path):
                raise ValueError("D selected outcome/performance/plan is not its immutable frozen artifact")
            watched[str(path)] = digest(path)
        selected = outcome.get("selected")
        selected_uv = Path(selected["provenance"]).parent / "uv.json" if selected and selected.get("status") == "ok" else None
        carved = bool(selected_uv and load(selected_uv).get("texture_retiling") is not None)
        original_qa_directory = control / "q" / f"{entry['index']:02d}"
        qa_artifacts = {name: value for name, value in frozen["artifacts"].items()
                        if Path(name).is_relative_to(original_qa_directory)}
        plan = {**entry, "original_execution": str(execution), "original_worker_manifest_sha256": digest(worker / "frozen_manifest.json"),
            "same_immutable_selected": selected, "is_carved": carved,
            "original_D_status": load(execution)["status"], "source_worker_artifacts": manifest["artifacts"],
            "original_qa_artifacts": qa_artifacts}
        path = target / "p" / f"{entry['index']:02d}.json"
        save(path, plan)
        watched[str(path)] = digest(path)
        plans.append({"index": entry["index"], "asset_id": entry["asset_id"], "dataset": entry["dataset"], "plan": str(path), "is_carved": carved})
    config.update(plans=plans, D_manifest_sha256=digest(frozen_path),
        carved_selected_count=sum(entry["is_carved"] for entry in plans),
        original_statuses_preserved=True, new_algorithm_execution=False)
    save(target / "configuration.json", config)
    watched[str(target / "configuration.json")] = digest(target / "configuration.json")
    implementations, snapshots = {}, {}
    for index, relative in enumerate(IMPLEMENTATIONS):
        source = ROOT / relative
        destination = target / "snapshot" / f"{index:02d}_{source.name}"
        shutil.copy2(source, destination)
        implementations[str(source)] = digest(source)
        snapshots[str(destination)] = digest(destination)
    save(target / "lock.json", {"watched_inputs": watched, "implementations": implementations, "snapshots": snapshots})
    save(target / "progress.json", {"state": "prepared_awaiting_review_and_cpu_release", "completed": 0, "total": 47})
    return target


def _rgb8(path: Path) -> np.ndarray:
    if not original.method.rgb8_png(path):
        raise contract.ContractFailure("Actual output must be a real RGB8 PNG")
    with Image.open(path) as image:
        if image.mode != "RGB":
            raise contract.ContractFailure("Actual RGB8 PNG mode differs")
        return np.asarray(image).copy()


def _bound(document: dict, actual_png: Path) -> dict:
    result = copy.deepcopy(document)
    result.pop("texture_retiling", None)
    result["stored_texture"] = stored_texture_descriptor(actual_png, result)
    if geometry_sha256(result) != geometry_sha256(document):
        raise contract.ContractFailure("Evaluation binding changed original selected geometry")
    return result


def _native_gate(plan: dict, bound: dict, directory: Path) -> tuple[dict, Path]:
    bound_path, validity_path = directory / "bound_actual_rgb8_uv.json", directory / "native_validity.json"
    save(bound_path, bound)
    command = [plan["executable"], "--mesh", plan["mesh"], "--gutter", "4", "--validate-packed-uv",
               str(bound_path), "--diagnostic-output", str(validity_path)]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600, check=False)
    save(directory / "native_execution.json", {"command": command, "returncode": result.returncode,
        "stdout": result.stdout, "stderr": result.stderr, "algorithm_reexecuted": False})
    if result.returncode not in (0, 2) or not validity_path.exists():
        raise contract.ContractFailure("Independent native selected-output check did not complete")
    certificate = load(validity_path)
    contract.validate_native_certificate(certificate, gutter_px=4)
    return certificate, bound_path


def _source_pixels(plan: dict, source_document: dict) -> np.ndarray:
    from sharedatlas.paper_surface_metrics import bake_layout_texture, load_obj, load_obj_uv_faces, load_rgb_texture

    vertices, faces = load_obj(Path(plan["mesh"]))
    texture_path = Path(plan["source_texture"]) if plan.get("source_texture") else None
    reference = SimpleNamespace(vertices=vertices, faces=faces, signal_vertices=vertices.copy(),
        source_uv_faces=load_obj_uv_faces(Path(plan["mesh"]), len(faces)) if texture_path else None,
        source_texture=load_rgb_texture(texture_path) if texture_path else None)
    pixels, _ = bake_layout_texture(reference, np.asarray([face["uv"] for face in source_document["faces"]]),
        source_document["atlas_width"], source_document["atlas_height"], 2, source_document)
    return np.uint8(np.clip(pixels * 255. + .5, 0., 255.))


def _final_quality(plan: dict, config: dict, selected: dict, document: dict, bound_path: Path,
                   actual_png: Path, certificate: dict, directory: Path) -> dict:
    from sharedatlas.paper_l2_stretch import l2_stretch, load_obj_face_uvs
    from sharedatlas.paper_surface_metrics import evaluate_surface_metrics

    stretch = l2_stretch(load_obj_face_uvs(Path(plan["mesh"])), document, plan["input_resolution"])
    save(directory / "sander_metrics.json", stretch)
    qa = config["quality_reporting"]
    metrics = evaluate_surface_metrics(Path(plan["mesh"]), bound_path, input_resolution=plan["input_resolution"],
        input_texture_texels=plan["input_texture_texels"], source_texture_path=Path(plan["source_texture"]) if plan.get("source_texture") else None,
        repeat_manifest_path=None, sae_samples=qa["sae_samples"], render_size=qa["render_size"], pixels_per_degree=qa["pixels_per_degree"],
        padding=qa["padding"], atlas_output=directory / "actual_atlas_evaluated.png", reference_render_output=directory / "reference.png",
        test_render_output=directory / "reconstructed.png", flip_output=directory / "flip.png",
        precomputed_unique_covered_pixels=certificate["unique_covered_pixels"])
    save(directory / "surface_metrics.json", metrics)
    if not np.array_equal(_rgb8(actual_png), _rgb8(directory / "actual_atlas_evaluated.png")):
        raise contract.ContractFailure("Common final metrics changed the actual selected RGB8 pixels")
    storage = metrics["storage"]
    reported = {"status": "ok", "atlas_width": document["atlas_width"], "atlas_height": document["atlas_height"],
        "texture_texels": storage["output_texture_texels"], "texture_texel_ratio": storage["output_to_input_texel_ratio"],
        "occupancy": storage["occupancy"], "stored_charts": selected["stored_charts"], "canonical_charts": selected["stored_charts"],
        "physical_charts": selected.get("physical_charts"), "l2_stretch": stretch["l2_stretch"], "linf_stretch": stretch["linf_stretch"],
        "sae_rgb255": metrics["sae"]["sae_rgb255"], "flip_mean": metrics["flip"]["mean"]}
    checks = original.method.quality_checks(reported, {name: selected[name] for name in reported if name in selected})
    save(directory / "algorithm_vs_final_checks.json", checks)
    if not all(checks.values()):
        raise contract.ContractFailure("Independent final quality/storage differs from algorithm selection values")
    return reported


def evaluate(plan_path: Path, target: Path) -> dict:
    config, lock, entry = load(target / "configuration.json"), load(target / "lock.json"), load(plan_path)
    assert_hashes({**lock["watched_inputs"], **lock["implementations"], **lock["snapshots"]})
    directory = target / "q" / f"{entry['index']:02d}"
    directory.mkdir(parents=True, exist_ok=False)
    begun = time.perf_counter()
    worker, original_execution = Path(entry["worker"]), load(Path(entry["original_execution"]))
    outcome, raw_plan = load(worker / "outcome.json"), load(Path(entry["plan"]))
    selected = outcome.get("selected")
    result = {"index": entry["index"], "asset_id": entry["asset_id"], "dataset": entry["dataset"],
        "original_D_status": entry["original_D_status"], "original_D_execution_sha256": digest(Path(entry["original_execution"])),
        "original_D_status_overwritten": False, "new_algorithm_execution": False, "original_selected": selected,
        "is_carved": entry["is_carved"], "accepted": False, "posthoc_status": "not_evaluated",
        "same_D_selected_output_cost_binding": None}
    try:
        assert_hashes(entry["source_worker_artifacts"])
        assert_hashes(entry["original_qa_artifacts"])
        performance = load(worker / "performance.json")
        peak = original.public_peak(performance)
        result["original_D_attempt_cost"] = {"runtime_seconds": performance.get("runtime_seconds"), "peak_memory_mib": peak,
            "measurement_complete": peak is not None, "performance_sha256": digest(worker / "performance.json")}
        if not selected or selected.get("status") != "ok":
            raise contract.ContractFailure("Original D algorithm has no successful selected output")
        uv = Path(selected["provenance"]).parent / "uv.json"
        document = load(uv)
        actual_png = Path(load(Path(selected["quality_metrics"]))["artifacts"]["atlas"])
        selected_hashes = {str(path): digest(path) for path in (uv, actual_png, Path(selected["provenance"]), Path(selected["quality_metrics"]))}
        if any(entry["source_worker_artifacts"].get(name) != value for name, value in selected_hashes.items()):
            raise contract.ContractFailure("Supplemental QA does not address the original frozen D selected output")
        result["same_selected_files"] = selected_hashes
        if not entry["is_carved"]:
            native_path = Path(entry["original_execution"]).parent / f"{entry['index']:02d}" / "independent_native_validity.json"
            if not native_path.exists() or str(native_path) not in entry["original_qa_artifacts"]:
                raise contract.ContractFailure("Original strict noncarved native QA is unavailable")
            contract.validate_native_certificate(load(native_path), gutter_px=4)
            if original_execution.get("status") != "ok":
                raise contract.ContractFailure("Noncarved original strict D QA did not accept this selected output")
            old_selected = original_execution["selected"]
            if (original_execution.get("original_uv_sha256") != digest(uv)
                    or old_selected.get("geometry_sha256") != geometry_sha256(document)
                    or old_selected.get("actual_rgb8_sha256") != digest(actual_png)):
                raise contract.ContractFailure("Preserved strict noncarved QA does not bind these exact original selected artifacts")
            result.update(accepted=True, posthoc_status="original_strict_noncarved_QA_preserved",
                          selected=original_execution["selected"])
        else:
            certificate, bound_path = _native_gate(raw_plan, _bound(document, actual_png), directory)
            result["native_gate"] = contract.validate_native_certificate(certificate)
            provenance = load(Path(selected["provenance"]))
            source_id = provenance["source_method_id"]
            source_directory = uv.parent.parent / source_id
            source_uv = source_directory / "uv.json"
            source = load(source_uv)
            if entry["source_worker_artifacts"].get(str(source_uv)) != digest(source_uv):
                raise contract.ContractFailure("Carving source is not the D worker's exact frozen source")
            mesh_faces, original_partition = load_source_chart_topology(Path(raw_plan["mesh"]))
            lineage = contract.validate_lineage(mesh_faces, original_partition, source, document,
                expected_source_sha256=provenance["source_uv_sha256"], actual_source_sha256=digest(source_uv),
                tolerance_px=config["corner_tolerance_px"])
            save(directory / "lineage_partition_proof.json", lineage)
            result["lineage"] = lineage
            if certificate["chart_count"] != lineage["packing_piece_count"] or selected["stored_charts"] != lineage["packing_piece_count"]:
                raise contract.ContractFailure("Native, recorded and independently counted packing-piece totals differ")
            result["global_overlap"] = contract.check_global_positive_area_overlap(document,
                area_epsilon=config["global_overlap_normalized_uv_area_epsilon"])
            source_row = next(row for row in outcome["methods"] if row["id"] == source_id)
            source_png = Path(load(Path(source_row["quality_metrics"]))["artifacts"]["atlas"])
            if entry["source_worker_artifacts"].get(str(source_png)) != digest(source_png):
                raise contract.ContractFailure("Source RGB8 was not the frozen source method output")
            regenerated_source = _source_pixels(raw_plan, source)
            if not np.array_equal(regenerated_source, _rgb8(source_png)):
                raise contract.ContractFailure("Hash-bound source PNG differs from its immutable raw-input source layout bake")
            result["source_RGB8_binding"] = {"actual_source_png": str(source_png), "sha256": digest(source_png),
                "raw_source_reconstruction_pixels_exact": True}
            result["texels_and_support"] = contract.check_texels_and_support(source, document, regenerated_source,
                _rgb8(actual_png), gutter_px=4, padding=2)
            reported = _final_quality(raw_plan, config, selected, document, bound_path, actual_png, certificate, directory)
            pipeline = importlib.import_module("sharedatlas.run_sota_dataset")
            quality_pass, storage_pass = pipeline.dominance_guard_checks(list(outcome["initial_baselines"].values()), reported)
            if not quality_pass or not storage_pass:
                raise contract.ContractFailure("Actual final output fails its unchanged fresh-baseline dominance guard")
            result.update(accepted=True, posthoc_status="supplemental_carved_contract_passed", selected=reported,
                fresh_baseline_guard_rechecked={"quality_pass": quality_pass, "storage_pass": storage_pass})
        if result["accepted"] and peak is not None:
            result["same_D_selected_output_cost_binding"] = {**result["original_D_attempt_cost"],
                "D_worker_manifest_sha256": entry["original_worker_manifest_sha256"],
                "selected_uv_sha256": digest(uv), "actual_selected_rgb8_sha256": digest(actual_png),
                "new_method_measurement_or_algorithm_rerun": False, "QA_time_added_to_D_method_time": False}
    except Exception as error:
        result.update(accepted=False, posthoc_status="original_selected_rejected_or_inconclusive",
            error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        if (directory / "native_validity.json").is_file():
            result["native_certificate_observed"] = load(directory / "native_validity.json")
        else:
            old_native = Path(entry["original_execution"]).parent / f"{entry['index']:02d}" / "independent_native_validity.json"
            if old_native.is_file() and str(old_native) in entry.get("original_qa_artifacts", {}):
                result["native_certificate_observed"] = load(old_native)
    result["supplemental_QA_seconds_not_method_time"] = time.perf_counter() - begun
    assert_hashes({**lock["watched_inputs"], **lock["implementations"], **lock["snapshots"]})
    save(directory / "result.json", result)
    save(directory / "frozen_manifest.json", {"artifacts": {str(path): digest(path) for path in directory.rglob("*") if path.is_file()},
        "original_D_worker_manifest_sha256": entry["original_worker_manifest_sha256"]})
    return result


def run(target: Path, *, ack_cpu_released: bool) -> None:
    if not ack_cpu_released:
        raise ValueError("Root must release the CPU window after prioritized Jar construction measurement")
    config = load(target / "configuration.json")
    if len(config["plans"]) != 47 or sorted(entry["index"] for entry in config["plans"]) != list(range(47)):
        raise ValueError("All 47 original D attempts must be represented exactly once")
    authorization = load(target / "execution_authorization.json")
    if authorization.get("root_approved") is not True or authorization.get("configuration_sha256") != digest(target / "configuration.json"):
        raise ValueError("Independent review/root authorization tied to this exact QA configuration is required")
    results = []
    for entry in config["plans"]:
        result_path = target / "q" / f"{entry['index']:02d}" / "result.json"
        if result_path.exists():
            prior_manifest = result_path.parent / "frozen_manifest.json"
            assert_hashes(load(prior_manifest)["artifacts"])
            prior = load(result_path)
            if prior.get("asset_id") != entry["asset_id"] or prior.get("index") != entry["index"]:
                raise ValueError("A prior supplemental report belongs to a different immutable selected asset")
            results.append(prior)
            continue
        log = target / "logs" / f"{entry['index']:02d}.log"
        environment = dict(os.environ, PYTHONPATH=str(ROOT / "python"), OPENBLAS_NUM_THREADS="2",
            OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2")
        with log.open("x", encoding="utf-8") as stream:
            completed = subprocess.run([sys.executable, "-B", "-m", MODULE, "evaluate", "--root", str(target),
                "--plan", entry["plan"]], cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        if completed.returncode or not result_path.exists():
            declared = load(Path(entry["plan"]))
            results.append({**entry, "accepted": False, "posthoc_status": "supplemental_execution_failed", "log": str(log),
                "original_D_status": declared["original_D_status"], "original_D_status_overwritten": False,
                "original_selected": declared["same_immutable_selected"], "new_algorithm_execution": False})
        else:
            results.append(load(result_path))
        original.atomic(target / "progress.json", {"state": "running", "completed": len(results), "total": 47,
            "accepted": sum(row.get("accepted", False) for row in results)})
    summary = {"version": contract.VERSION, "attempted_n": 47, "all_original_attempts_and_statuses_preserved": True,
        "new_algorithm_execution": False, "original_D_manifest_sha256": config["D_manifest_sha256"],
        "accepted_n": sum(row.get("accepted", False) for row in results), "results": results,
        "costs_are_same_immutable_D_full_pipeline_measurements": True}
    freeze_summary(target, summary)


def freeze_summary(target: Path, summary: dict) -> None:
    """Freeze stable report artifacts; never bind subsequently mutable status."""
    save(target / "summary.json", summary)
    original.atomic(target / "progress.json", {"state": "completed_supplemental_QA_frozen", "completed": 47,
        "accepted": summary["accepted_n"], "total": 47})
    artifacts = {str(path): digest(path) for path in target.rglob("*") if path.is_file()
                 and path.name not in ("progress.json", "progress.tmp", "frozen_manifest.json")}
    save(target / "frozen_manifest.json", {"artifacts": artifacts,
        "original_D_manifest_sha256": summary["original_D_manifest_sha256"], "original_D_files_modified": False,
        "mutable_progress_excluded": True})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "evaluate"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/guarded47d_carved_posthoc_v1.json")
    parser.add_argument("--root", type=Path, default=ROOT / "build/experiments/guarded47d_carved_posthoc_v1")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--ack-cpu-released", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(args.config.resolve()), flush=True)
    elif args.command == "run":
        run(args.root.resolve(), ack_cpu_released=args.ack_cpu_released)
    else:
        evaluate(args.plan.resolve(), args.root.resolve())


if __name__ == "__main__":
    main()
