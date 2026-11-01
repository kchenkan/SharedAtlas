"""Fresh, uniform full-construction Table1 measurement; no frozen file edits.

Five methods on the declared47 inputs. Algorithms receive raw inputs and old
command FLAGS, never reference UVs/pixels/quality. All235 algorithms terminate
before any artifact hashing or independent final QA. Prepare/launch are explicit.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
import copy
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
MODULE = "tools.run_fixed_budget_full_cohort"
VERSION = "fresh-fixed-budget-full47-v1"
METHODS = ("chameleon_reference", "fastatlas_official_shader_port", "xatlas_official", "conditioned", "standalone")
INITIAL = (*METHODS[:3], "sharedatlas_8start")
OWN = ("sharedatlas_standalone_integer", "sharedatlas_standalone_integer_free")
THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
IMPLEMENTATIONS = (
    "python/tools/run_fixed_budget_full_cohort.py", "python/tests/test_fixed_budget_full_cohort.py",
    "python/tests/test_fixed_budget_full_cohort_root_review.py",
    "python/sharedatlas/run_sota_dataset.py", "python/sharedatlas/native_certified_search.py",
    "python/sharedatlas/native_certified_repair_copies.py", "python/sharedatlas/native_raster_gate.py",
    "python/sharedatlas/standalone_perf_measurement_external.py", "python/sharedatlas/standalone_perf_measurement.py",
    "python/sharedatlas/paper_surface_metrics.py", "python/sharedatlas/paper_l2_stretch.py",
    "python/sharedatlas/stored_texture.py", "python/sharedatlas/render_atlas.py",
    "python/sharedatlas/render_textured_model.py", "python/tools/transfer_obj_uv.py",
    "python/tools/replay_external_baseline_performance.py", "python/sharedatlas/carved_lineage_qa.py",
    "build_fill/sharedatlas_eval.exe")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    import hashlib
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def atomic(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    os.replace(temp, path)


def hashes(mapping):
    for name, expected in mapping.items():
        if digest(name) != expected:
            raise ValueError(f"Frozen input changed: {name}")


def checked(config):
    expected = {"version": VERSION, "output_root": "build/experiments/fixed_budget_full47_v1", "worker_root": "build/fb47",
        "datasets": {"boxcutter67": 22, "sketchfab64": 25}, "methods": list(METHODS), "expected_algorithm_attempts": 235,
        "outer_workers": 2, "blas_threads_per_worker": 2, "native_timeout_seconds": 600, "sample_interval_seconds": .1,
        "gutter_px": 4, "protocol": "paper-max-quality", "no_fitting_or_reuse": True,
        "old_outputs_are_QA_only": True, "old_or_table2_files_modified": False,
        "quality_reporting": {"sae_samples": 200000, "render_size": 512, "pixels_per_degree": 67.,
            "padding": 2, "comparison_absolute_tolerance": 1e-8, "comparison_relative_tolerance": 1e-9}}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("The declared fixed-budget population, methods and measurement boundaries are immutable")


def command_prefix(command, *, executable, mesh, resolution, method):
    """Freeze the original fixed flags; only three output destinations are removed."""
    command = list(command)
    if command.count("--paper-l2-protocol") != 1 or any(key in command for key in (
        "--texture-size-protocol", "--texture-scale", "--input-resolution", "--repeat-manifest")):
        raise ValueError("Fixed budgets are not texture-size/reuse commands")
    for key, expected in (("--mesh", str(mesh)), ("--resolution", str(resolution)), ("--gutter", "4")):
        if command.count(key) != 1 or command[command.index(key)+1] != expected:
            raise ValueError("Original native input or budget flags differ")
    for key in ("--output", "--uv-output", "--diagnostic-output"):
        if command.count(key) != 1:
            raise ValueError("Ambiguous original destinations")
        index = command.index(key)
        del command[index:index+2]
    command[0] = str(executable)
    oracle = {"chameleon_reference": "chameleon-reference", "fastatlas_official_shader_port": "fastatlas-official-shader",
        "xatlas_official": "xatlas-common", "sharedatlas_8start": "quality-ensemble", **dict.fromkeys(OWN, "integer")}[method]
    if command[command.index("--packing-oracle")+1] != oracle:
        raise ValueError("Original method oracle changed")
    starts = "16" if method in OWN else "8" if method == "sharedatlas_8start" else "1"
    if command[command.index("--packing-starts")+1] != starts or (("--free-rotation" in command) != (method == OWN[1])):
        raise ValueError("Original starts/rotation family changed")
    expected = [str(executable), "--mesh", str(mesh), "--resolution", str(resolution), "--gutter", "4",
        "--max-conformal", "1000000000", "--max-area-stretch", "1000000000", "--paper-l2-protocol",
        "--packing-oracle", oracle]
    if method in (*OWN, "sharedatlas_8start"):
        expected.append("--silhouette-compaction")
    expected += ["--packing-starts", starts]
    if method == OWN[1]:
        expected.append("--free-rotation")
    if Counter(command) != Counter(expected):
        raise ValueError("Fixed native prefix has unexpected/missing flags")
    return command


def old_reference(row):
    result = {"old_row": row, "status": row.get("status"), "files": {}}
    if row.get("provenance"):
        provenance = Path(row["provenance"])
        result["uv"] = str(provenance.parent/"uv.json")
        paths = [provenance, Path(result["uv"])]
        if row.get("quality_metrics"):
            quality = Path(row["quality_metrics"])
            result["png"] = load(quality)["artifacts"]["atlas"]
            paths += [quality, Path(result["png"])]
        result["files"] = {str(path): digest(path) for path in paths if path.is_file()}
    return result


def native_specification(identity, row, prefix):
    return {"id": identity, "label": row["label"], "arguments": [],
        "classification": row["classification"], "ranking_comparable": row["ranking_comparable"],
        "comparison_scope": row.get("comparison_scope", "fixed_chart_control"),
        "standalone_no_external_oracle": identity in OWN, "prefix": prefix}


def prepare(config_path):
    config = load(config_path)
    checked(config)
    control, worker_root = ROOT/config["output_root"], ROOT/config["worker_root"]
    if control.exists() or worker_root.exists():
        raise FileExistsError("Fresh fixed-budget control/workers required")
    control.mkdir(parents=True)
    for name in ("p", "qplan", "q", "logs", "snapshot"):
        (control/name).mkdir()
    executable = ROOT/"build_fill/sharedatlas_eval.exe"
    implementations, snapshots = {}, {}
    for index, relative in enumerate(IMPLEMENTATIONS):
        path = ROOT/relative
        copy_path = control/"snapshot"/f"{index:02d}_{path.name}"
        shutil.copy2(path, copy_path)
        implementations[str(path)] = digest(path)
        snapshots[str(copy_path)] = digest(copy_path)
    definition_path = ROOT/"configs/standalone_corpora_v1.json"
    definition = {item["id"]: item for item in load(definition_path)["datasets"]}
    provenance_inputs, algorithm_inputs, qa_inputs, jobs = {str(definition_path): digest(definition_path)}, {}, {}, []
    for dataset, count in config["datasets"].items():
        fixed_path = ROOT/f"build/experiments/paper_corpora/{dataset}/fixed-budget-final-v8/dataset_results.json"
        standalone_path = ROOT/f"build/experiments/standalone_corpora_v1/{dataset}/fixed_1024/dataset_results.json"
        fixed, standalone = load(fixed_path), load(standalone_path)
        provenance_inputs.update({str(path): digest(path) for path in (fixed_path, standalone_path)})
        assets = [asset for asset in fixed["assets"] if asset.get("input_validity", {}).get("valid")]
        standalone_assets = {asset["id"]: asset for asset in standalone["assets"]}
        if len(assets) != count or {asset["id"] for asset in assets} != set(definition[dataset]["source_valid_assets"]):
            raise ValueError("Original source-valid population changed")
        for asset in sorted(assets, key=lambda value: value["id"]):
            asset_id, mesh, resolution = asset["id"], Path(asset["mesh"]), asset["input_resolution"]
            source_texture = asset["common_input"].get("source_texture")
            mesh_sha, albedo_sha = digest(mesh), digest(source_texture) if source_texture else None
            own_asset = standalone_assets[asset_id]
            if (mesh_sha != asset["common_input"]["native_obj_sha256"]
                    or albedo_sha != asset["common_input"].get("source_texture_sha256")
                    or own_asset["input_resolution"] != resolution
                    or own_asset["input_texture_texels"] != asset["input_texture_texels"]
                    or own_asset["common_input"]["native_obj_sha256"] != mesh_sha
                    or own_asset["common_input"].get("source_texture_sha256") != albedo_sha):
                raise ValueError("Frozen fixed/standalone raw mesh, albedo or allocation identity changed")
            native_specs, own_specs = {}, {}
            method_rows = {row["id"]: row for row in asset["methods"]}
            own_rows = {row["id"]: row for row in standalone_assets[asset_id]["methods"]}
            for ids, rows, destination in ((INITIAL, method_rows, native_specs), (OWN, own_rows, own_specs)):
                for identity in ids:
                    row = rows[identity]
                    provenance = Path(row["provenance"])
                    record = load(provenance)
                    if (record.get("repeat_manifest_sha256") is not None or record["mesh_sha256"] != mesh_sha
                            or record.get("source_texture_sha256") != albedo_sha
                            or record["input_texture_texels"] != asset["input_texture_texels"]):
                        raise ValueError("Original raw mesh/no-reuse contract changed")
                    provenance_inputs[str(provenance)] = digest(provenance)
                    destination[identity] = native_specification(identity, row,
                        command_prefix(record["command"], executable=executable, mesh=mesh, resolution=resolution, method=identity))
            for method in METHODS:
                index = len(jobs)
                plan = {"index": index, "dataset": dataset, "asset_id": asset_id, "method": method,
                    "mesh": str(mesh), "mesh_sha256": mesh_sha, "source_texture": source_texture,
                    "source_texture_sha256": albedo_sha,
                    "input_resolution": resolution, "input_texture_texels": asset["input_texture_texels"],
                    "executable": str(executable), "initial_methods": native_specs if method == "conditioned" else
                        own_specs if method == "standalone" else {method: native_specs[method]},
                    "external_results_read": method == "conditioned", "old_output_initialization": False}
                plan_path = control/"p"/f"{index:03d}.json"
                save(plan_path, plan)
                algorithm_inputs[str(plan_path)] = {str(path): digest(path) for path in (plan_path, mesh, *([Path(source_texture)] if source_texture else []))}
                if method == "standalone":
                    from tools.compare_standalone_corpora import fixed_standalone_row
                    reference_row = fixed_standalone_row(standalone_assets[asset_id])
                else:
                    reference_row = method_rows[asset["primary_sharedatlas_method_id"] if method == "conditioned" else method]
                reference = old_reference(reference_row)
                qa_path = control/"qplan"/f"{index:03d}.json"
                save(qa_path, {"index": index, "reference": reference})
                qa_inputs.update(reference["files"])
                qa_inputs[str(qa_path)] = digest(qa_path)
                jobs.append({"index": index, "dataset": dataset, "asset_id": asset_id, "method": method,
                    "plan": str(plan_path), "qa_plan": str(qa_path), "worker": str(worker_root/f"w{index:03d}")})
    if len(jobs) != 235:
        raise ValueError("Exactly235 method/asset attempts required")
    prefix = [(row["dataset"], row["asset_id"], row["method"]) for row in config["formal_prefix"]]
    ordered = sorted(jobs, key=lambda row: (prefix.index((row["dataset"], row["asset_id"], row["method"])) if (row["dataset"], row["asset_id"], row["method"]) in prefix else len(prefix), row["index"]))
    config.update(plans=ordered, count=235)
    save(control/"configuration.json", config)
    save(control/"lock.json", {"implementations": implementations, "snapshots": snapshots,
        "algorithm_inputs_by_plan": algorithm_inputs, "qa_reference_inputs": qa_inputs,
        "preparation_provenance_only": provenance_inputs, "configuration_sha256": digest(control/"configuration.json")})
    save(control/"progress.json", {"state": "prepared_awaiting_authorization", "algorithm_completed": 0, "qa_completed": 0, "total": 235})
    return control


def selection_key(row):
    return (max(1., float(row["linf_stretch"])), max(1., float(row["l2_stretch"])),
        float(row["sae_rgb255"]), float(row["flip_mean"]), -float(row["occupancy"]), str(row["id"]))


@contextmanager
def measured_hooks(pipeline, perf):
    previous = subprocess.run
    def tracked(command, **options):
        return perf.run_native(command, label="fixed_full_pipeline_subprocess", **options)
    subprocess.run = tracked
    try:
        yield
    finally:
        subprocess.run = previous


def certifier_runner(perf):
    def run(command, *, cwd, env, timeout, accepted_returncodes=(0,)):
        result = perf.run_native(command, cwd=cwd, env=env, timeout=timeout, check=False, label="fixed_native4")
        if result.returncode not in accepted_returncodes:
            raise subprocess.CalledProcessError(result.returncode, command)
    return run


def algorithm(control, plan_path, worker):
    from sharedatlas.standalone_perf_measurement_external import ExternalPerformanceSession
    from sharedatlas.paper_surface_metrics import load_obj, load_obj_uv_faces, load_rgb_texture, bake_layout_texture, save_rgb8
    from types import SimpleNamespace
    import numpy as np

    config, lock = load(control/"configuration.json"), load(control/"lock.json")
    if digest(plan_path) != lock["algorithm_inputs_by_plan"][str(plan_path)][str(plan_path)]:
        raise ValueError("Prepared algorithm plan changed")
    plan = load(plan_path)
    if worker.exists() or any(os.environ.get(name) != "2" for name in THREAD_ENV):
        raise ValueError("Fresh worker/env2 required; no retry/replay")
    worker.mkdir(parents=True)
    pipeline = importlib.import_module("sharedatlas.run_sota_dataset") if plan["method"] not in METHODS[:3] else None
    fingerprints = {Path(path).stem: value for path, value in lock["implementations"].items()}
    fingerprints["sharedatlas_eval"] = lock["implementations"][plan["executable"]]
    perf, rows, selected, error, certifier = ExternalPerformanceSession(sample_interval_s=.1, monitor_directory=worker/"monitor"), [], None, None, None
    try:
        with perf, measured_hooks(pipeline, perf):
            with perf.stage("raw_input_loading_and_preflight"):
                plan = load(plan_path)
                mesh, source_texture = Path(plan["mesh"]), Path(plan["source_texture"]) if plan["source_texture"] else None
                vertices, faces = load_obj(mesh)
                reference = SimpleNamespace(vertices=vertices, faces=faces, signal_vertices=vertices.copy(),
                    source_uv_faces=load_obj_uv_faces(mesh, len(faces)) if source_texture else None,
                    source_texture=load_rgb_texture(source_texture) if source_texture else None)
            if plan["method"] in METHODS[:3]:
                with perf.stage("native_baseline_and_ordinary_RGB8"):
                    specification = plan["initial_methods"][plan["method"]]
                    directory = worker/"o"/specification["id"]
                    directory.mkdir(parents=True)
                    command = [*specification["prefix"], "--output", str(directory/"metrics.json"), "--uv-output", str(directory/"uv.json"), "--diagnostic-output", str(directory/"validity.json")]
                    result = perf.run_native(command, cwd=ROOT, env=dict(os.environ), timeout=600,
                        check=False, label=specification["id"], capture_output=True, text=True)
                    save(directory/"native_execution.json", {"command": command, "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr})
                    if result.returncode not in (0, 2):
                        rows.append({"id": specification["id"], "status": "native_execution_failed",
                            "native_returncode": result.returncode, "native_error": result.stderr})
                    elif result.returncode or not load(directory/"metrics.json").get("valid"):
                        rows.append({"id": specification["id"], "status": "invalid", "native_returncode": result.returncode})
                    else:
                        document, native = load(directory/"uv.json"), load(directory/"metrics.json")
                        pixels, _ = bake_layout_texture(reference, np.asarray([face["uv"] for face in document["faces"]]),
                            document["atlas_width"], document["atlas_height"], 2, document)
                        save_rgb8(directory/"actual.png", pixels)
                        selected = {"id": specification["id"], "status": "ok", "uv_path": str(directory/"uv.json"), "png_path": str(directory/"actual.png"),
                            "stored_charts": native["canonical_chart_count"], "physical_charts": native["physical_chart_count"]}
                        rows.append(selected)
            else:
                if plan["method"] == "conditioned":
                    with perf.stage("prepare_private_native4_fixed_search_namespace"):
                        from sharedatlas.native_raster_gate import NativeRasterCertifier
                        from sharedatlas.native_certified_search import create_native_certified_search
                        validity = pipeline.source_parameterization_validity(worker/"o", mesh, Path(plan["executable"]),
                            repository=ROOT, environment=dict(os.environ), timeout=600, force=True, executable_sha256=fingerprints["sharedatlas_eval"])
                        if not validity.get("valid"):
                            raise ValueError("Declared source failed fresh validity preflight")
                        certifier = NativeRasterCertifier(executable=Path(plan["executable"]), repository=ROOT, environment=dict(os.environ),
                            timeout=600, diagnostic_root=worker/"g4/cache", runner=certifier_runner(perf))
                        namespace = create_native_certified_search(pipeline, certifier=certifier, mesh=mesh, diagnostic_root=worker/"g4/selectors")
                with perf.stage("all_native_candidates_RGB8_and_intrinsic_decision_quality"):
                    for specification in plan["initial_methods"].values():
                        method = {key: value for key, value in specification.items() if key != "prefix"}
                        rows.append(pipeline.method_result(worker/"o", method, mesh, None, specification["prefix"], repository=ROOT,
                            environment=dict(os.environ), timeout=600, force=True, input_resolution=plan["input_resolution"],
                            input_texture_texels=plan["input_texture_texels"], source_texture=source_texture,
                            sae_samples=200000, quality_render_size=512, implementation_fingerprints=fingerprints, protocol="paper-max-quality"))
                    if plan["method"] == "standalone":
                        admitted = [row for row in rows if row["status"] == "ok"]
                        selected = copy.deepcopy(min(admitted, key=selection_key)) if admitted else None
                    else:
                        selector = namespace.selectors["fixed_budget_quality_selection"]
                        selected = selector(rows)
                        if selected is not None and selected.get("status") != "ok":
                            rows.extend(namespace.generators["fixed_budget_axis_density_repair_candidates"](worker/"o", rows, mesh, None,
                                input_resolution=plan["input_resolution"], input_texture_texels=plan["input_texture_texels"], source_texture=source_texture,
                                sae_samples=200000, quality_render_size=512, implementation_fingerprints=fingerprints))
                            selected = selector(rows)
                    if selected and selected.get("status") == "ok":
                        selected = copy.deepcopy(selected)
                        selected["uv_path"] = str(Path(selected["provenance"]).parent/"uv.json")
                        selected["png_path"] = load(selected["quality_metrics"])["artifacts"]["atlas"]
            with perf.stage("store_actual_selected_output"):
                if selected and selected.get("status") == "ok":
                    shutil.copy2(selected["png_path"], worker/"selected.png")
                    selected["png_path"] = str(worker/"selected.png")
    except BaseException as failure:
        error = {"type": type(failure).__name__, "message": str(failure), "traceback": traceback.format_exc()}
    try:
        performance = perf.report()
    except Exception as failure:
        performance = {"measurement_complete": False, "runtime_seconds": None, "processes": [],
            "resource_error": f"{type(failure).__name__}: {failure}"}
    performance.update(peak_memory_mb=public_peak(performance), version=VERSION,
        construction_scope=config["construction_scope"], all_intrinsic_decision_quality_inside=True,
        common_final_QA_outside=True, old_outputs_read_for_construction=False,
        native4_attempts=certifier.attempts if certifier else [], error=error)
    if performance["peak_memory_mb"] is None:
        performance["measurement_complete"] = False
    save(worker/"performance.json", performance)
    save(worker/"outcome.json", {"selected": selected, "rows": rows, "error": error,
        "algorithm_completed": error is None or error["type"] == "TimeoutExpired",
        "declared_native_timeout": error is not None and error["type"] == "TimeoutExpired"})
    save(worker/"algorithm_finished.json", {"finished": True, "pid": os.getpid(), "algorithm_and_method_clock_ended": True,
        "output_hashing_deferred_until_all_algorithm_processes_exit": True})


def fixed_report(plan, metrics, stretch, certificate, document, charts):
    if document["atlas_width"] > plan["input_resolution"] or document["atlas_height"] > plan["input_resolution"]:
        raise ValueError("Actual UV/Pixels exceed the fixed allocation")
    budget = plan["input_resolution"] ** 2
    return {"status": "ok", "atlas_width": plan["input_resolution"], "atlas_height": plan["input_resolution"],
        "texture_texels": budget, "texture_texel_ratio": budget/plan["input_texture_texels"],
        "occupancy": certificate["unique_covered_pixels"]/budget,
        "l2_stretch": stretch["l2_stretch"], "linf_stretch": stretch["linf_stretch"],
        "sae_rgb255": metrics["sae"]["sae_rgb255"], "flip_mean": metrics["flip"]["mean"],
        "stored_charts": charts, "actual_uv_width": document["atlas_width"], "actual_uv_height": document["atlas_height"],
        "actual_stored_png_texels": document["atlas_width"]*document["atlas_height"]}


def metric_checks(actual, expected):
    return {key: abs(float(actual[key])-float(expected[key])) <= 1e-8+1e-9*abs(float(expected[key]))
        for key in ("l2_stretch", "linf_stretch", "texture_texels", "texture_texel_ratio", "sae_rgb255", "flip_mean", "occupancy")
        if key in expected}


def public_peak(performance):
    if performance.get("measurement_complete") is not True or not performance.get("processes"):
        return None
    runtime = performance.get("runtime_seconds")
    values = [performance.get("sampled_tree_peak_working_set_mib")]
    values.extend(row.get("native_peak_working_set_mib") for row in performance["processes"])
    if runtime is None or not math.isfinite(runtime) or runtime <= 0 or not all(value is not None and math.isfinite(value) and value > 0 for value in values):
        return None
    result = max(values)
    if not math.isclose(result, performance["peak_memory_mb"], rel_tol=0, abs_tol=1e-12):
        raise ValueError("Published peak does not equal sampled-tree/native floor maximum")
    return result


def face_identity(document):
    faces = sorted(document["faces"], key=lambda face: face["face"])
    if (document.get("repeat_groups") or document.get("merged_boundary_orbits")
            or [face["face"] for face in faces] != list(range(len(faces)))
            or any(face.get("canonical_face") != face["face"] for face in faces)):
        raise ValueError("The actual fixed output must preserve every physical/canonical face with no reuse or merging")


def allocation_gate(plan, document):
    resolution = plan["input_resolution"]
    if any(isinstance(document[key], bool) or not isinstance(document[key], int) or not 0 < document[key] <= resolution
           for key in ("atlas_width", "atlas_height")):
        raise ValueError("Actual UV/Pixels exceed or do not define the fixed allocation")


def certify_output(plan, selected, directory):
    import numpy as np
    from PIL import Image
    from sharedatlas.paper_surface_metrics import evaluate_surface_metrics
    from sharedatlas.paper_l2_stretch import l2_stretch, load_obj_face_uvs
    from sharedatlas.stored_texture import stored_texture_descriptor
    from sharedatlas.carved_lineage_qa import validate_native_certificate
    from tools.replay_external_baseline_performance import load_source_chart_topology, topology_sha256

    directory.mkdir(parents=True, exist_ok=False)
    uv, png = Path(selected["uv_path"]), Path(selected["png_path"])
    document = load(uv)
    face_identity(document)
    allocation_gate(plan, document)
    if document.get("texture_retiling") or document.get("stored_texture"):
        raise ValueError("Fixed-budget outputs use ordinary baking, not fitting/retiling")
    faces, partition = load_source_chart_topology(Path(plan["mesh"]))
    topology = topology_sha256(document, mesh_faces=faces, source_partition=partition, allow_implicit_identity=False, expected_chart_count=selected["stored_charts"])
    bound = copy.deepcopy(document)
    bound["stored_texture"] = stored_texture_descriptor(png, bound)
    bound_path, native_path = directory/"bound.json", directory/"native.json"
    save(bound_path, bound)
    native = subprocess.run([plan["executable"], "--mesh", plan["mesh"], "--gutter", "4", "--validate-packed-uv", str(bound_path),
        "--diagnostic-output", str(native_path)], cwd=ROOT, capture_output=True, text=True, timeout=600, check=False)
    save(directory/"native_execution.json", {"returncode": native.returncode, "stdout": native.stdout, "stderr": native.stderr})
    if native.returncode not in (0, 2) or not native_path.is_file():
        raise ValueError("Independent native check did not complete with its actual certificate")
    certificate = load(native_path)
    validate_native_certificate(certificate, gutter_px=4)
    if (certificate["atlas_width"] != document["atlas_width"] or certificate["atlas_height"] != document["atlas_height"]
            or certificate["triangle_count"] != len(document["faces"])
            or certificate["canonical_triangle_count"] != len(document["faces"])
            or certificate["chart_count"] != selected["stored_charts"]):
        raise ValueError("Native dimensions/face/chart count do not bind the actual output")
    stretch = l2_stretch(load_obj_face_uvs(Path(plan["mesh"])), document, plan["input_resolution"])
    metrics = evaluate_surface_metrics(Path(plan["mesh"]), bound_path, input_resolution=plan["input_resolution"],
        input_texture_texels=plan["input_texture_texels"], source_texture_path=Path(plan["source_texture"]) if plan["source_texture"] else None,
        repeat_manifest_path=None, sae_samples=200000, render_size=512, pixels_per_degree=67., padding=2,
        atlas_output=directory/"atlas.png", precomputed_unique_covered_pixels=certificate["unique_covered_pixels"])
    save(directory/"metrics.json", metrics)
    save(directory/"stretch.json", stretch)
    with Image.open(png) as image, Image.open(directory/"atlas.png") as reported:
        if image.mode != "RGB" or reported.mode != "RGB" or not np.array_equal(np.asarray(image), np.asarray(reported)):
            raise ValueError("Common final evaluation changed the actual measured output pixels")
    reported = fixed_report(plan, metrics, stretch, certificate, document, selected["stored_charts"])
    checks = metric_checks(reported, selected)
    if not all(checks.values()):
        raise ValueError(f"Actual final metrics differ from algorithm selection metrics: {checks}")
    return {"status": "ok", "selected": reported, "topology_sha256": topology,
        "actual_uv": str(uv), "actual_png": str(png), "actual_uv_sha256": digest(uv), "actual_png_sha256": digest(png),
        "algorithm_vs_common_QA_checks": checks}


def same_actual_output(plan, uv, png, other_uv, other_png):
    import numpy as np
    from PIL import Image
    from sharedatlas.stored_texture import geometry_sha256
    from tools.replay_external_baseline_performance import topology_sha256, load_source_chart_topology
    actual, other = load(uv), load(other_uv)
    face_identity(actual)
    mesh_faces, partition = load_source_chart_topology(Path(plan["mesh"]))
    same_topology = topology_sha256(actual, mesh_faces=mesh_faces, source_partition=partition) == topology_sha256(
        other, mesh_faces=mesh_faces, source_partition=partition, allow_implicit_identity=True)
    with Image.open(png) as a, Image.open(other_png) as b:
        same_pixels = a.mode == b.mode == "RGB" and np.array_equal(np.asarray(a), np.asarray(b))
    return {"actual_geometry_equal": geometry_sha256(actual) == geometry_sha256(other),
        "physical_chart_partition_equal": same_topology, "all_actual_rgb8_pixels_equal": same_pixels}


def independent_envelope(control, plan, outcome, directory):
    pipeline = importlib.import_module("sharedatlas.run_sota_dataset")
    rows = []
    configuration = load(control/"configuration.json")
    for identity in METHODS[:3]:
        internal = next(row for row in outcome["rows"] if row["id"] == identity)
        if internal["status"] != "ok":
            rows.append({"id": identity, "status": internal["status"]})
            continue
        selected = {**internal, "uv_path": str(Path(internal["provenance"]).parent/"uv.json"),
            "png_path": load(internal["quality_metrics"])["artifacts"]["atlas"]}
        entry = next(row for row in configuration["plans"] if row["dataset"] == plan["dataset"]
            and row["asset_id"] == plan["asset_id"] and row["method"] == identity)
        cache_path = control/"q"/f"{entry['index']:03d}.json"
        cache = load(cache_path) if cache_path.is_file() else {"status": "not_independently_available"}
        if cache["status"] == "ok" and all(same_actual_output(plan, selected["uv_path"], selected["png_path"], cache["actual_uv"], cache["actual_png"]).values()):
            actual = cache["selected"]
            proof = {"independent_baseline_job": entry["index"], "exact_actual_geometry_partition_and_pixels": True}
        else:
            checked = certify_output(plan, selected, directory/identity)
            actual, proof = checked["selected"], {"fresh_separate_common_QA": checked}
        if not all(metric_checks(actual, internal).values()):
            raise ValueError("Intrinsic baseline envelope metrics differ from independent actual-output evidence")
        rows.append({"id": identity, **actual})
        save(directory/f"{identity}_binding.json", proof)
    return rows, pipeline


def evaluate(control, entry):
    directory = control/"q"/f"{entry['index']:03d}"
    plan, reference = load(entry["plan"]), load(entry["qa_plan"])["reference"]
    worker = Path(entry["worker"])
    result = {**entry, "status": "no_valid_selected_output", "old_status": reference["status"], "old_metrics_reused": False,
        "measurement_complete": False, "runtime_seconds": None, "peak_memory_mib": None}
    try:
        performance = load(worker/"performance.json")
        result.update(runtime_seconds=performance.get("runtime_seconds"), peak_memory_mib=performance.get("peak_memory_mb"),
            measurement_complete=performance.get("measurement_complete", False), new_performance=str(worker/"performance.json"))
    except Exception as failure:
        result["performance_error"] = f"{type(failure).__name__}: {failure}"
    try:
        outcome = load(worker/"outcome.json")
        selected = outcome["selected"]
        if not outcome["algorithm_completed"] or not selected or selected.get("status") != "ok":
            result["algorithm_outcome"] = outcome
            return result
        uv, png = Path(selected["uv_path"]), Path(selected["png_path"])
        checked = certify_output(plan, selected, directory)
        result.update(checked)
        reported = checked["selected"]
        if plan["method"] == "conditioned":
            independent, pipeline = independent_envelope(control, plan, outcome, directory/"envelope")
            guard = pipeline.dominance_guard_checks(independent, reported)
            save(directory/"fresh_envelope_checks.json", {"baselines": independent, "quality_pass": guard[0], "storage_pass": guard[1]})
            if guard != (True, True):
                raise ValueError("Actual fixed output fails its independently bound fresh envelope")
        if reference["status"] == "ok" and reference.get("uv") and reference.get("png"):
            hashes(reference["files"])
            checks = metric_checks(reported, reference["old_row"])
            result["old_semantic_proof"] = {**same_actual_output(plan, uv, png, reference["uv"], reference["png"]), "quality_storage_checks": checks}
            result["old_metrics_reused"] = all((result["old_semantic_proof"][key] for key in
                ("actual_geometry_equal", "physical_chart_partition_equal", "all_actual_rgb8_pixels_equal"))) and all(checks.values())
        result["same_new_output_complete_cost_binding"] = {str(path): digest(path) for path in (uv, png, worker/"performance.json")}
    except Exception as failure:
        result.update(status="final_qa_failed", error=f"{type(failure).__name__}: {failure}", traceback=traceback.format_exc())
    return result


def algorithm_sanity(entry):
    """Scalar/schema only; no hashing, rendering or QA during active timings."""
    try:
        worker = Path(entry["worker"])
        outcome, performance = load(worker/"outcome.json"), load(worker/"performance.json")
        if (not load(worker/"algorithm_finished.json")["finished"] or not outcome["algorithm_completed"]
                or performance.get("measurement_complete") is not True
                or not performance.get("processes")
                or not all(isinstance(performance.get(key), (int, float)) and math.isfinite(performance[key]) and performance[key] >= 0
                    for key in ("runtime_seconds", "peak_memory_mb"))):
            raise ValueError("Algorithm/controller or resource measurement did not complete")
        if not isinstance(outcome["rows"], list):
            raise ValueError("Missing native candidate-status records")
        return {"passed": True, "status": "completed_or_declared_construction_failure"}
    except Exception as failure:
        return {"passed": False, "status": "controller_or_instrumentation_failure", "error": f"{type(failure).__name__}: {failure}"}


def aggregate(rows):
    valid = [row for row in rows if row["status"] == "ok"]
    def measured_cost(row):
        return row.get("measurement_complete") is True and all(isinstance(row.get(key), (int, float))
            and math.isfinite(row[key]) and row[key] > 0 for key in ("runtime_seconds", "peak_memory_mib"))
    measured = [row for row in rows if measured_cost(row)]
    valid_measured = [row for row in valid if measured_cost(row)]
    return {"attempted_n": sum(row["status"] != "not_run_after_systemic_failure" for row in rows), "planned_n": len(rows),
        "valid_n": len(valid), "complete_measurement_n": len(measured), "valid_complete_measurement_n": len(valid_measured),
        "status_counts": {status: sum(row["status"] == status for row in rows) for status in sorted({row["status"] for row in rows})},
        "quality_storage_means": {key: statistics.mean(max(1., row["selected"][key]) if key in ("l2_stretch", "linf_stretch") else row["selected"][key] for row in valid)
            for key in ("l2_stretch", "linf_stretch", "texture_texel_ratio", "texture_texels", "sae_rgb255", "flip_mean", "occupancy")} if valid else None,
        "runtime_seconds": statistics.mean(row["runtime_seconds"] for row in valid_measured) if valid and len(valid) == len(valid_measured) else None,
        "peak_memory_mib": statistics.mean(row["peak_memory_mib"] for row in valid_measured) if valid and len(valid) == len(valid_measured) else None,
        "runtime_seconds_all_attempts": statistics.mean(row["runtime_seconds"] for row in measured) if rows and len(measured) == len(rows) else None,
        "peak_memory_mib_all_attempts": statistics.mean(row["peak_memory_mib"] for row in measured) if rows and len(measured) == len(rows) else None,
        "old_semantic_exact_n": sum(row.get("old_metrics_reused", False) for row in valid)}


def run(control, authorization):
    config, lock = load(control/"configuration.json"), load(control/"lock.json")
    checked(config)
    auth = load(authorization)
    if not auth.get("root_approved") or auth.get("configuration_sha256") != digest(control/"configuration.json") or auth.get("lock_sha256") != digest(control/"lock.json"):
        raise ValueError("Root hash-bound authorization required")
    if (control/"started.json").exists():
        raise FileExistsError("Already started; never duplicate or retry the cohort")
    hashes({**lock["implementations"], **lock["snapshots"], **lock["preparation_provenance_only"]})
    for inputs in lock["algorithm_inputs_by_plan"].values():
        hashes(inputs)
    save(control/"started.json", {"pid": os.getpid(), "command": sys.argv, "total": 235, "single_launch": True})
    environment = dict(os.environ, PYTHONPATH=str(ROOT/"python"), **dict.fromkeys(THREAD_ENV, "2"))
    results, halted = [], False
    def execute(entry):
        log = control/"logs"/f"a{entry['index']:03d}.log"
        with log.open("x", encoding="utf-8") as stream:
            completed = subprocess.run([sys.executable, "-B", "-m", MODULE, "algorithm", "--control", str(control),
                "--plan", entry["plan"], "--worker", entry["worker"]], cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        return {**entry, "returncode": completed.returncode, "log": str(log)}
    remaining = list(config["plans"])
    prefix_ids = {entry["index"] for entry in remaining[:2]}
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {}
        for _ in range(2):
            entry = remaining.pop(0)
            pending[pool.submit(execute, entry)] = entry
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                entry = pending.pop(future)
                try:
                    record = future.result()
                    record["sanity"] = algorithm_sanity(entry)
                except Exception as failure:
                    record = {**entry, "sanity": {"passed": False, "error": f"{type(failure).__name__}: {failure}"}}
                halted |= not record["sanity"]["passed"]
                results.append(record)
                prefix_ids.discard(entry["index"])
            if not halted and not prefix_ids:
                while len(pending) < 2 and remaining:
                    entry = remaining.pop(0)
                    pending[pool.submit(execute, entry)] = entry
            atomic(control/"progress.json", {"state": "halt_requested_waiting_inflight" if halted else "algorithms_running",
                "algorithm_completed": len(results), "qa_completed": 0, "total": 235,
                "remaining_not_scheduled": len(remaining), "systemic_failure": halted})
    not_run = {entry["index"] for entry in remaining}
    save(control/"all_algorithms_terminated.json", {"count": len(results), "all_algorithm_processes_exited": True,
        "systemic_failure_halt": halted, "results": results, "not_run": remaining})
    # No heavy hashing, image read, renderer or final QA before this barrier.
    hashes({**lock["implementations"], **lock["snapshots"], **lock["qa_reference_inputs"], **lock["preparation_provenance_only"]})
    for inputs in lock["algorithm_inputs_by_plan"].values():
        hashes(inputs)
    for entry in config["plans"]:
        worker = Path(entry["worker"])
        if worker.is_dir():
            save(worker/"frozen_manifest.json", {"artifacts": {str(path): digest(path) for path in worker.rglob("*") if path.is_file()}})
    qa_results = []
    for entry in sorted(config["plans"], key=lambda row: row["index"]):
        result_path = control/"q"/f"{entry['index']:03d}.json"
        log = control/"logs"/f"q{entry['index']:03d}.log"
        if entry["index"] in not_run:
            save(result_path, {**entry, "status": "not_run_after_systemic_failure", "measurement_complete": False})
        else:
            with log.open("x", encoding="utf-8") as stream:
                completed = subprocess.run([sys.executable, "-B", "-m", MODULE, "evaluate", "--control", str(control),
                    "--plan", entry["plan"]], cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
            if completed.returncode or not result_path.exists():
                performance_path = Path(entry["worker"])/"performance.json"
                performance = load(performance_path) if performance_path.is_file() else {}
                save(result_path, {**entry, "status": "qa_execution_failed", "log": str(log),
                    "measurement_complete": performance.get("measurement_complete", False),
                    "runtime_seconds": performance.get("runtime_seconds"), "peak_memory_mib": performance.get("peak_memory_mb")})
        qa_results.append(load(result_path))
        atomic(control/"progress.json", {"state": "serial_common_QA", "algorithm_completed": len(results), "qa_completed": len(qa_results), "total": 235})
    aggregates = {}
    for dataset in config["datasets"]:
        aggregates[dataset] = {}
        for method in METHODS:
            attempted = [row for row in qa_results if row["dataset"] == dataset and row["method"] == method]
            aggregates[dataset][method] = aggregate(attempted)
    save(control/"summary.json", {"version": VERSION, "planned_n": 235, "attempted_n": len(results), "all_attempts_preserved": True,
        "systemic_failure_halt": halted,
        "datasets": aggregates, "results": qa_results, "old_and_table2_files_modified": False})
    atomic(control/"progress.json", {"state": "halted_systemic_failure_frozen" if halted else "completed_frozen",
        "algorithm_completed": len(results), "qa_completed": 235, "total": 235})
    save(control/"frozen_manifest.json", {"artifacts": {str(path): digest(path) for path in control.rglob("*") if path.is_file()
        and path.name not in ("progress.json", "progress.tmp", "frozen_manifest.json")}, "worker_manifests": {
        entry["worker"]: digest(Path(entry["worker"])/"frozen_manifest.json") for entry in config["plans"] if (Path(entry["worker"])/"frozen_manifest.json").is_file()}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "algorithm", "evaluate"))
    parser.add_argument("--config", type=Path, default=ROOT/"configs/fixed_budget_full47_v1.json")
    parser.add_argument("--control", type=Path, default=ROOT/"build/experiments/fixed_budget_full47_v1")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--authorization", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(args.config.resolve()))
    elif args.command == "run":
        run(args.control.resolve(), args.authorization.resolve())
    elif args.command == "algorithm":
        algorithm(args.control.resolve(), args.plan.resolve(), args.worker.resolve())
    else:
        configuration = load(args.control/"configuration.json")
        entry = next(row for row in configuration["plans"] if row["plan"] == str(args.plan))
        result = evaluate(args.control, entry)
        save(args.control/"q"/f"{entry['index']:03d}.json", result)


if __name__ == "__main__":
    main()
