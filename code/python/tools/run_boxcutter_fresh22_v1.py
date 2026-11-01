"""Fresh BoxCutter standalone construction using the frozen s25a algorithm.

The private copy changes cohort administration only. All geometry, density,
fitting, packing, native validation, RGB8 construction and selection functions
remain identical to the audited Sketchfab implementation. Whole-cohort hashes
are verified before and after the algorithm barrier, never during another
worker's measured algorithm. Common final QA is serial after all algorithms.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]
CONTROL = ROOT / "build/experiments/b22f1"
SOURCE = ROOT / "python/tools/run_sketchfab_standalone_cohort_accelerated.py"
SOURCE_SHA = "454374c3343793e15cbc8b28c494100536ba8944524839b3dc62e52256d13b07"
MODULE = "tools.run_boxcutter_fresh22_v1"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def atomic(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class AdministrativeCopy(ast.NodeTransformer):
    """Keep all numerical loops; admit the dataset's procedural appearance."""
    def __init__(self):
        self.counts = {"optional_source_texture": 0, "integrity_barrier": 0}

    def visit_FunctionDef(self, node):
        if node.name == "algorithm":
            body = []
            for statement in node.body:
                if (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
                        and isinstance(statement.value.func, ast.Name)
                        and statement.value.func.id == "assert_hashes"):
                    self.counts["integrity_barrier"] += 1
                    continue
                body.append(statement)
            node.body = body
        return self.generic_visit(node)

    def visit_Call(self, node):
        if (isinstance(node.func, ast.Name) and node.func.id == "Path"
                and len(node.args) == 1 and isinstance(node.args[0], ast.Subscript)
                and isinstance(node.args[0].value, ast.Name) and node.args[0].value.id == "plan"
                and isinstance(node.args[0].slice, ast.Constant)
                and node.args[0].slice.value == "source_texture"):
            self.counts["optional_source_texture"] += 1
            return ast.copy_location(ast.IfExp(
                ast.Call(ast.Attribute(ast.Name("plan", ast.Load()), "get", ast.Load()),
                         [ast.Constant("source_texture")], []), node, ast.Constant(None)), node)
        return self.generic_visit(node)


def private_algorithm():
    if digest(SOURCE) != SOURCE_SHA:
        raise ValueError("Frozen s25a source changed; refuse to guess a replacement")
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    transform = AdministrativeCopy()
    tree = transform.visit(tree)
    ast.fix_missing_locations(tree)
    if transform.counts != {"optional_source_texture": 3, "integrity_barrier": 2}:
        raise ValueError(f"Unreviewed administrative AST shape: {transform.counts}")
    module = ModuleType("_fresh22_private_s25a")
    module.__file__ = str(SOURCE)
    sys.modules[module.__name__] = module
    exec(compile(tree, str(SOURCE) + ":fresh22-administration-only", "exec"), module.__dict__)
    module.MODULE = MODULE
    module.IMPLEMENTATIONS = (*module.IMPLEMENTATIONS,
                             "python/tools/run_boxcutter_fresh22_v1.py",
                             "python/tests/test_boxcutter_fresh22_v1.py")
    return module


def prepare():
    if CONTROL.exists():
        raise FileExistsError("Fresh22 control exists; never prepare or restart twice")
    config = load(ROOT / "configs/sketchfab_standalone25_accelerated_v1.json")
    config.update(study_version="boxcutter-fresh22-s25a-algorithm-v1",
                  dataset_id="boxcutter67", output_root="build/experiments/b22f1",
                  fixed_input="build/experiments/standalone_corpora_v1/boxcutter67/fixed_1024/dataset_results.json")
    # Only these administrative fields differ from the frozen Sketchfab recipe.
    config["administrative_policy"] = {
        "algorithm_source_sha256": SOURCE_SHA,
        "measured_algorithms_finish_before_common_QA": True,
        "integrity_hashes_at_cohort_barriers": True,
        "no_old_fitted_proposals_or_pixels": True,
        "no_retry_or_parameter_relaxation": True,
        "disk_reserve_bytes": 6 * 1024**3,
    }
    source_config = ROOT / "configs/boxcutter_fresh22_s25a_v1.json"
    save(source_config, config)
    module = private_algorithm()
    module.checked_config(config)
    fixed_path, definition_path = ROOT / config["fixed_input"], ROOT / config["cohort_definition"]
    fixed, definition = load(fixed_path), load(definition_path)
    expected = sorted(next(d["source_valid_assets"] for d in definition["datasets"] if d["id"] == "boxcutter67"))
    observed = [a["id"] for a in fixed["assets"] if a.get("input_validity", {}).get("valid") is True]
    if len(expected) != 22 or sorted(observed) != expected or len(set(observed)) != 22:
        raise ValueError("Exactly the predeclared22 valid BoxCutter inputs are required")
    if fixed.get("experiment", {}).get("standalone_no_external_oracles") is not True:
        raise ValueError("Independent own-integer input provenance is required")
    CONTROL.mkdir(parents=True, exist_ok=False)
    for name in ("p", "w", "q", "logs", "snapshot"):
        (CONTROL / name).mkdir(exist_ok=False)
    watched = {str(p): digest(p) for p in (source_config, fixed_path, definition_path)}
    plans = []
    for index, asset_id in enumerate(expected):
        asset = next(a for a in fixed["assets"] if a["id"] == asset_id)
        mesh = Path(asset["mesh"]).resolve()
        common = asset["common_input"]
        if digest(mesh) != common["source_obj_sha256"]:
            raise ValueError("Original raw mesh changed")
        texture = Path(common["source_texture"]).resolve() if common.get("source_texture") else None
        if texture and digest(texture) != common["source_texture_sha256"]:
            raise ValueError("Original source texture changed")
        watched[str(mesh)] = digest(mesh)
        if texture:
            watched[str(texture)] = digest(texture)
        anchors = []
        for method_id in module.OWN_METHODS:
            rows = [row for row in asset["methods"] if row["id"] == method_id]
            if len(rows) != 1 or rows[0].get("status") != "ok":
                raise ValueError("Two original own integer recipes required per input")
            provenance_path = Path(rows[0]["provenance"]).resolve()
            provenance = load(provenance_path)
            command = module.validated_native_command(provenance)
            if (provenance.get("repeat_manifest_sha256", "missing") is not None
                    or any(flag in command for flag in ("--repeat-manifest", "--reuse", "--merge"))
                    or Path(command[command.index("--mesh") + 1]).resolve() != mesh
                    or provenance["mesh_sha256"] != digest(mesh)
                    or int(command[command.index("--resolution") + 1]) != int(asset["input_resolution"])
                    or provenance["implementations"]["sharedatlas_eval"] != digest(ROOT / "build_fill/sharedatlas_eval.exe")):
                raise ValueError("Raw integer command or source implementation mismatch")
            watched[str(provenance_path)] = digest(provenance_path)
            anchors.append({"method_id": method_id, "command": command,
                            "provenance": str(provenance_path), "provenance_sha256": digest(provenance_path)})
        plan = {"asset_id": asset_id, "index": index, "mesh": str(mesh), "mesh_sha256": digest(mesh),
                "source_texture": str(texture) if texture else None,
                "source_texture_sha256": digest(texture) if texture else None,
                "input_resolution": int(asset["input_resolution"]),
                "input_texture_texels": int(asset["input_texture_texels"]), "anchors": anchors,
                "configuration": str(CONTROL / "configuration.json"), "external_baseline_inputs": [],
                "old_compact_or_quality_metrics_read_for_selection": False}
        path = CONTROL / "p" / f"{index:02d}.json"
        save(path, plan)
        watched[str(path)] = digest(path)
        plans.append({"asset_id": asset_id, "index": index, "plan": str(path)})
    config.update(asset_ids=expected, plans=plans,
        performance_scope="fresh raw own integer anchors, common uniform density generation/fitting/packing/native validation/selection/actualRGB8; common finalQA and integrity hashing excluded",
        appearance_input="continuous proceduralRGB for BoxCutter; same fitting algorithm and numerical budgets as frozen s25a")
    save(CONTROL / "configuration.json", config)
    watched[str(CONTROL / "configuration.json")] = digest(CONTROL / "configuration.json")
    implementations, snapshots = {}, {}
    for index, relative in enumerate(module.IMPLEMENTATIONS):
        source = ROOT / relative
        target = CONTROL / "snapshot" / f"{index:02d}_{source.name}"
        shutil.copy2(source, target)
        implementations[str(source)] = digest(source)
        snapshots[str(target)] = digest(target)
    save(CONTROL / "lock.json", {"watched_inputs": watched, "implementations": implementations,
        "snapshots": snapshots, "asset_ids": expected})
    save(CONTROL / "progress.json", {"state": "prepared", "completed": 0, "total": 22})
    return CONTROL


def check_lock(root):
    module = private_algorithm()
    lock = load(root / "lock.json")
    module.assert_hashes({**lock["watched_inputs"], **lock["implementations"], **lock["snapshots"]})
    return module


def algorithm(root, plan, worker):
    # Each input/implementation was hash-checked before scheduling any clock.
    # Recheck this worker's raw inputs before its clock, not the whole cohort.
    p = load(plan)
    if digest(p["mesh"]) != p["mesh_sha256"] or (p.get("source_texture") and digest(p["source_texture"]) != p["source_texture_sha256"]):
        raise ValueError("This worker's raw input changed")
    private_algorithm().algorithm(plan, worker, root)


def evaluate(root, plan, worker, result):
    from sharedatlas.native_raster_gate import NativeRasterCertifier
    from sharedatlas.paper_l2_stretch import l2_stretch, load_obj_face_uvs
    from sharedatlas.stored_texture import stored_texture_descriptor
    module = private_algorithm()
    reported = module.evaluate(plan, worker, result, root)
    if reported.get("selected") is None:
        return reported
    p = load(plan)
    selected = reported["selected"]
    uv = Path(selected["uv_path"])
    document = load(uv)
    document["stored_texture"] = stored_texture_descriptor(worker / "selected.png", document)
    directory = result.with_suffix("") / "independent_native4"
    directory.mkdir(parents=True, exist_ok=False)
    bound = directory / "actual_uv_rgb8.json"
    save(bound, document)
    def native_runner(command, *, cwd, env, timeout, accepted_returncodes):
        completed = subprocess.run(command, cwd=cwd, env=env, timeout=timeout,
                                   capture_output=True, text=True, check=False)
        if completed.returncode not in accepted_returncodes:
            raise RuntimeError(f"Native final QA failed: {completed.returncode}")
        return completed

    gate = NativeRasterCertifier(executable=ROOT / "build_fill/sharedatlas_eval.exe",
        repository=ROOT, environment=dict(os.environ), timeout=600,
        diagnostic_root=directory / "cache", runner=native_runner)
    certificate = gate(bound, mesh=Path(p["mesh"]), gutter=4)
    if not certificate.accepted:
        raise ValueError(f"Independent actual-output native4 failure: {certificate.status}")
    actual = l2_stretch(load_obj_face_uvs(Path(p["mesh"])), document, p["input_resolution"])
    tolerance = load(root / "configuration.json")["stretch_tolerance"]
    if actual["l2_stretch"] > 1.55 + tolerance or actual["linf_stretch"] > 3 + tolerance:
        raise ValueError("Independent actual-output stretch failure")
    original_faces = load_obj_face_uvs(Path(p["mesh"]))
    identities = sorted(int(face["face"]) for face in document["faces"])
    if identities != list(range(len(original_faces))) or any(
            face.get("canonical_face", face["face"]) != face["face"] for face in document["faces"]):
        raise ValueError("Original physical face identity/one-to-one correspondence failure")
    config = load(root / "configuration.json")
    singular = module.source_jacobian_singular_values(original_faces, document, p["input_resolution"])
    if float(singular.max()) > config["source_density_cap"] + 1e-7:
        raise ValueError("Independent source-density cap failure")
    native = certificate.certificate
    assert native is not None
    area = int(document["atlas_width"]) * int(document["atlas_height"])
    if area != selected["texture_texels"] or abs(native["unique_covered_pixels"] / area - selected["occupancy"]) > 1e-12:
        raise ValueError("Independent actual WH/native coverage differs from selected record")
    for key in ("l2_stretch", "linf_stretch"):
        if abs(float(actual[key]) - float(selected[key])) > 1e-8:
            raise ValueError("Independent stretch differs from selected record")
    reported.update(quality_accepted=True, independent_native4={"certificate": str(certificate.certificate_path),
        "binding": str(certificate.binding_path), "cache_key": certificate.cache_key},
        independently_measured_stretch=actual, final_uv_sha256=digest(uv),
        final_rgb8_sha256=digest(worker / "selected.png"))
    save(result.with_name(result.stem + "_independent.json"), reported)
    return reported


def environment():
    result = dict(os.environ, PYTHONPATH=str(ROOT / "python"), PYTHONUNBUFFERED="1")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        result[name] = "2"
    return result


def child(root, entry, action):
    worker = root / "w" / f"{entry['index']:02d}"
    command = [sys.executable, "-B", "-m", MODULE, action, "--root", str(root),
               "--plan", entry["plan"], "--worker", str(worker)]
    if action == "evaluate":
        command += ["--result", str(root / "q" / f"{entry['index']:02d}.json")]
    with (root / "logs" / f"{entry['index']:02d}_{action}.log").open("x", encoding="utf-8") as stream:
        completed = subprocess.run(command, cwd=ROOT, env=environment(), stdout=stream,
                                   stderr=subprocess.STDOUT, check=False)
    return {**entry, "worker": str(worker), "returncode": completed.returncode}


def run(root):
    module = check_lock(root)
    if root != CONTROL or (root / "coordinator_started.json").exists():
        raise ValueError("Run exactly once in the declared fresh root")
    authorization = load(root / "execution_authorization.json")
    if (authorization.get("configuration_sha256") != digest(root / "configuration.json")
            or authorization.get("lock_sha256") != digest(root / "lock.json")
            or authorization.get("controller_sha256") != digest(Path(__file__))
            or authorization.get("attempts") != 22
            or authorization.get("cpu_released") is not True):
        raise ValueError("Hash-bound single execution authorization is missing or differs")
    config = load(root / "configuration.json")
    save(root / "coordinator_started.json", {"pid": os.getpid(), "started_unix": time.time(),
        "command": sys.argv, "workers": 2, "algorithms_before_common_QA": True})
    status = {entry["asset_id"]: "pending" for entry in config["plans"]}
    mutex, failed = threading.Lock(), threading.Event()

    def work(entry):
        if failed.is_set():
            return {**entry, "returncode": None, "state": "not_started_after_infrastructure_failure"}
        if shutil.disk_usage(ROOT).free < 6 * 1024**3:
            failed.set()
            return {**entry, "returncode": None, "state": "disk_reserve_blocked"}
        with mutex:
            status[entry["asset_id"]] = "algorithm_running"
            atomic(root / "progress.json", {"state": "algorithms_running", "assets": status,
                "completed": sum(s == "algorithm_frozen" for s in status.values()), "total": 22})
        result = child(root, entry, "algorithm")
        if result["returncode"]:
            failed.set()
        result["state"] = "algorithm_frozen" if result["returncode"] == 0 else "algorithm_failed"
        with mutex:
            status[entry["asset_id"]] = result["state"]
            atomic(root / "progress.json", {"state": "algorithms_running", "assets": status,
                "completed": sum(s == "algorithm_frozen" for s in status.values()), "total": 22})
        return result

    algorithms = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in as_completed([pool.submit(work, entry) for entry in config["plans"]]):
            algorithms.append(future.result())
    algorithms.sort(key=lambda x: x["index"])
    save(root / "algorithm_phase.json", {"all_clocks_ended": True, "attempts": algorithms})
    if failed.is_set():
        atomic(root / "progress.json", {"state": "halted_preserved_requires_review", "attempts": algorithms})
        raise RuntimeError("An algorithm/instrumentation/disk failure halted new scheduling; no retry")
    check_lock(root)
    results = []
    for entry in algorithms:
        atomic(root / "progress.json", {"state": "serial_common_QA", "completed": len(results), "total": 22})
        execution = child(root, entry, "evaluate")
        if execution["returncode"]:
            execution["state"] = "final_qa_failed"
        else:
            original = root / "q" / f"{entry['index']:02d}.json"
            independent = original.with_name(original.stem + "_independent.json")
            evidence = load(independent if independent.exists() else original)
            execution.update(state=evidence["state"], verification=evidence)
        save(root / "q" / f"{entry['index']:02d}_execution.json", execution)
        results.append(execution)
    summary = module.aggregate(root, results)
    accepted = [r["verification"]["selected"] for r in results
                if r.get("verification", {}).get("quality_accepted") is True]
    performance_reports = [load(Path(r["worker"]) / "performance.json") for r in results]
    measured_accepted = [row for row in accepted if row.get("runtime_seconds") is not None
                         and row.get("peak_memory_mb") is not None]
    save(root / "final_counts_and_means.json", {
        "attempted": 22, "accepted": len(accepted),
        "complete_measurements": sum(p.get("measurement_complete") is True for p in performance_reports),
        "accepted_means": {key: sum(row[key] for row in accepted) / len(accepted) for key in (
            "texture_texels", "texture_texel_ratio", "l2_stretch", "linf_stretch", "sae_rgb255", "flip_mean",
            "occupancy")} if accepted else None,
        "measured_accepted": len(measured_accepted),
        "accepted_measured_cost_means": {key: sum(row[key] for row in measured_accepted) / len(measured_accepted)
            for key in ("runtime_seconds", "peak_memory_mb")} if measured_accepted else None,
        "all_attempt_mean_seconds": sum(p["runtime_seconds"] for p in performance_reports) / 22
            if all(p.get("runtime_seconds") is not None for p in performance_reports) else None,
        "old_outputs_or_costs_reassigned": False})
    atomic(root / "progress.json", {"state": "completed_frozen", "completed": 22, "total": 22,
        "accepted": len(accepted), "original_aggregate": summary["all_complete"]})
    save(root / "completion_manifest.json", {"artifacts": {
        str(path.resolve()): digest(path) for path in root.rglob("*")
        if path.is_file() and path.name not in ("progress.json", "completion_manifest.json")},
        "algorithm_source_sha256": SOURCE_SHA, "all_22_attempts_retained": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "algorithm", "evaluate"))
    parser.add_argument("--root", type=Path, default=CONTROL)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    if args.root.resolve() != CONTROL:
        raise ValueError("Only the fresh declared b22f1 root is writable")
    if args.action in ("algorithm", "evaluate"):
        plan = load(args.plan)
        expected_plan = CONTROL / "p" / f"{plan['index']:02d}.json"
        expected_worker = CONTROL / "w" / f"{plan['index']:02d}"
        if args.plan.resolve() != expected_plan or args.worker.resolve() != expected_worker:
            raise ValueError("Worker and plan must have the exact declared root/index")
        if args.action == "evaluate" and args.result.resolve() != CONTROL / "q" / f"{plan['index']:02d}.json":
            raise ValueError("Common QA must write the exact declared result path")
    if args.action == "prepare":
        print(prepare(), flush=True)
    elif args.action == "run":
        run(args.root.resolve())
    elif args.action == "algorithm":
        algorithm(args.root.resolve(), args.plan.resolve(), args.worker.resolve())
    else:
        evaluate(args.root.resolve(), args.plan.resolve(), args.worker.resolve(), args.result.resolve())


if __name__ == "__main__":
    main()
