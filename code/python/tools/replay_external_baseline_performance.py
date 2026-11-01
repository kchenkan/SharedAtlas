"""Remeasure baseline construction only when frozen outputs replay exactly.

The fresh algorithm process runs the original native command with a current
evaluator, then constructs its ordinary RGB8 texture. It never loads old UVs or
images. A separate process verifies geometry, face/canonical correspondence,
chart partitions, dimensions and every stored RGB8 pixel. Raw file SHA and byte
equality are retained as diagnostics, not required across serialization codecs.
No quality metric or old publication result is overwritten or reoptimized.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from types import SimpleNamespace
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
VERSION = "same-output-external-baseline-construction-performance-v1"
OLD_BINARY = "5a412af58fa309a812449044db288bfaeeac815f801684155818470eb94b4c9e"
METHODS = {"chameleon_reference": "chameleon-reference",
           "fastatlas_official_shader_port": "fastatlas-official-shader",
           "xatlas_official": "xatlas-common"}
IMPLEMENTATIONS = ("python/tools/replay_external_baseline_performance.py",
    "python/sharedatlas/standalone_perf_measurement_external.py",
    "python/sharedatlas/standalone_perf_measurement.py",
    "python/sharedatlas/paper_surface_metrics.py", "python/sharedatlas/stored_texture.py",
    "python/sharedatlas/render_textured_model.py", "build_fill/sharedatlas_eval.exe")
THREAD_ENV = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS")
OUTER_WORKERS = 2
BLAS_THREADS_PER_WORKER = 2


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def assert_hashes(values: dict[str, str]) -> None:
    for path, expected in values.items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Frozen baseline input or implementation changed: {path}")


def _edge_partition(mesh_faces: list[list[int]], edge_values: list[list[Any]]) -> list[list[int]]:
    """Join only shared physical edges with identical values at both ends."""
    parent = list(range(len(mesh_faces)))

    def find(value):
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    edges: dict[tuple[int, int], list[tuple[int, Any, Any]]] = {}
    for face_id, (vertices, values) in enumerate(zip(mesh_faces, edge_values, strict=True)):
        for corner in range(3):
            other = (corner + 1) % 3
            a, b = vertices[corner], vertices[other]
            if a == b:
                raise ValueError("Zero-length physical edge in chart proof")
            low, high = (values[corner], values[other]) if a < b else (values[other], values[corner])
            uses = edges.setdefault((min(a, b), max(a, b)), [])
            uses.append((face_id, low, high))
            if len(uses) > 2:
                raise ValueError("Nonmanifold physical edge in chart proof")
    for uses in edges.values():
        if len(uses) == 2 and uses[0][1:] == uses[1][1:]:
            parent[find(uses[0][0])] = find(uses[1][0])
    groups: dict[int, list[int]] = {}
    for face in range(len(mesh_faces)):
        groups.setdefault(find(face), []).append(face)
    return sorted(groups.values())


def load_source_chart_topology(mesh: Path) -> tuple[list[list[int]], list[list[int]]]:
    """Mirror source-chart connectivity from physical and OBJ UV indices."""
    vertices = texcoords = 0
    positions, uv_indices = [], []
    for line in mesh.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "v":
            vertices += 1
        elif fields[0] == "vt":
            texcoords += 1
        elif fields[0] == "f":
            if len(fields) != 4:
                raise ValueError("Chart proof requires triangulated OBJ faces")
            physical, texture = [], []
            for corner in fields[1:]:
                parts = corner.split("/")
                if len(parts) < 2 or not parts[1]:
                    raise ValueError("Source chart proof requires face-corner UV indices")
                v, uv = int(parts[0]), int(parts[1])
                physical.append(v - 1 if v > 0 else vertices + v)
                texture.append(uv - 1 if uv > 0 else texcoords + uv)
            positions.append(physical)
            uv_indices.append(texture)
    if not positions:
        raise ValueError("No physical faces in source chart proof")
    return positions, _edge_partition(positions, uv_indices)


def topology_sha256(document: dict, *, mesh_faces: list[list[int]] | None = None,
                    source_partition: list[list[int]] | None = None,
                    allow_implicit_identity: bool = False, expected_chart_count: int | None = None) -> str:
    partitions: dict[int, list[int]] = {}
    ordered = sorted(document["faces"], key=lambda face: face["face"])
    if [face["face"] for face in ordered] != list(range(len(ordered))):
        raise ValueError("Chart proof requires the original contiguous physical face correspondence")
    has_chart = all("chart" in face for face in ordered)
    if has_chart:
        for face in ordered:
            partitions.setdefault(face["chart"], []).append(face["face"])
        partition = sorted(partitions.values())
    elif mesh_faces is None:
        raise ValueError("Legacy UVs need physical-edge chart reconstruction, not guessed charts")
    if mesh_faces is not None:
        if len(mesh_faces) != len(ordered):
            raise ValueError("Packed physical face count differs from the raw input")
        reconstructed = _edge_partition(mesh_faces, [
            [tuple(map(float, uv)) for uv in face["uv"]] for face in ordered])
        if has_chart and partition != reconstructed:
            raise ValueError("Declared chart partition differs from physical-edge UV continuity")
        partition = reconstructed
    if source_partition is not None and partition != sorted(source_partition):
        raise ValueError("Baseline merged or split the original source chart partition")
    if expected_chart_count is not None and len(partition) != expected_chart_count:
        raise ValueError("Reconstructed chart count differs from the original stored_charts record")
    correspondence = []
    for face in ordered:
        canonical = face.get("canonical_face")
        if canonical is None:
            if not allow_implicit_identity:
                raise ValueError("Implicit identity is allowed only for certified packing-only/no-repeat baselines")
            canonical = face["face"]
        correspondence.append({"face": face["face"], "canonical_face": canonical})
    topology = {"faces": correspondence, "chart_partition": partition, "chart_count": len(partition),
        "merged_boundary_orbits": document.get("merged_boundary_orbits", []),
        "repeat_groups": document.get("repeat_groups", [])}
    return hashlib.sha256(json.dumps(topology, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def replay_command(original: list[str], method: str, executable: Path, output: Path) -> list[str]:
    """Change only the executable and three destinations, never algorithm flags."""
    if method not in METHODS or not original or Path(original[0]).name != "sharedatlas_eval.exe":
        raise ValueError("One of the three original native baseline commands is required")
    command = list(original)
    for key in ("--mesh", "--packing-oracle", "--output", "--uv-output", "--diagnostic-output"):
        if command.count(key) != 1 or command.index(key) + 1 >= len(command):
            raise ValueError(f"Baseline command needs one unambiguous {key}")
    if command[command.index("--packing-oracle") + 1] != METHODS[method]:
        raise ValueError("Original baseline oracle does not match its method")
    command[0] = str(executable.resolve())
    for key, name in (("--output", "metrics.json"), ("--uv-output", "uv.json"),
                      ("--diagnostic-output", "validity.json")):
        path = (output / name).resolve()
        if len(str(path)) >= 240:
            raise ValueError("Native baseline output exceeds the short path limit")
        command[command.index(key) + 1] = str(path)
    return command


def prepare(control: Path, n22: Path, original: Path) -> Path:
    # This preparation reads reference outputs only to bind later QA, never to
    # derive construction parameters or a new optimization target.
    from sharedatlas.stored_texture import geometry_sha256

    control, n22, original = control.resolve(), n22.resolve(), original.resolve()
    if control.parent != ROOT / "build/experiments" or not control.name.startswith("bperf22"):
        raise ValueError("Use a fresh short bperf22* control directory in build/experiments")
    if control.exists():
        raise FileExistsError("Preserve earlier baseline replay evidence")
    population = load(n22 / "frozen_manifest.json")
    ids = population["asset_ids"]
    if len(ids) != 22 or ids != sorted(set(ids)):
        raise ValueError("The original declared 22 BoxCutter inputs are required")
    old = load(original)
    assets = {asset["id"]: asset for asset in old["assets"]}
    own_assets = {asset["asset_id"]: asset for asset in population["assets"]}
    control.mkdir(parents=True)
    for name in ("p", "pilot", "w", "q", "logs", "snapshot"):
        (control / name).mkdir()
    implementations, snapshots, plans = {}, {}, []
    for index, relative in enumerate(IMPLEMENTATIONS):
        source = ROOT / relative
        target = control / "snapshot" / f"{index:02d}_{source.name}"
        shutil.copy2(source, target)
        implementations[str(source)] = digest(source)
        snapshots[str(target)] = digest(target)
    for asset_id in ids:
        asset, own = assets[asset_id], own_assets[asset_id]
        mesh = Path(asset["mesh"]).resolve()
        if (digest(mesh) != own["mesh_sha256"]
                or asset.get("common_input", {}).get("source_texture") is not None):
            raise ValueError("Baseline raw input differs or is not the diagnostic BoxCutter corpus")
        mesh_faces, source_partition = load_source_chart_topology(mesh)
        for method in METHODS:
            row = next(item for item in asset["methods"] if item["id"] == method)
            if row.get("status") != "ok":
                raise ValueError("Do not drop or replace an original baseline failure")
            provenance = Path(row["provenance"])
            native = load(provenance)
            if native["implementations"]["sharedatlas_eval"] != OLD_BINARY:
                raise ValueError("Original baseline binary identity differs from the declared v10 corpus")
            command = list(native["command"])
            replay_command(command, method, ROOT / "build_fill/sharedatlas_eval.exe", control / "w/test")
            if ("repeat_manifest_sha256" not in native or native["repeat_manifest_sha256"] is not None
                    or any("repeat" in token or "merge" in token for token in command if token.startswith("--"))):
                raise ValueError("Implicit canonical identity requires packing-only execution without repeats or merging")
            if digest(Path(command[command.index("--mesh") + 1])) != own["mesh_sha256"]:
                raise ValueError("Original command uses a different raw mesh")
            uv = provenance.parent / "uv.json"
            document = load(uv)
            quality_path = Path(row["quality_metrics"])
            quality = load(quality_path)
            image = Path(quality["artifacts"]["atlas"])
            if quality["protocol"]["padding_pixels"] != 2:
                raise ValueError("The original RGB8 construction padding is not two pixels")
            index = len(plans)
            entry = {"index": index, "asset_id": asset_id, "method": method,
                "mesh": str(mesh), "mesh_sha256": own["mesh_sha256"], "command": command,
                "original_evaluator_sha256": OLD_BINARY,
                "evaluator": str(ROOT / "build_fill/sharedatlas_eval.exe"),
                "evaluator_sha256": implementations[str(ROOT / "build_fill/sharedatlas_eval.exe")],
                "original": {"uv": str(uv), "uv_sha256": digest(uv),
                    "geometry_sha256": geometry_sha256(document),
                    "topology_sha256": topology_sha256(document, mesh_faces=mesh_faces,
                        source_partition=source_partition, allow_implicit_identity=True,
                        expected_chart_count=int(row["stored_charts"])),
                    "chart_count": int(row["stored_charts"]), "canonical_identity_permitted": True,
                    "atlas_width": document["atlas_width"], "atlas_height": document["atlas_height"],
                    "png": str(image), "png_sha256": digest(image)},
                "reference_files": {str(path): digest(path) for path in (provenance, uv, quality_path, image)},
                "rgb8_padding": 2, "sample_interval_seconds": .1,
                "construction_parameters_changed": False,
                "common_quality_evaluation_inside_algorithm": False}
            plan_path = control / "p" / f"{index:02d}.json"
            save(plan_path, entry)
            plans.append({"index": index, "asset_id": asset_id, "method": method,
                          "plan": str(plan_path), "plan_sha256": digest(plan_path)})
    config = {"version": VERSION, "asset_ids": ids, "methods": list(METHODS), "plans": plans,
        "original_dataset": str(original), "original_dataset_sha256": digest(original),
        "n22_manifest": str(n22 / "frozen_manifest.json"), "n22_manifest_sha256": digest(n22 / "frozen_manifest.json"),
        "sample_interval_seconds": .1, "workers": OUTER_WORKERS,
        "blas_threads_per_worker": BLAS_THREADS_PER_WORKER,
        "full_run_submission_order": "fixed asset-ID order, then declared method order; two case workers",
        "scope": "fresh raw-input native construction plus ordinary point-sampled RGB8/PNG; common SAE/FLIP excluded",
        "compatibility_required": "geometry, face correspondence, chart partition/count, dimensions and every RGB8 pixel identical; raw file SHA differences are diagnostic",
        "original_binary_available": False, "current_binary_replay_requires_same_output_proof": True,
        "timings_corrected_by_overhead_factor": False,
        "scheduling": "Run knot compatibility pilot and all 66 builds only after standalone CPU measurement stops"}
    save(control / "configuration.json", config)
    save(control / "lock.json", {"implementations": implementations, "snapshots": snapshots,
        "algorithm_inputs": {str(control / "configuration.json"): digest(control / "configuration.json"),
            **{entry["plan"]: entry["plan_sha256"] for entry in plans}}})
    return control


def algorithm(plan_path: Path, output: Path, control: Path) -> None:
    # Do not import the standalone fitter/runner: it would load SciPy and
    # unrelated reconstruction machinery into the baseline's measured process.
    import numpy as np
    from sharedatlas.paper_surface_metrics import bake_layout_texture, load_obj, save_rgb8
    from sharedatlas.standalone_perf_measurement_external import ExternalPerformanceSession

    lock = load(control / "lock.json")
    assert_hashes({**lock["implementations"], **lock["algorithm_inputs"]})
    if output.exists():
        raise FileExistsError("A new baseline algorithm process and output directory are required")
    if any(os.environ.get(name) != "2" for name in THREAD_ENV):
        raise ValueError("BLAS/OMP limits must be set before the fresh Python process starts")
    output.mkdir(parents=True)
    with ExternalPerformanceSession(sample_interval_s=.1, monitor_directory=output / "monitor") as perf:
        with perf.stage("raw_input_and_signal_loading"):
            plan = load(plan_path)
            mesh = Path(plan["mesh"])
            if digest(mesh) != plan["mesh_sha256"]:
                raise ValueError("Raw baseline mesh changed")
            vertices, faces = load_obj(mesh)
            reference = SimpleNamespace(vertices=vertices, faces=faces, signal_vertices=vertices.copy(),
                                        source_uv_faces=None, source_texture=None)
        with perf.stage("native_baseline_construction"):
            command = replay_command(plan["command"], plan["method"], Path(plan["evaluator"]), output)
            result = perf.run_native(command, cwd=ROOT, capture_output=True, text=True,
                encoding="utf-8", errors="replace", check=False, label=plan["method"])
            save(output / "native_process.json", {"command": command, "exit_code": result.returncode,
                "stdout": result.stdout, "stderr": result.stderr})
            if result.returncode or load(output / "validity.json").get("valid") is not True:
                raise ValueError("Native baseline did not produce a valid atlas")
        with perf.stage("ordinary_rgb8_texture_construction_and_png"):
            document = load(output / "uv.json")
            if document.get("stored_texture") or document.get("texture_retiling"):
                raise ValueError("An external fixed-chart baseline must construct its ordinary texture")
            entries = sorted(document["faces"], key=lambda face: face["face"])
            pixels, reconstruction = bake_layout_texture(reference, np.asarray([face["uv"] for face in entries]),
                document["atlas_width"], document["atlas_height"], plan["rgb8_padding"], document)
            save_rgb8(output / "atlas.png", pixels)
    performance = perf.report()
    if any(name == "scipy" or name.startswith("scipy.") for name in sys.modules):
        raise RuntimeError("Baseline construction imported unrelated SciPy fitting machinery")
    performance.update(asset_id=plan["asset_id"], method=plan["method"],
        construction_scope=load(control / "configuration.json")["scope"],
        texture_construction=reconstruction, old_uv_or_pixels_read_for_construction=False,
        unrelated_fitting_solver_imported=False, common_quality_reporting_inside_algorithm=False)
    save(output / "performance.json", performance)
    save(output / "frozen_manifest.json", {"asset_id": plan["asset_id"], "method": plan["method"],
        "artifacts": {str(path.resolve()): digest(path) for path in output.rglob("*") if path.is_file()},
        "performance": str(output / "performance.json"), "output_uv": str(output / "uv.json"),
        "output_png": str(output / "atlas.png"), "original_outputs_read_for_construction": False})


def verify(plan_path: Path, worker: Path, target: Path) -> dict:
    # Deliberately a different fresh process; old outputs and common proof
    # arrays cannot pollute construction runtime or lifetime memory peaks.
    import numpy as np
    from PIL import Image
    from sharedatlas.stored_texture import geometry_sha256

    plan, frozen = load(plan_path), load(worker / "frozen_manifest.json")
    assert_hashes(frozen["artifacts"])
    assert_hashes(plan["reference_files"])
    new_uv, new_png = Path(frozen["output_uv"]), Path(frozen["output_png"])
    document, old = load(new_uv), plan["original"]
    if "mesh" in plan:
        if digest(Path(plan["mesh"])) != plan["mesh_sha256"]:
            raise ValueError("Raw mesh changed before baseline topology verification")
        mesh_faces, source_partition = load_source_chart_topology(Path(plan["mesh"]))
    else:
        mesh_faces = source_partition = None
    with Image.open(new_png) as image, Image.open(old["png"]) as original_image:
        encoding = image.mode == original_image.mode == "RGB"
        actual, expected = np.asarray(image), np.asarray(original_image)
        same_pixels = encoding and actual.shape == expected.shape and np.array_equal(actual, expected)
    dimensions = document["atlas_width"] == old["atlas_width"] and document["atlas_height"] == old["atlas_height"]
    matches = {"raw_uv_sha256_matches": digest(new_uv) == old["uv_sha256"],
        "geometry_sha256_matches": geometry_sha256(document) == old["geometry_sha256"],
        "topology_sha256_matches": topology_sha256(document, mesh_faces=mesh_faces,
            source_partition=source_partition, allow_implicit_identity=old.get("canonical_identity_permitted", False),
            expected_chart_count=old.get("chart_count")) == old["topology_sha256"],
        "atlas_dimensions_match": dimensions, "encoded_rgb8_png_sha256_matches": digest(new_png) == old["png_sha256"],
        "all_actual_rgb8_pixels_identical": bool(same_pixels)}
    performance = load(Path(frozen["performance"]))
    # JSON formatting/metadata or PNG compression may differ while storing the
    # exact same atlas. Frozen old-reference SHA is still checked above, and all
    # semantic geometry/partition/pixel identities remain mandatory.
    semantic_keys = ("geometry_sha256_matches", "topology_sha256_matches", "atlas_dimensions_match",
                     "all_actual_rgb8_pixels_identical")
    semantic_equal = all(matches[key] for key in semantic_keys)
    verified = semantic_equal and performance.get("measurement_complete") is True
    report = {"asset_id": plan["asset_id"], "method": plan["method"], "same_output_verified": verified,
        **matches, "new_uv_sha256": digest(new_uv), "new_png_sha256": digest(new_png),
        "original_uv_sha256": old["uv_sha256"], "original_png_sha256": old["png_sha256"],
        "uv_file_byte_equal": matches["raw_uv_sha256_matches"],
        "png_file_byte_equal": matches["encoded_rgb8_png_sha256_matches"],
        "byte_equality_required": False,
        "serialization_difference_only": semantic_equal and not (
            matches["raw_uv_sha256_matches"] and matches["encoded_rgb8_png_sha256_matches"]),
        "original_evaluator_sha256": plan["original_evaluator_sha256"],
        "current_evaluator_sha256": plan["evaluator_sha256"],
        "runtime_seconds": performance["runtime_seconds"] if verified else None,
        "peak_memory_mb": performance.get("peak_memory_mb") if verified else None,
        "sampled_tree_peak_working_set_mib": performance.get("sampled_tree_peak_working_set_mib"),
        "maximum_observed_sample_gap_seconds": performance.get("maximum_observed_sample_gap_seconds"),
        "sample_interval_seconds": performance.get("sample_interval_seconds"),
        "measurement_complete": performance.get("measurement_complete"), "memory_unit": "MiB",
        "old_quality_results_modified": False, "performance": str(worker / "performance.json")}
    save(target, report)
    if not verified:
        raise ValueError(f"Original baseline output could not replay exactly: {matches}")
    return report


def run_one(control: Path, entry: dict, *, pilot: bool = False) -> dict:
    name = f"{entry['index']:02d}"
    worker = control / ("pilot" if pilot else "w") / name
    prefix = f"pilot_{name}" if pilot else name
    target = control / "q" / f"{prefix}.json"
    environment = dict(os.environ, PYTHONPATH=str(ROOT / "python"), PYTHONUNBUFFERED="1")
    for key in THREAD_ENV:
        environment[key] = str(BLAS_THREADS_PER_WORKER)
    commands = [[sys.executable, "-B", "-m", "tools.replay_external_baseline_performance", "algorithm",
        "--control", str(control), "--plan", entry["plan"], "--worker", str(worker)],
        [sys.executable, "-B", "-m", "tools.replay_external_baseline_performance", "verify",
         "--control", str(control), "--plan", entry["plan"], "--worker", str(worker), "--result", str(target)]]
    with (control / "logs" / f"{prefix}.log").open("x", encoding="utf-8") as stream:
        for command in commands:
            result = subprocess.run(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"Baseline replay failed: {entry['asset_id']} {entry['method']}; preserve {prefix}.log")
    evidence = load(target)
    print(f"{entry['asset_id']} {entry['method']}: same-output verified", flush=True)
    return evidence


def run(control: Path, *, pilot: bool, standalone_control: Path) -> None:
    config, lock = load(control / "configuration.json"), load(control / "lock.json")
    assert_hashes({**lock["algorithm_inputs"], **lock["implementations"], **lock["snapshots"]})
    progress_path = standalone_control / "progress.json"
    if progress_path.is_file() and load(progress_path).get("state") == "running":
        raise ValueError("Wait for standalone CPU measurement; do not run concurrently")
    if pilot:
        entries = [entry for entry in config["plans"] if entry["asset_id"] == "seamster_knot"]
        if len(entries) != 3:
            raise ValueError("Exactly the three knot compatibility pilot builds are required")
        results = [run_one(control, entry, pilot=True) for entry in entries]
        save(control / "pilot_results.json", {"all_three_same_output_verified": all(r["same_output_verified"] for r in results),
            "results": results, "configuration_sha256": digest(control / "configuration.json")})
        return
    pilot_proof = load(control / "pilot_results.json")
    if (pilot_proof.get("all_three_same_output_verified") is not True
            or pilot_proof.get("configuration_sha256") != digest(control / "configuration.json")):
        raise ValueError("All three frozen-configuration compatibility pilots must pass before 66 builds")
    standalone = load(standalone_control / "progress.json")
    if standalone.get("state") not in ("completed_and_frozen", "terminal_with_failures") or standalone.get("completed") != 22:
        raise ValueError("Wait until standalone CPU measurement is terminal; do not run concurrently")
    if config.get("workers") != OUTER_WORKERS or config.get("blas_threads_per_worker") != BLAS_THREADS_PER_WORKER:
        raise ValueError("Full baseline replay requires the same two-case/two-BLAS-thread load as standalone")
    # map submits in the frozen (asset, method) order and returns that order;
    # each case still builds and verifies in independent fresh processes.
    # Any failed case raises before means are computed; partial output is not
    # silently reclassified as a successful 22-case method comparison.
    with ThreadPoolExecutor(max_workers=OUTER_WORKERS) as pool:
        results = list(pool.map(lambda entry: run_one(control, entry), config["plans"]))
    groups = []
    for method in METHODS:
        rows = [row for row in results if row["method"] == method]
        if len(rows) != 22 or not all(row["same_output_verified"] for row in rows):
            raise ValueError("Do not publish incomplete or changed-output baseline means")
        groups.append({"method": method, "n": 22,
            "runtime_seconds": statistics.fmean(row["runtime_seconds"] for row in rows),
            "peak_memory_mb": statistics.fmean(row["peak_memory_mb"] for row in rows),
            "maximum_observed_sample_gap_seconds": max(row["maximum_observed_sample_gap_seconds"] for row in rows),
            "same_output_verified": True})
    save(control / "summary.json", {"version": VERSION, "all_66_same_output_verified": True,
        "methods": groups, "results": results, "scope": config["scope"], "memory_unit": "MiB",
        "sample_interval_seconds": .1, "old_quality_results_modified": False,
        "timings_corrected_by_overhead_factor": False})
    save(control / "frozen_manifest.json", {"artifacts": {
        str(path.resolve()): digest(path) for path in control.rglob("*") if path.is_file()},
        "all_66_same_output_verified": True, "old_quality_results_modified": False})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "pilot", "run", "algorithm", "verify"))
    parser.add_argument("--control", type=Path, default=ROOT / "build/experiments/bperf22")
    parser.add_argument("--n22", type=Path, default=ROOT / "build/experiments/n22")
    parser.add_argument("--original", type=Path,
        default=ROOT / "build/experiments/paper_corpora/boxcutter67/texture-size-final-v10/dataset_results.json")
    parser.add_argument("--standalone-control", type=Path, default=ROOT / "build/experiments/perf22v2")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    control = args.control.resolve()
    if args.command == "prepare":
        print(prepare(control, args.n22, args.original), flush=True)
    elif args.command in ("pilot", "run"):
        run(control, pilot=args.command == "pilot", standalone_control=args.standalone_control.resolve())
    elif args.command == "algorithm":
        algorithm(args.plan.resolve(), args.worker.resolve(), control)
    else:
        verify(args.plan.resolve(), args.worker.resolve(), args.result.resolve())


if __name__ == "__main__":
    main()
