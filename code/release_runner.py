"""Portable, opt-in single-asset orchestration for the two SharedAtlas methods.

This NEW adapter never launches a historical coordinator.  A dry run is the
default.  See ../code_docs/REPRODUCTION.md for version and measurement scope.
It is intentionally not advertised as a bitwise replay of the paper ledger.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from types import ModuleType


ROOT = Path(__file__).resolve().parent
PYTHON_ROOT = ROOT / "python"
VERSION = "public-single-asset-adapter-v1"
SOURCE_SOTA = "bf29d9fcd38e91b4af541e8cdcf5b83a0848157ead5316a0a6e6158169802b8f"
SOURCE_FIXED = "01320c96add1bcb3144eed07d42c3e3b8592962949d222e2adea7459626ef4f3"
SOURCE_STANDALONE = "454374c3343793e15cbc8b28c494100536ba8944524839b3dc62e52256d13b07"
THREAD_ENV = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS")
BASELINES = {
    "chameleon_reference": "chameleon-reference",
    "fastatlas_official_shader_port": "fastatlas-official-shader",
    "xatlas_official": "xatlas-common",
}
OWN = ("sharedatlas_standalone_integer", "sharedatlas_standalone_integer_free")


class UnsupportedVerificationChain(ValueError):
    """The available proof is incomplete, not evidence that the output is invalid."""


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def require_source(path: Path, expected: str) -> None:
    if digest(path) != expected:
        raise ValueError(f"Refuse an unreviewed source revision: {path}")


def enable_runtime() -> None:
    # This must precede importing NumPy/OpenCV/SciPy or any algorithm module.
    for name in THREAD_ENV:
        os.environ[name] = "2"
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(PYTHON_ROOT), os.environ.get("PYTHONPATH"))))
    sys.path.insert(0, str(PYTHON_ROOT))


def native_prefix(plan: dict, identity: str, *, size: bool) -> list[str]:
    own = identity in OWN
    oracle = "integer" if own else BASELINES.get(identity, "quality-ensemble")
    command = [plan["executable"], "--mesh", plan["mesh"], "--resolution",
               "2048" if size else str(plan["input_resolution"]), "--gutter", "4",
               "--max-conformal", "1000000000", "--max-area-stretch", "1000000000"]
    if size:
        command += ["--texture-size-protocol", "--input-resolution", str(plan["input_resolution"]),
                    "--texture-scale", "0.5", "--texture-scale-steps", "64", "--max-paper-l2", "1.55", "--max-paper-linf", "3.0"]
    else:
        command += ["--paper-l2-protocol"]
    command += ["--packing-oracle", oracle]
    if own or identity not in BASELINES:
        command += ["--silhouette-compaction"]
    command += ["--packing-starts", "16" if own else "1" if identity in BASELINES else "8"]
    if identity == OWN[1]:
        command += ["--free-rotation"]
    if identity == "sharedatlas_8start_adaptive":
        command += ["--adaptive-chart-scales"]
    return command


def identity_spec(identity: str) -> dict:
    classifications = {"chameleon_reference": "paper_cpu_port", "fastatlas_official_shader_port": "official_shader_cpu_port", "xatlas_official": "official_library"}
    return {"id": identity, "label": identity, "arguments": [],
            "classification": "ours_standalone" if identity in OWN else classifications.get(identity, "ours_improved"),
            "ranking_comparable": True,
            "comparison_scope": "standalone_end_to_end_atlas" if identity in OWN else "fixed_chart_sota" if identity in BASELINES else "fixed_chart_control",
            "standalone_no_external_oracle": identity in OWN}


def make_plan(args: argparse.Namespace) -> dict:
    mesh, executable, output = args.mesh.resolve(), args.executable.resolve(), args.output.resolve()
    if not mesh.is_file() or not executable.is_file():
        raise FileNotFoundError("Supply an existing raw triangulated source-UV OBJ and native executable")
    texture = args.texture.resolve() if args.texture else None
    if texture and not texture.is_file():
        raise FileNotFoundError(texture)
    if args.resolution not in (512, 1024, 2048):
        raise ValueError("The released paper protocol uses input allocations 512, 1024, or 2048")
    if args.timeout <= 0 or not args.asset_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.asset_id):
        raise ValueError("Positive timeout and a simple filesystem-safe asset ID are required")
    if output.exists():
        raise FileExistsError("Output exists. Use a NEW directory; no force, resume, retry, or overwriting")
    if output == ROOT or ROOT in output.parents and any(part in ("python", "cpp", "configs") for part in output.relative_to(ROOT).parts):
        raise ValueError("Output must not replace release sources or configurations")
    if args.method == "conditioned" and args.mode == "texture-size":
        source_roots = [str(mesh.parent), *([str(texture.parent)] if texture else [])]
        implicit_repeat = Path(os.path.commonpath(source_roots)) / f"{args.asset_id}_repeats.json"
        if implicit_repeat.exists():
            raise ValueError("Source-UV/no-reuse release input directory contains an ambient implicit repeat manifest; use a clean input directory. No algorithm has started")
    texels = args.input_texture_texels or args.resolution ** 2
    if texels <= 0:
        raise ValueError("input-texture-texels must be positive")
    return {"version": VERSION, "asset_id": args.asset_id, "dataset": "user_source_uv", "index": 0,
            "method": args.method, "mode": args.mode, "mesh": str(mesh),
            "source_texture": str(texture) if texture else None,
            "input_resolution": args.resolution, "input_texture_texels": texels,
            "executable": str(executable), "output": str(output), "native_timeout_seconds": args.timeout,
            "native_timeout_policy": "Original standalone-size calls have no watchdog; --timeout applies only to final independent QA" if args.method == "standalone" and args.mode == "texture-size" else "Declared watchdog for native construction and independent QA",
            "gutter_px": 4, "automatic_gutter3_fallback": False,
            "source_uv_input_only": True, "repeat_or_merge": False,
            "historical_paper_ledger_replay": False}


def fixed_algorithm(plan: dict, root: Path) -> None:
    """Reuse the measured fixed algorithm; change only its explicit watchdogs."""
    from tools import run_fixed_budget_full_cohort as original
    source = Path(original.__file__)
    require_source(source, SOURCE_FIXED)
    identities = OWN if plan["method"] == "standalone" else (*BASELINES, "sharedatlas_8start")
    plan["initial_methods"] = {name: {**identity_spec(name), "prefix": native_prefix(plan, name, size=False)} for name in identities}
    plan_path = root / "plan.json"
    save(plan_path, plan)
    save(root / "configuration.json", {"construction_scope": "Complete raw input to actual selected RGB8; intrinsic decision quality included; common independent QA excluded"})
    implementations = {str(PYTHON_ROOT / "sharedatlas" / "run_sota_dataset.py"): SOURCE_SOTA,
                       str(source): SOURCE_FIXED, plan["executable"]: digest(Path(plan["executable"]))}
    save(root / "lock.json", {"implementations": implementations,
                             "algorithm_inputs_by_plan": {str(plan_path): {str(plan_path): digest(plan_path)}}})
    tree = ast.parse(inspect.getsource(original.algorithm))
    changed = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for keyword in node.keywords:
                if keyword.arg == "timeout" and isinstance(keyword.value, ast.Constant) and keyword.value.value == 600:
                    changed.append(ast.unparse(node.func))
                    keyword.value = ast.Constant(plan["native_timeout_seconds"])
    expected = ("perf.run_native", "pipeline.source_parameterization_validity", "NativeRasterCertifier", "pipeline.method_result")
    if sorted(changed) != sorted(expected):
        raise ValueError("Unexpected fixed-algorithm watchdog AST shape")
    namespace = dict(vars(original), ROOT=ROOT)
    tree.body.insert(0, ast.ImportFrom("__future__", [ast.alias("annotations")], 0))
    exec(compile(ast.fix_missing_locations(tree), str(source) + ":public-watchdog-adapter", "exec"), namespace)
    namespace["algorithm"](root, plan_path, root / "worker")
    outcome = load(root / "worker" / "outcome.json")
    save(root / "selected.json", outcome.get("selected"))


class SourceUVMainAdapter(ast.NodeTransformer):
    """Remove only unreachable UVAtlas dependency administration for source UVs."""
    def __init__(self) -> None:
        self.counts = {"argument": 0, "resolve": 0, "precheck": 0, "fingerprint": 0}

    def visit_Call(self, node):
        if (isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument" and node.args
                and isinstance(node.args[0], ast.Constant) and node.args[0].value == "--uvatlas-tool"):
            for keyword in node.keywords:
                if keyword.arg == "required" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True:
                    keyword.value = ast.Constant(False)
                    self.counts["argument"] += 1
        return self.generic_visit(node)

    def visit_Assign(self, node):
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "uvatlas":
            if ast.unparse(node.value) != "args.uvatlas_tool.resolve()":
                raise ValueError("Unrecognized UVAtlas administrative assignment")
            node.value = ast.Constant(None)
            self.counts["resolve"] += 1
        return self.generic_visit(node)

    def visit_For(self, node):
        if isinstance(node.target, ast.Name) and node.target.id == "required" and ast.unparse(node.iter) == "(executable, uvatlas)":
            node.iter = ast.Tuple([ast.Name("executable", ast.Load())], ast.Load())
            self.counts["precheck"] += 1
        return self.generic_visit(node)

    def visit_Dict(self, node):
        retained = [(key, value) for key, value in zip(node.keys, node.values)
                    if not (isinstance(key, ast.Constant) and key.value == "uvatlas_tool" and isinstance(value, ast.Name) and value.id == "uvatlas")]
        self.counts["fingerprint"] += len(node.keys) - len(retained)
        node.keys, node.values = [x[0] for x in retained], [x[1] for x in retained]
        return self.generic_visit(node)


def source_uv_main(namespace, pipeline):
    tree = ast.parse(inspect.getsource(pipeline.main))
    transform = SourceUVMainAdapter()
    tree = transform.visit(tree)
    if transform.counts != {"argument": 1, "resolve": 1, "precheck": 1, "fingerprint": 1}:
        raise ValueError(f"Unreviewed source-UV administrative AST shape: {transform.counts}")
    result = {}
    exec(compile(ast.fix_missing_locations(tree), str(pipeline.__file__) + ":source-UV-only-administration", "exec"), namespace.main.__globals__, result)
    return result["main"]


def conditioned_size_algorithm(plan: dict, root: Path) -> None:
    from sharedatlas import run_sota_dataset as pipeline
    from sharedatlas.native_certified_search import create_native_certified_search
    from sharedatlas.native_raster_gate import NativeRasterCertifier
    from sharedatlas.standalone_perf_measurement_external import ExternalPerformanceSession
    from tools import profile_conditioned_full_pipeline_accelerated as measured
    require_source(Path(pipeline.__file__), SOURCE_SOTA)
    raw = {"id": "public_source_uv", "name": "User source-UV input", "input_mode": "source-uv", "assets": [{
        "id": plan["asset_id"], "mesh": plan["mesh"], "input_resolution": plan["input_resolution"],
        "input_texture_texels": plan["input_texture_texels"], **({"source_texture": plan["source_texture"]} if plan["source_texture"] else {})}]}
    save(root / "raw.json", raw)
    roots = [str(Path(plan["mesh"]).parent)]
    if plan.get("source_texture"):
        roots.append(str(Path(plan["source_texture"]).parent))
    plan.update(raw_config=str(root / "raw.json"), prepared_root=os.path.commonpath(roots))
    legacy_repeat = Path(plan["prepared_root"]) / f"{plan['asset_id']}_repeats.json"
    if legacy_repeat.exists():
        # Repeat the fail-closed check immediately before entering the method
        # clock; never merely log an ignored file while main can discover it.
        raise ValueError("Ambient implicit repeat manifest appeared after planning; no measured construction was started")
    ids = (*BASELINES, "sharedatlas_8start", "sharedatlas_8start_adaptive")
    plan["initial_methods"] = {name: {"identity": identity_spec(name), "prefix": native_prefix(plan, name, size=True)} for name in ids}
    save(root / "plan.json", plan)
    worker = root / "worker"
    worker.mkdir()
    perf = ExternalPerformanceSession(sample_interval_s=.1, monitor_directory=worker / "monitor")
    error, selected, activity, certifier = None, None, {}, None
    previous_argv = sys.argv
    try:
        with perf, measured.instrument_pipeline(pipeline, plan, perf, progress=None) as activity:
            def runner(command, *, cwd, env, timeout, accepted_returncodes=(0,)):
                result = perf.run_native(command, cwd=cwd, env=env, timeout=timeout, check=False, label="public_native4")
                if result.returncode not in accepted_returncodes:
                    raise subprocess.CalledProcessError(result.returncode, command)
                return result
            certifier = NativeRasterCertifier(executable=Path(plan["executable"]), repository=ROOT,
                environment=dict(os.environ), timeout=plan["native_timeout_seconds"], diagnostic_root=worker / "g4" / "cache", runner=runner)
            # Hooks above MUST precede private function creation.
            namespace = create_native_certified_search(pipeline, certifier=certifier, mesh=Path(plan["mesh"]), diagnostic_root=worker / "g4" / "selectors")
            main = source_uv_main(namespace, pipeline)
            sys.argv = ["run_sota_dataset", "--config", str(root / "raw.json"), "--prepared-root", plan["prepared_root"],
                "--executable", plan["executable"], "--output", str(worker / "o"), "--protocol", "texture-size",
                "--resolution", "1024", "--max-output-dimension", "2048", "--gutter", "4", "--texture-scale", "0.5",
                "--texture-scale-steps", "64", "--max-paper-l2", "1.55", "--max-paper-linf", "3.0", "--sae-samples", "200000",
                "--quality-render-size", "512", "--timeout", str(plan["native_timeout_seconds"]), "--paper-core"]
            with perf.stage("complete_conditioned_construction"):
                main()
                result = load(worker / "o" / "dataset_results.json")
                assets = result["assets"]
                if len(assets) != 1 or assets[0]["id"] != plan["asset_id"]:
                    raise ValueError("Exactly the declared source-UV asset must execute")
                selected = next(row for row in assets[0]["methods"] if row["id"] == "sharedatlas_quality_guarded")
                if selected.get("status") == "ok":
                    selected = copy.deepcopy(selected)
                    selected["uv_path"] = str(Path(selected["provenance"]).parent / "uv.json")
                    png = Path(load(Path(selected["quality_metrics"]))["artifacts"]["atlas"])
                    shutil.copy2(png, worker / "selected.png")
                    selected["png_path"] = str(worker / "selected.png")
    except BaseException as failure:
        error = {"type": type(failure).__name__, "message": str(failure), "traceback": traceback.format_exc()}
    finally:
        sys.argv = previous_argv
    report = perf.report()
    values = [report.get("sampled_tree_peak_working_set_mib"), *(r.get("native_peak_working_set_mib") for r in report.get("processes", []))]
    report.update(peak_memory_mb=max(values) if values and all(isinstance(v, (int, float)) and v > 0 for v in values) else None,
                  version=VERSION, all_intrinsic_decision_quality_inside=True, common_final_QA_outside=True,
                  native4_attempts=certifier.attempts if certifier else [], activity=activity, error=error)
    if report["peak_memory_mb"] is None:
        report["measurement_complete"] = False
    save(worker / "performance.json", report)
    save(worker / "outcome.json", {"selected": selected, "error": error, "algorithm_completed": error is None})
    save(root / "selected.json", selected)


class StandaloneAdministration(ast.NodeTransformer):
    """Only file paths/optional procedural signal/integrity-barrier placement."""
    def __init__(self) -> None:
        self.counts = {"optional_texture": 0, "barrier": 0, "executable": 0}

    def visit_FunctionDef(self, node):
        if node.name == "algorithm":
            kept = []
            for statement in node.body:
                if (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
                        and isinstance(statement.value.func, ast.Name) and statement.value.func.id == "assert_hashes"):
                    self.counts["barrier"] += 1
                else:
                    kept.append(statement)
            node.body = kept
        return self.generic_visit(node)

    def visit_BinOp(self, node):
        if (isinstance(node.op, ast.Div) and isinstance(node.left, ast.Name) and node.left.id == "REPOSITORY"
                and isinstance(node.right, ast.Constant) and node.right.value == "build_fill/sharedatlas_eval.exe"):
            self.counts["executable"] += 1
            return ast.copy_location(ast.Name("_RELEASE_NATIVE_EXECUTABLE", ast.Load()), node)
        return self.generic_visit(node)

    def visit_Call(self, node):
        if (isinstance(node.func, ast.Name) and node.func.id == "Path" and len(node.args) == 1
                and ast.unparse(node.args[0]) == "plan['source_texture']"):
            self.counts["optional_texture"] += 1
            return ast.copy_location(ast.IfExp(ast.Call(ast.Attribute(ast.Name("plan", ast.Load()), "get", ast.Load()), [ast.Constant("source_texture")], []), node, ast.Constant(None)), node)
        return self.generic_visit(node)


def standalone_size_namespace(plan: dict):
    source = PYTHON_ROOT / "tools" / "run_sketchfab_standalone_cohort_accelerated.py"
    require_source(source, SOURCE_STANDALONE)
    tree, transform = ast.parse(source.read_text(encoding="utf-8")), StandaloneAdministration()
    tree = transform.visit(tree)
    if transform.counts != {"optional_texture": 3, "barrier": 2, "executable": 3}:
        # Three occurrences include one prepare-only executable integrity check;
        # that historical prepare function is never called by this adapter.
        raise ValueError(f"Unreviewed standalone administrative AST shape: {transform.counts}")
    module = ModuleType("_release_standalone_private")
    module.__file__ = str(source)
    module.__dict__["_RELEASE_NATIVE_EXECUTABLE"] = Path(plan["executable"])
    sys.modules[module.__name__] = module
    exec(compile(ast.fix_missing_locations(tree), str(source) + ":public-administration-only", "exec"), module.__dict__)
    return module


def standalone_size_algorithm(plan: dict, root: Path) -> None:
    module = standalone_size_namespace(plan)
    source = Path(module.__file__)
    config = load(ROOT / "configs" / "sketchfab_standalone25_accelerated_v1.json")
    config.update(output_root=str(root), performance_scope="Fresh raw own integer anchors, density generation/fitting/packing/native validation/selection/actual RGB8; final common QA and integrity hashes excluded")
    save(root / "configuration.json", config)
    plan["anchors"] = []
    for index, identity in enumerate(OWN):
        command = native_prefix(plan, identity, size=False)
        for flag, name in (("--output", "metrics.json"), ("--uv-output", "uv.json"), ("--diagnostic-output", "validity.json")):
            command += [flag, str(root / "worker" / f"a{index:02d}" / name)]
        plan["anchors"].append({"method_id": identity, "command": command})
    plan_path = root / "plan.json"
    save(plan_path, plan)
    watched = {str(path): digest(path) for path in (Path(plan["mesh"]), plan_path, root / "configuration.json")}
    if plan["source_texture"]:
        watched[plan["source_texture"]] = digest(Path(plan["source_texture"]))
    save(root / "lock.json", {"watched_inputs": watched, "implementations": {str(source): SOURCE_STANDALONE}, "snapshots": {}})
    module.assert_hashes(watched)
    module.algorithm(plan_path, root / "worker", root)
    module.assert_hashes(watched)
    selected = load(root / "worker" / "selection.json")["selected"]
    if selected:
        selected = {**selected, "png_path": str(root / "worker" / "selected.png")}
    save(root / "selected.json", selected)


def verify_run(root: Path) -> dict:
    """Separate, unmeasured actual-output QA; never regenerate/search a layout."""
    import math
    import numpy as np
    from PIL import Image
    from sharedatlas import carved_lineage_qa_v2 as contract
    from sharedatlas.native_raster_gate import NativeRasterCertifier
    from sharedatlas.paper_l2_stretch import l2_stretch, load_obj_face_uvs
    from sharedatlas.paper_surface_metrics import bake_layout_texture, evaluate_surface_metrics
    from sharedatlas.stored_texture import stored_texture_descriptor
    from tools.replay_external_baseline_performance import load_source_chart_topology, topology_sha256
    from tools.replay_standalone_performance_sources import prepare_fitting_reference

    root = root.resolve()
    manifest = load(root / "construction_manifest.json")
    for relative, expected in manifest["artifacts"].items():
        if digest(root / relative) != expected:
            raise ValueError(f"Construction artifact changed before QA: {relative}")
    for path, expected in load(root / "input_bindings.json").items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Raw input, executable, or adapter changed: {path}")
    for relative, expected in load(root / "implementation_bindings.json").items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"Release implementation changed before QA: {relative}")
    plan, selected = load(root / "plan.json"), load(root / "selected.json")
    directory = root / "independent_QA"
    directory.mkdir(exist_ok=False)
    performance = load(root / "worker" / "performance.json")
    result = {"version": VERSION, "accepted": False, "status": "not_evaluated", "new_algorithm_execution": False,
              "verification_is_method_time": False, "historical_paper_ledger_replay": False,
              "method": plan["method"], "mode": plan["mode"], "asset_id": plan["asset_id"],
              "runtime_seconds": performance.get("runtime_seconds"),
              "peak_memory_mib": performance.get("peak_memory_mb"),
              "measurement_complete": performance.get("measurement_complete", False)}

    def rgb8(path):
        with Image.open(path) as image:
            raw = Path(path).read_bytes()
            if (image.mode != "RGB" or image.format != "PNG" or raw[:8] != b"\x89PNG\r\n\x1a\n"
                    or len(raw) < 26 or raw[24] != 8 or raw[25] != 2):
                raise ValueError("Actual texture must be a real RGB8 PNG")
            return np.asarray(image).copy()

    def native_runner(command, *, cwd, env, timeout, accepted_returncodes):
        completed = subprocess.run(command, cwd=cwd, env=env, timeout=timeout, capture_output=True, text=True, check=False)
        if completed.returncode not in accepted_returncodes:
            raise subprocess.CalledProcessError(completed.returncode, command, completed.stdout, completed.stderr)
        return completed

    reference = prepare_fitting_reference(Path(plan["mesh"]), Path(plan["source_texture"]) if plan.get("source_texture") else None)
    mesh_faces, source_partition = load_source_chart_topology(Path(plan["mesh"]))
    original_uvs = load_obj_face_uvs(Path(plan["mesh"]))

    def construction_hash(path: Path) -> str:
        relative = str(path.resolve().relative_to(root))
        expected = manifest["artifacts"].get(relative)
        if expected is None or digest(path) != expected:
            raise ValueError("Selected/source artifact is not in this run's immutable construction manifest")
        return expected

    def actual_output(row: dict, target: Path) -> dict:
        target.mkdir(parents=True, exist_ok=False)
        uv = Path(row.get("uv_path") or Path(row["provenance"]).parent / "uv.json")
        png = Path(row.get("png_path") or load(Path(row["quality_metrics"]))["artifacts"]["atlas"])
        construction_hash(uv)
        construction_hash(png)
        document = load(uv)
        pixels = rgb8(png)
        faces = sorted(document["faces"], key=lambda f: f["face"])
        if ([face["face"] for face in faces] != list(range(len(mesh_faces)))
                or any(face.get("canonical_face", face["face"]) != face["face"] for face in faces)
                or document.get("repeat_groups") or document.get("merged_boundary_orbits")):
            raise ValueError("Actual output must preserve all physical/canonical faces without reuse/merging")
        width, height = int(document["atlas_width"]), int(document["atlas_height"])
        if pixels.shape != (height, width, 3):
            raise ValueError("Actual RGB8 dimensions differ from actual UV geometry")
        bound = copy.deepcopy(document)
        bound.pop("texture_retiling", None)
        bound["stored_texture"] = stored_texture_descriptor(png, bound)
        bound_path = target / "actual_uv_rgb8.json"
        save(bound_path, bound)
        gate = NativeRasterCertifier(executable=Path(plan["executable"]), repository=ROOT,
            environment=dict(os.environ), timeout=plan["native_timeout_seconds"], diagnostic_root=target / "native", runner=native_runner)
        native = gate(bound_path, mesh=Path(plan["mesh"]), gutter=4)
        if not native.accepted or native.certificate is None:
            raise ValueError(f"Independent native4 output rejected/inconclusive: {native.status}")
        certificate = native.certificate
        contract.validate_native_certificate(certificate, gutter_px=4)
        if document.get("texture_retiling"):
            source_generator = None
            if plan["method"] == "standalone":
                source_uv = uv.parent.parent / "input" / "uv.json"
                expected_source_sha = construction_hash(source_uv)
            else:
                provenance = load(Path(row["provenance"]))
                source_generator = provenance.get("generator")
                source_uv = uv.parent.parent / provenance["source_method_id"] / "uv.json"
                expected_source_sha = provenance["source_uv_sha256"]
                if construction_hash(source_uv) != expected_source_sha:
                    raise ValueError("Carving source provenance differs from this construction")
            source = load(source_uv)
            if source.get("texture_retiling") or source_generator in {
                    "axis_density_repair_candidates", "fixed_budget_axis_density_repair_candidates",
                    "similarity_density_repair_candidates"}:
                raise UnsupportedVerificationChain(
                    "The selected output has a carved source (for example an axis-refined carved final). "
                    "This public verifier supports only direct rigid carving from an unsplit source. "
                    "A parent-carving plus explicit final-transform source-chain proof is required; output validity remains undetermined")
            lineage = contract.validate_lineage(mesh_faces, source_partition, source, document,
                expected_source_sha256=expected_source_sha, actual_source_sha256=digest(source_uv), tolerance_px=1e-7)
            save(target / "lineage.json", lineage)
            if certificate["chart_count"] != lineage["packing_piece_count"]:
                raise ValueError("Native chart count and independent packing-piece lineage differ")
            source_float, _ = bake_layout_texture(reference, np.asarray([f["uv"] for f in source["faces"]]),
                source["atlas_width"], source["atlas_height"], 2, source)
            source_pixels = np.uint8(np.clip(source_float * 255. + .5, 0., 255.))
            if source.get("stored_texture"):
                source_png = Path(source["stored_texture"]["path"])
                construction_hash(source_png)
                if not np.array_equal(source_pixels, rgb8(source_png)):
                    raise ValueError("Fitted source reconstruction differs from its actual RGB8")
            support = contract.check_texels_and_support(source, document, source_pixels, pixels, gutter_px=4, padding=2)
            save(target / "texels_and_support.json", support)
        else:
            topology = topology_sha256(document, mesh_faces=mesh_faces, source_partition=source_partition,
                allow_implicit_identity=True, expected_chart_count=certificate["chart_count"])
            save(target / "physical_topology.json", {"sha256": topology})
            ordinary, _ = bake_layout_texture(reference, np.asarray([f["uv"] for f in document["faces"]]), width, height, 2, document)
            if not np.array_equal(np.uint8(np.clip(ordinary * 255. + .5, 0., 255.)), pixels):
                raise ValueError("Actual output differs from its declared ordinary/fitted reconstruction")
        overlap = contract.check_global_positive_area_overlap(document, area_epsilon=1e-12)
        save(target / "global_overlap.json", overlap)
        stretch = l2_stretch(original_uvs, document, plan["input_resolution"])
        metrics = evaluate_surface_metrics(Path(plan["mesh"]), bound_path,
            input_resolution=plan["input_resolution"], input_texture_texels=plan["input_texture_texels"],
            source_texture_path=Path(plan["source_texture"]) if plan.get("source_texture") else None,
            repeat_manifest_path=None, sae_samples=200000, render_size=512, pixels_per_degree=67., padding=2,
            atlas_output=target / "actual_evaluated.png", reference_render_output=target / "reference.png",
            test_render_output=target / "reconstructed.png", flip_output=target / "flip.png",
            precomputed_unique_covered_pixels=certificate["unique_covered_pixels"])
        save(target / "quality.json", metrics)
        if not np.array_equal(rgb8(target / "actual_evaluated.png"), pixels):
            raise ValueError("Independent quality evaluation changed actual selected RGB8")
        fixed = plan["mode"] == "fixed-budget"
        if fixed and (width > plan["input_resolution"] or height > plan["input_resolution"]):
            raise ValueError("Actual output exceeds fixed allocation")
        area = plan["input_resolution"] ** 2 if fixed else width * height
        reported = {"id": row["id"], "status": "ok", "atlas_width": plan["input_resolution"] if fixed else width,
            "atlas_height": plan["input_resolution"] if fixed else height, "texture_texels": area,
            "texture_texel_ratio": area / plan["input_texture_texels"],
            "occupancy": certificate["unique_covered_pixels"] / area,
            "l2_stretch": stretch["l2_stretch"], "linf_stretch": stretch["linf_stretch"],
            "sae_rgb255": metrics["sae"]["sae_rgb255"], "flip_mean": metrics["flip"]["mean"],
            "actual_uv_sha256": digest(uv), "actual_rgb8_sha256": digest(png),
            "actual_uv_width": width, "actual_uv_height": height, "actual_stored_png_texels": width * height,
            "stored_charts": certificate["chart_count"]}
        comparisons = {name: math.isfinite(float(reported[name])) and math.isclose(float(reported[name]), float(row[name]), rel_tol=1e-9, abs_tol=1e-8)
            for name in ("l2_stretch", "linf_stretch", "texture_texels", "texture_texel_ratio", "occupancy", "sae_rgb255", "flip_mean") if name in row}
        save(target / "selection_vs_independent.json", comparisons)
        if not all(comparisons.values()):
            raise ValueError("Independent actual quality/storage differs from the algorithm's selected row")
        if not fixed and (reported["l2_stretch"] > 1.55 + 5e-5 or reported["linf_stretch"] > 3 + 5e-5):
            raise ValueError("Actual texture-size output violates the original stretch caps")
        if plan["method"] == "standalone" and not fixed:
            singular = standalone_size_namespace(plan).source_jacobian_singular_values(original_uvs, document, plan["input_resolution"])
            if float(np.max(singular)) > 1. + 1e-7:
                raise ValueError("Actual standalone output exceeds the source-density cap")
        return reported

    try:
        if not selected or selected.get("status") != "ok":
            raise ValueError("This attempt has no valid selected output; preserved without retry")
        reported = actual_output(selected, directory / "selected")
        if plan["method"] == "conditioned":
            pipeline = importlib.import_module("sharedatlas.run_sota_dataset")
            if plan["mode"] == "fixed-budget":
                internal = load(root / "worker" / "outcome.json")["rows"]
            else:
                internal = load(root / "worker" / "o" / "dataset_results.json")["assets"][0]["methods"]
            baselines = []
            for name in BASELINES:
                row = next(item for item in internal if item["id"] == name)
                baselines.append(actual_output(row, directory / "envelope" / name) if row.get("status") == "ok" else {"id": name, "status": row["status"]})
            guard = pipeline.dominance_guard_checks(baselines, reported)
            save(directory / "fresh_baseline_envelope.json", {"baselines": baselines, "quality_pass": guard[0], "storage_pass": guard[1]})
            if guard != (True, True):
                raise ValueError("Actual output fails its independently checked fresh baseline envelope")
        result.update(accepted=True, status="accepted", selected=reported,
            same_output_complete_cost_binding={"uv_sha256": reported["actual_uv_sha256"], "RGB8_sha256": reported["actual_rgb8_sha256"],
                "performance_sha256": digest(root / "worker" / "performance.json")})
    except UnsupportedVerificationChain as failure:
        result.update(status="inconclusive_unsupported_source_chain", validity="undetermined",
            error={"type": type(failure).__name__, "message": str(failure), "traceback": traceback.format_exc()})
    except Exception as failure:
        result.update(status="verification_failed_or_inconclusive",
            error={"type": type(failure).__name__, "message": str(failure), "traceback": traceback.format_exc()})
    save(directory / "result.json", result)
    save(directory / "manifest.json", {"artifacts": {str(path.relative_to(directory)): digest(path) for path in directory.rglob("*") if path.is_file()}})
    return result


def execute(plan: dict) -> None:
    if os.name != "nt":
        raise OSError("Published complete process-tree/working-set measurement currently requires Windows; no unmeasured substitute is silently reported")
    enable_runtime()
    require_source(PYTHON_ROOT / "sharedatlas" / "run_sota_dataset.py", SOURCE_SOTA)
    root = Path(plan["output"])
    root.mkdir(parents=True, exist_ok=False)
    save(root / "request.json", plan)
    inputs = {str(path): digest(path) for path in (Path(plan["mesh"]), Path(plan["executable"]), Path(__file__))}
    if plan["source_texture"]:
        inputs[plan["source_texture"]] = digest(Path(plan["source_texture"]))
    save(root / "input_bindings.json", inputs)
    implementation_bindings = {str(path.relative_to(ROOT)): digest(path)
        for path in sorted(PYTHON_ROOT.rglob("*.py"))}
    implementation_bindings[str(Path(__file__).relative_to(ROOT))] = digest(Path(__file__))
    save(root / "implementation_bindings.json", implementation_bindings)
    try:
        if plan["mode"] == "fixed-budget":
            fixed_algorithm(plan, root)
        elif plan["method"] == "conditioned":
            conditioned_size_algorithm(plan, root)
        else:
            standalone_size_algorithm(plan, root)
        selected = load(root / "selected.json")
        for relative, expected in implementation_bindings.items():
            if digest(ROOT / relative) != expected:
                raise ValueError(f"Release implementation changed during construction: {relative}")
        save(root / "completion.json", {"state": "construction_completed_pending_independent_QA" if selected and selected.get("status") == "ok" else "no_valid_selected_output",
            "version": VERSION, "historical_paper_ledger_replay": False,
            "selected": selected, "verify_in_separate_process": True})
    except BaseException as failure:
        save(root / "adapter_failure.json", {"type": type(failure).__name__, "message": str(failure), "traceback": traceback.format_exc(),
            "implicit_retry": False, "all_partial_outputs_preserved": True})
        raise
    finally:
        artifacts = {str(path.relative_to(root)): digest(path) for path in root.rglob("*") if path.is_file()}
        save(root / "construction_manifest.json", {"artifacts": artifacts, "independent_QA_included_in_method_time": False})


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    result.add_argument("--method", choices=("conditioned", "standalone"), required=True)
    result.add_argument("--mode", choices=("fixed-budget", "texture-size"), required=True)
    result.add_argument("--mesh", type=Path, required=True, help="Triangulated OBJ with complete face-corner source UVs")
    result.add_argument("--texture", type=Path, help="Optional source albedo; omitted means the paper procedural RGB signal")
    result.add_argument("--resolution", type=int, required=True, help="Prepared square source embedding / fixed allocation")
    result.add_argument("--input-texture-texels", type=int, help="Original source WH; required when not resolution squared")
    result.add_argument("--asset-id", default="asset")
    result.add_argument("--executable", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--timeout", type=int, default=600, help="Native watchdog seconds; does not change numerical search budgets. Standalone size retains its original no-watchdog native calls")
    result.add_argument("--execute", action="store_true", help="Explicitly execute this NEW run; omitted prints a plan and starts no algorithm")
    return result


if __name__ == "__main__":
    if sys.argv[1:2] == ["verify"]:
        verification = argparse.ArgumentParser(description="Separate actual-output QA; no algorithm/search/timing rerun", allow_abbrev=False)
        verification.add_argument("--run-dir", type=Path, required=True)
        verification.add_argument("--execute", action="store_true")
        arguments = verification.parse_args(sys.argv[2:])
        if arguments.execute:
            enable_runtime()
            report = verify_run(arguments.run_dir)
            print(json.dumps(report, indent=2))
            raise SystemExit(0 if report["accepted"] else 3 if report["status"] == "inconclusive_unsupported_source_chain" else 2)
        print(json.dumps({"verification_only": True, "run_dir": str(arguments.run_dir.resolve()), "algorithm_rerun": False}, indent=2))
    else:
        arguments = parser().parse_args()
        execution_plan = make_plan(arguments)
        if arguments.execute:
            execute(execution_plan)
        else:
            print(json.dumps(execution_plan, indent=2))
