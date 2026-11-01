"""Rebuild frozen n22 source recipes from raw meshes, never cached RGB8.

This is a new performance-only replay helper. It does not change the frozen
n22 code, candidates, selection, or measurements. A measured execution includes
the declared native own-layout recipe and CPU geometry/RGB8 construction of
the two frozen proposals. Historical development exploration is not replayed.
Old source pixels are opened only after construction to prove equality.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
from PIL import Image

from sharedatlas.chart_phase_refinement import integer_recrop_document
from sharedatlas.content_adaptive_density import (
    ChartDensityOption, assemble_density_document, unique_chart_geometry,
)
from sharedatlas.paper_surface_metrics import (
    SurfaceMetricReference, load_obj, load_obj_uv_faces, load_rgb_texture, save_rgb8,
)
from sharedatlas.stored_texture import geometry_sha256, stored_texture_descriptor
from sharedatlas.texture_reconstruction import fit_rgb8_texture


VERSION = "frozen-standalone-cpu-source-replay-v1"
FORBIDDEN = {"quality-ensemble", "xatlas", "xatlas-common", "chameleon-reference",
             "fastatlas-official-shader", "tabi-cpu-port", "tabi-inspired-proxy"}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_new(path: Path, document: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")


def prepare_fitting_reference(mesh: Path, source_texture_path: Path | None = None) -> SurfaceMetricReference:
    """Load the construction signal without SAE samples or evaluation cameras.

    The CPU fitter accesses only geometry, signal vertices, and optional source
    UV/image fields. Its own independent training quadrature/surface samples
    are constructed inside fit_rgb8_texture and remain part of the algorithm.
    """
    vertices, faces = load_obj(mesh)
    source_uv = load_obj_uv_faces(mesh, len(faces)) if source_texture_path else None
    texture = load_rgb_texture(source_texture_path) if source_texture_path else None
    return SurfaceMetricReference(vertices=vertices, faces=faces, signal_vertices=vertices.copy(),
        sample_face_indices=np.empty(0, dtype=np.int32),
        sample_barycentrics=np.empty((0, 3), dtype=np.float64),
        sample_reference_colors=np.empty((0, 3), dtype=np.float64),
        view_gbuffers=[], reference_render=np.empty((0, 0, 3), dtype=np.float64),
        repeat_mapped_member_components=0,
        source_signal=("source diffuse albedo sampled through original UVs" if texture is not None
                       else "continuous correspondence-aware diagnostic RGB"),
        source_uv_faces=source_uv, source_texture=texture)


def validated_native_command(provenance: dict) -> list[str]:
    """Allow only the historical own integer-oracle construction command."""
    command = list(map(str, provenance.get("command", [])))
    if (not command or any(token in FORBIDDEN for token in command)
            or provenance.get("external_baseline_inputs", [])):
        raise ValueError("Native anchor command is missing or uses competing inputs")
    required = ("--mesh", "--packing-oracle", "--output", "--uv-output", "--diagnostic-output")
    for flag in required:
        if command.count(flag) != 1 or command.index(flag) + 1 == len(command):
            raise ValueError(f"Anchor command requires one bound {flag}")
    if command[command.index("--packing-oracle") + 1] != "integer":
        raise ValueError("Only the own integer-oracle anchor is allowed")
    return command


def anchor_recipe(uv_path: Path, expected_sha256: str, *, visited: set[Path] | None = None) -> dict:
    """Compile the raw native recipe and optional integer-only recrop chain."""
    uv_path = uv_path.resolve()
    seen = set() if visited is None else set(visited)
    if uv_path in seen:
        raise ValueError("Cyclic own-anchor lineage")
    seen.add(uv_path)
    if digest(uv_path) != expected_sha256:
        raise ValueError("Frozen own-anchor UV changed")
    document = load(uv_path)
    if document.get("stored_texture") or document.get("texture_retiling"):
        raise ValueError("Own anchor must be ordinary untextured geometry")
    provenance_path = uv_path.parent / "run_provenance.json"
    provenance = load(provenance_path)
    if provenance.get("external_baseline_inputs", []):
        raise ValueError("Own-anchor provenance declares an external input")
    recipe = {"expected_uv": str(uv_path), "expected_uv_sha256": expected_sha256,
              "expected_geometry_sha256": geometry_sha256(document),
              "provenance": str(provenance_path), "provenance_sha256": digest(provenance_path)}
    if provenance.get("generator") == "standalone_integer_recrop":
        source_provenance = Path(provenance["source_provenance"]).resolve()
        if digest(source_provenance) != provenance["source_provenance_sha256"]:
            raise ValueError("Integer-recrop parent provenance changed")
        parent_uv = source_provenance.parent / "uv.json"
        padding = document.get("integer_recrop", {}).get("outer_padding_px")
        if not isinstance(padding, int) or padding < 0:
            raise ValueError("Integer-recrop padding must be explicitly recorded")
        recipe.update(kind="integer_recrop", outer_padding=padding,
                      parent=anchor_recipe(parent_uv, digest(parent_uv), visited=seen))
    else:
        command = validated_native_command(provenance)
        mesh = Path(command[command.index("--mesh") + 1]).resolve()
        if digest(mesh) != provenance.get("mesh_sha256"):
            raise ValueError("Native anchor input mesh hash mismatch")
        recipe.update(kind="native_integer", command=command, mesh=str(mesh),
                      mesh_sha256=digest(mesh),
                      executable_sha256=provenance["implementations"]["sharedatlas_eval"])
    return recipe


def solver_parameters(metadata: dict, configuration: dict) -> tuple[dict, str]:
    """Recover actual recorded fit settings, rejecting optimized GPU checkpoints."""
    kind = "ordinary_cpu_fit"
    statistics = metadata
    if "checkpoint_step" in metadata:
        if metadata["checkpoint_step"] != 0 or not isinstance(metadata.get("initialization"), dict):
            raise ValueError("Only a QAT step-zero CPU initializer can be replayed on CPU")
        statistics = metadata["initialization"]
        kind = "qat_step_zero_cpu_initializer"
    domain = statistics.get("training_domain", "quadrature")
    if (statistics.get("version") == "surface-quadrature-reconstruction-v1"
            and domain == "independent regular candidate-UV quadrature, physical-area weighted"):
        domain = "quadrature"
    if domain not in ("quadrature", "surface"):
        raise ValueError("Unknown independent reconstruction training domain")
    defaults = configuration.get("solver", {})
    seed = statistics.get("training_seed", defaults.get("training_seed", 20261029))
    if seed is None and domain == "quadrature":
        seed = 20261029  # Unused by deterministic quadrature; old stats store null.
    parameters = {
        "padding": 2,
        "samples_per_axis": int(statistics.get("samples_per_axis", defaults.get("quadrature_per_axis", 2))),
        "maximum_iterations": int(statistics.get("maximum_iterations", defaults.get("maximum_iterations", 48))),
        "relative_tolerance": float(statistics.get("relative_tolerance", 1e-5)),
        "regularization": float(statistics.get("regularization", 1e-6)),
        "quantization_passes": int(statistics.get("quantization_passes", defaults.get("quantization_passes", 2))),
        "training_domain": domain,
        "training_samples": int(statistics.get("training_sample_count", defaults.get("training_samples", 1500000))),
        "training_seed": int(seed),
        "generic_view_weight": float(defaults.get("generic_view_weight", 0.)),
        "generic_view_size": int(defaults.get("generic_view_size", 128)),
    }
    # Legacy quadrature metadata calls its count quadrature_samples; that count
    # is an observed result, not the unrelated random-surface sample parameter.
    if domain == "quadrature":
        parameters["training_samples"] = int(defaults.get("training_samples", 1500000))
    if (parameters["maximum_iterations"] <= 0 or parameters["samples_per_axis"] < 2
            or parameters["quantization_passes"] < 0
            or not all(math.isfinite(parameters[k]) and parameters[k] > 0
                       for k in ("relative_tolerance", "regularization"))
            or parameters["generic_view_weight"] != 0):
        raise ValueError("Unsupported or invalid frozen CPU fit parameters")
    return parameters, kind


def discover_source_recipes(worker_root: Path) -> list[dict]:
    """Read only frozen own recipes; no baseline or quality target is used."""
    worker_root = worker_root.resolve()
    plan = load(worker_root / "plan.json")
    inventory_paths = [Path(p) for p in plan["input_hashes"] if Path(p).name == "inventory.json"]
    if len(inventory_paths) != 1:
        raise ValueError("Exactly one frozen own inventory is required")
    inventory_path = inventory_paths[0]
    if digest(inventory_path) != plan["input_hashes"][str(inventory_path)]:
        raise ValueError("Frozen inventory changed")
    inventory = load(inventory_path)
    if inventory.get("completed") is not True or inventory.get("external_baseline_inputs") != []:
        raise ValueError("Frozen own inventory is not complete or independent")
    rows = {r["candidate_id"]: r for r in inventory["candidates"]}
    recipes = []
    for source in plan["source_plans"]:
        row = rows[source["input_candidate_id"]]
        configuration_path = Path(row["source_configuration"])
        if digest(configuration_path) != row["source_configuration_sha256"]:
            raise ValueError("Historical CPU reconstruction configuration changed")
        configuration = load(configuration_path)
        if configuration.get("external_baseline_inputs") != []:
            raise ValueError("Reconstruction configuration is not independent")
        original_uv = Path(source["original_uv"])
        if digest(original_uv) != row["uv_sha256"]:
            raise ValueError("Frozen candidate UV changed")
        original = load(original_uv)
        density = original["content_adaptive_density"]
        metadata = original["texture_reconstruction_optimization"]
        parameters, replay_kind = solver_parameters(metadata, configuration)
        own_uv = Path(configuration["input_paths"]["source_uv"])
        own_sha = configuration["source_uv_sha256"]
        if metadata["source_uv_sha256"] != own_sha or density["source_uv_sha256"] != own_sha:
            raise ValueError("Source reconstruction does not bind the own-anchor geometry")
        factors, phases = density["chart_factors"], density["chart_phases_px"]
        if (not factors or len(factors) != len(phases)
                or any(not math.isfinite(float(f)) or not 0 < f <= 1 for f in factors)
                or any(len(p) != 2 or any(not math.isfinite(float(v)) or not 0 <= v < 1 for v in p) for p in phases)):
            raise ValueError("Invalid frozen density or phase assignment")
        texture = row["stored_texture"]
        if texture["sha256"] != source["source_png_sha256"]:
            raise ValueError("Frozen source RGB8 binding changed")
        recipes.append({"version": VERSION, "asset_id": configuration["asset"],
            "source_index": source["source_index"], "candidate_id": row["candidate_id"],
            "source_configuration": str(configuration_path), "source_configuration_sha256": digest(configuration_path),
            "original_uv": str(original_uv), "original_uv_sha256": digest(original_uv),
            "anchor": anchor_recipe(own_uv, own_sha), "source_uv_sha256": own_sha,
            "factors": factors, "phases": phases, "solver": parameters, "replay_kind": replay_kind,
            "gutter_px": 4, "maximum_dimension": 2048,
            "container_widths": [512, 768, 1024, 1280, 1536, 2048],
            "expected_geometry_sha256": texture["geometry_sha256"],
            "expected_texture_path": texture["path"], "expected_texture_sha256": texture["sha256"],
            "historical_search_cost_included": False, "external_baseline_inputs": []})
    return recipes


def rebuild_own_anchor(recipe: dict, output: Path, executable: Path, *, repository: Path | None = None,
                       run_native: Any = None) -> dict:
    """Run raw mesh -> own native layout -> optional integer recrop anew."""
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if recipe["kind"] == "integer_recrop":
        parent = rebuild_own_anchor(recipe["parent"], output / "p", executable,
                                    repository=repository, run_native=run_native)
        document = integer_recrop_document(parent["document"], outer_padding=recipe["outer_padding"])
        proof = {"kind": "integer_recrop", "parent_proof": parent["proof"],
                 "outer_padding": recipe["outer_padding"]}
        save_new(output / "uv.json", document)
    elif recipe["kind"] == "native_integer":
        if digest(executable) != recipe["executable_sha256"]:
            raise ValueError("Native implementation differs from frozen own layout")
        if digest(Path(recipe["mesh"])) != recipe["mesh_sha256"]:
            raise ValueError("Raw mesh changed")
        command = list(recipe["command"])
        command[0] = str(executable.resolve())
        replacements = {"--output": output / "metrics.json", "--uv-output": output / "uv.json",
                        "--diagnostic-output": output / "validity.json"}
        for flag, path in replacements.items():
            if len(str(path)) >= 240:
                raise ValueError("Native replay output path is too long")
            command[command.index(flag) + 1] = str(path)
        native = subprocess.run if run_native is None else run_native
        completed = native(command, cwd=repository, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", check=False)
        save_new(output / "native_process.json", {"command": command, "exit_code": completed.returncode,
            "stdout": completed.stdout, "stderr": completed.stderr})
        if completed.returncode or load(output / "validity.json").get("valid") is not True:
            raise ValueError("Raw-input own-anchor construction failed")
        document = load(output / "uv.json")
        proof = {"kind": "native_integer", "raw_mesh_sha256": recipe["mesh_sha256"],
                 "executable_sha256": recipe["executable_sha256"], "command": command}
    else:
        raise ValueError("Unsupported own-anchor recipe")
    actual_geometry = geometry_sha256(document)
    if actual_geometry != recipe["expected_geometry_sha256"]:
        raise ValueError("Rebuilt own anchor differs from frozen geometry")
    proof.update(raw_input_rebuilt=True, expected_geometry_sha256=recipe["expected_geometry_sha256"],
                 actual_geometry_sha256=actual_geometry, cached_geometry_used_for_construction=False,
                 expected_uv_sha256=recipe["expected_uv_sha256"],
                 rebuilt_uv_sha256=digest(output / "uv.json"), external_baseline_inputs=[])
    save_new(output / "anchor_replay_proof.json", proof)
    return {"document": document, "uv_path": str(output / "uv.json"), "proof": proof}


def replay_source(recipe: dict, fresh_anchor: dict, reference: Any, output: Path, *, verify: bool = True) -> dict:
    """Construct source geometry/RGB8, then verify every stored pixel post hoc."""
    if (fresh_anchor.get("proof", {}).get("raw_input_rebuilt") is not True
            or geometry_sha256(fresh_anchor["document"]) != recipe["anchor"]["expected_geometry_sha256"]):
        raise ValueError("A freshly rebuilt, matching own anchor is required")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = copy.deepcopy(fresh_anchor["document"])
    _, groups = unique_chart_geometry(source)
    if len(groups) != len(recipe["factors"]):
        raise ValueError("Fresh own-anchor chart count differs")
    choices = [ChartDensityOption(factor, *phase, 0, 0, 0, 0, 1)
               for factor, phase in zip(recipe["factors"], recipe["phases"], strict=True)]
    document = assemble_density_document(source, groups, choices, gutter_px=recipe["gutter_px"],
        maximum_dimension=recipe["maximum_dimension"], container_widths=recipe["container_widths"],
        source_uv_sha256=recipe["source_uv_sha256"])
    actual_geometry = geometry_sha256(document)
    if actual_geometry != recipe["expected_geometry_sha256"]:
        raise ValueError("Fresh density construction differs from frozen geometry")
    width, height = int(document["atlas_width"]), int(document["atlas_height"])
    uv = np.asarray([f["uv"] for f in sorted(document["faces"], key=lambda f: f["face"])])
    image, statistics = fit_rgb8_texture(reference, uv, width, height, **recipe["solver"])
    png = output / "source.png"
    save_rgb8(png, image)
    document["stored_texture"] = stored_texture_descriptor(png, document)
    document["texture_reconstruction_optimization"] = {**statistics,
        "source_uv_sha256": recipe["source_uv_sha256"], "external_baseline_inputs": [],
        "chart_factors_relative_to_own_A": recipe["factors"],
        "performance_replay_kind": recipe["replay_kind"]}
    save_new(output / "source_uv.json", document)
    proof = {"version": VERSION, "candidate_id": recipe["candidate_id"],
        "raw_anchor_rebuilt": True, "cpu_reconstruction_executed": True,
        "cached_png_used_for_construction": False, "expected_geometry_sha256": recipe["expected_geometry_sha256"],
        "actual_geometry_sha256": actual_geometry, "solver": recipe["solver"],
        "replay_kind": recipe["replay_kind"], "verification_pending": not verify,
        "historical_development_search_cost_included": False, "external_baseline_inputs": []}
    if verify:
        proof.update(verify_replay(recipe, output / "source_uv.json", png))
        save_new(output / "source_replay_proof.json", proof)
    else:
        save_new(output / "source_replay_construction.json", proof)
    return {"document": document, "uv_path": str(output / "source_uv.json"),
            "png_path": str(png), "proof": proof}


def verify_replay(recipe: dict, uv_path: Path, png: Path) -> dict:
    """Post-build verification, suitable for a separate unmeasured process."""
    document = load(uv_path)
    actual_geometry = geometry_sha256(document)
    if actual_geometry != recipe["expected_geometry_sha256"]:
        raise ValueError("Replayed source geometry differs from the frozen reference")
    # Only now open historical pixels, strictly for equality proof. They have
    # not been an input to either geometry construction or texture fitting.
    expected_png = Path(recipe["expected_texture_path"])
    if digest(expected_png) != recipe["expected_texture_sha256"]:
        raise ValueError("Post-build frozen pixel reference changed")
    with Image.open(expected_png) as old_image, Image.open(png) as new_image:
        if old_image.mode != "RGB" or new_image.mode != "RGB":
            raise ValueError("Source replay requires actual RGB8")
        expected, actual = np.asarray(old_image), np.asarray(new_image)
    equal = expected.shape == actual.shape and np.array_equal(expected, actual)
    proof = {"version": VERSION, "candidate_id": recipe["candidate_id"],
        "cached_png_used_for_construction": False, "expected_geometry_sha256": recipe["expected_geometry_sha256"],
        "actual_geometry_sha256": actual_geometry, "expected_png_sha256": recipe["expected_texture_sha256"],
        "actual_png_sha256": digest(png), "all_pixels_identical": bool(equal),
        "solver": recipe["solver"], "replay_kind": recipe["replay_kind"],
        "verification_pending": False,
        "historical_development_search_cost_included": False, "external_baseline_inputs": []}
    if not equal:
        raise ValueError("CPU reconstruction differs from frozen RGB8 pixels")
    return proof
