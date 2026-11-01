"""Five boundary-fixed UV steps on a frozen own RGB8 image, no registration."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

from sharedatlas.paper_l2_stretch import load_obj_face_uvs
from sharedatlas.paper_surface_metrics import prepare_surface_reference
from sharedatlas.stored_texture import load_stored_texture, stored_texture_descriptor
from sharedatlas.uv_micro_refinement import VERSION, refine_uv
from tools.explore_standalone_reconstruction_round2 import load, save_new, sha256
from tools.refine_complex10_standalone_chart_phase import resolve_source_uv
from tools.refine_complex10_standalone_quality import fixed_target
from tools.refine_standalone_content_density import certify_candidate, unchanged_input_hashes


def ordered_faces(document: dict, count: int) -> list[dict]:
    faces = sorted(document["faces"], key=lambda face: face["face"])
    if [face["face"] for face in faces] != list(range(count)):
        raise ValueError("Every physical face must occur exactly once")
    return faces


def checkpoint_document(source: dict, pixel_faces: np.ndarray, image: Path,
                        checkpoint: int, metadata: dict) -> dict:
    candidate = copy.deepcopy(source)
    dims = np.array([candidate["atlas_width"], candidate["atlas_height"]])
    for face in candidate["faces"]:
        face["uv"] = (pixel_faces[int(face["face"])]/dims).tolist()
    construction = {}
    for key in ("content_adaptive_density", "texture_reconstruction_optimization"):
        if key in candidate:
            construction[key] = candidate.pop(key)
    candidate["uv_micro_refinement"] = {**metadata, "checkpoint": checkpoint,
                                         "source_construction_metadata": construction}
    candidate["stored_texture"] = stored_texture_descriptor(image, candidate)
    return candidate


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--asset", default="isocharts_gargoyle")
    parser.add_argument("--source-quantizer", choices=("nearest", "floyd_steinberg_serpentine"),
                        default="floyd_steinberg_serpentine")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-namespace", required=True)
    parser.add_argument("--executable", type=Path, default=repository/"build_fill/sharedatlas_eval.exe")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9]{1,24}", args.candidate_namespace):
        parser.error("A short ASCII alphanumeric candidate namespace is required")
    output, fixed_path, source_manifest = args.output.resolve(), args.fixed.resolve(), args.source_manifest.resolve()
    if output.exists():
        parser.error("Refusing to overwrite an existing output directory")
    fixed, prior = load(fixed_path), load(source_manifest)
    if fixed.get("experiment", {}).get("standalone_no_external_oracles") is not True:
        parser.error("A frozen standalone own anchor is required")
    if prior.get("completed") is not True or prior.get("external_baseline_inputs") != []:
        parser.error("A completed own-only source experiment is required")
    prior_config_path = Path(prior["configuration"]).resolve()
    if sha256(prior_config_path) != prior["configuration_sha256"]:
        raise ValueError("Source experiment configuration hash mismatch")
    prior_config = load(prior_config_path)
    if prior_config.get("asset") != args.asset or prior_config.get("external_baseline_inputs") != []:
        raise ValueError("Source experiment asset/provenance mismatch")
    matches = [item for item in prior["candidates"] if item.get("relative_factor") == .296875
               and item.get("quantizer") == args.source_quantizer]
    if len(matches) != 1:
        raise ValueError("Exactly one declared source factor/quantizer is required")
    source_record = matches[0]
    source_uv = Path(source_record["uv"]).resolve()
    if sha256(source_uv) != source_record["uv_sha256"]:
        raise ValueError("Source candidate UV hash mismatch")
    source = load(source_uv)
    if source.get("texture_retiling") or not source.get("stored_texture"):
        raise ValueError("Prototype requires an ordinary explicitly stored RGB8 source")
    asset = next(item for item in fixed["assets"] if item["id"] == args.asset)
    anchor = fixed_target(asset)
    anchor_uv = resolve_source_uv(fixed_path.parent/"assets"/args.asset, anchor)
    if anchor_uv is None or source_record["source_uv_sha256"] != sha256(anchor_uv):
        raise ValueError("Source was not constructed from this unchanged own A")
    anchor_document = load(anchor_uv)
    mesh = Path(asset["mesh"]).resolve()
    texture_value = asset.get("common_input", {}).get("source_texture")
    texture_path = Path(texture_value).resolve() if texture_value else None
    source_png = Path(source["stored_texture"]["path"]).resolve()
    tracked = {"fixed": fixed_path, "source_manifest": source_manifest, "source_configuration": prior_config_path,
               "source_uv": source_uv, "anchor_uv": anchor_uv, "source_png": source_png, "mesh": mesh}
    if texture_path:
        tracked["reference_texture"] = texture_path
    hashes = {name: sha256(path) for name, path in tracked.items()}
    input_faces = load_obj_face_uvs(mesh)
    source_faces, anchor_faces = ordered_faces(source, len(input_faces)), ordered_faces(anchor_document, len(input_faces))
    width, height = int(source["atlas_width"]), int(source["atlas_height"])
    source_uv_faces = np.asarray([face["uv"] for face in source_faces])
    pixels = load_stored_texture(source["stored_texture"], source_uv_faces, width, height)
    experiment = fixed["experiment"]
    if int(experiment.get("sae_samples", 200000)) != 200000 or int(experiment.get("quality_render_size", 512)) != 512:
        raise ValueError("Frozen formal evaluation protocol differs")
    resolution = int(asset.get("input_resolution", 1024))
    input_texels = int(asset.get("input_texture_texels", resolution**2))
    gutter = int(experiment.get("gutter_px", 4))
    l2_max, linf_max = float(experiment.get("max_paper_l2", 1.55)), float(experiment.get("max_paper_linf", 3))
    output.mkdir(parents=True, exist_ok=False)
    fixed_png = output/"fixed_texture.png"
    fixed_png.write_bytes(source_png.read_bytes())
    snapshot = output/"implementation_snapshot"
    snapshot.mkdir()
    implementations = {"optimizer": "python/sharedatlas/uv_micro_refinement.py",
                       "driver": "python/tools/explore_standalone_uv_micro.py",
                       "surface_metrics": "python/sharedatlas/paper_surface_metrics.py",
                       "stored_texture": "python/sharedatlas/stored_texture.py",
                       "certification": "python/tools/refine_standalone_content_density.py",
                       "stretch": "python/sharedatlas/paper_l2_stretch.py",
                       "render": "python/sharedatlas/render_textured_model.py"}
    implementation_hashes = {}
    for name, relative in implementations.items():
        encoded = (repository/relative).read_bytes()
        (snapshot/f"{name}.py").write_bytes(encoded)
        implementation_hashes[name] = hashlib.sha256(encoded).hexdigest()
    command = [sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:]]
    configuration = {"version": VERSION, "generator": "standalone_uv_micro_sampling",
                     "asset": args.asset, "command": command,
                     "source_candidate_id": source_record["candidate_id"],
                     "source_method_id": source_record["source_method_id"],
                     "input_paths": {name: str(path) for name, path in tracked.items()}, "input_hashes": hashes,
                     "implementation_hashes": implementation_hashes, "validator_sha256": sha256(args.executable.resolve()),
                     "source_quantizer": args.source_quantizer, "source_relative_factor": .296875,
                     "checkpoints": [0, 1, 3, 5], "iterations": 5, "maximum_offset_px": .15,
                     "training_samples": 100000, "training_seed": 20261031,
                     "training_domain": "independent physical-area samples, not formal metric samples or cameras",
                     "offset_regularizer": 1e-6, "laplacian_regularizer": 1e-6,
                     "lsmr_maximum_iterations": 40, "line_search_exponents": list(range(11)),
                     "maximum_attempts_per_iteration": 2, "freeze_blocking_vertices_after_failed_line_search": True,
                     "minimum_input_relative_sigma": 1/1.5, "maximum_own_A_relative_sigma": 1.,
                     "all_chart_boundary_vertices_frozen": True,
                     "quality_bounds": {"l2_stretch": l2_max, "linf_stretch": linf_max,
                                        "sae_rgb255": anchor["sae_rgb255"], "flip_mean": anchor["flip_mean"]},
                     "evaluation": {"sae_samples": 200000, "render_size": 512, "pixels_per_degree": 67, "padding": 2},
                     "external_baseline_inputs": [], "registered_or_fed_back_to_search": False,
                     "whole_trajectory_computed_before_formal_checkpoint_evaluation": True,
                     "RGB8_pixels_immutable": True}
    config_path = output/"configuration.json"
    save_new(config_path, configuration)
    config_hash = sha256(config_path)
    trace = {"configuration": str(config_path), "configuration_sha256": config_hash,
             "external_baseline_inputs": [], "completed": False, "candidates": []}
    started = time.perf_counter()

    def save_trace() -> None:
        trace["search_seconds"] = time.perf_counter()-started
        (output/"search_manifest.json").write_text(json.dumps(trace, indent=2, allow_nan=False), encoding="utf-8")

    save_trace()
    reference = prepare_surface_reference(mesh, None, 200000, 512, texture_path)
    if len(reference.faces) != len(input_faces):
        raise ValueError("Reference mesh face order/count mismatch")
    print(f"{args.asset}: start fixed five-step internal UV refinement", flush=True)
    try:
        states, optimization = refine_uv(reference, pixels, source_uv_faces*np.array([width, height]),
                                         np.array([face["chart"] for face in source_faces]),
                                         np.asarray(input_faces)*resolution,
                                         np.asarray([face["uv"] for face in anchor_faces])*
                                         np.array([anchor_document["atlas_width"], anchor_document["atlas_height"]]))
    except Exception as error:
        trace.update(status="optimization_failed", error=f"{type(error).__name__}: {error}")
        save_trace()
        raise
    save_new(output/"optimization_trace.json", optimization)
    print(f"training complete; movable vertices={optimization['initial_interior_nodes']}", flush=True)
    for step in (0, 1, 3, 5):
        unchanged_input_hashes(tracked, hashes)
        token = hashlib.sha256(f"{config_hash}:{step}".encode()).hexdigest()[:12]
        candidate_id = f"sharedatlas_standalone_uvmicro_{args.candidate_namespace}_{token}"
        metadata = {"version": VERSION, "source_uv_sha256": hashes["source_uv"],
                    "anchor_uv_sha256": hashes["anchor_uv"], "fixed_texture_sha256": hashes["source_png"],
                    "configuration_sha256": config_hash, "external_baseline_inputs": [],
                    "maximum_offset_px": .15, "boundary_exactly_unchanged": optimization["boundary_exactly_unchanged"]}
        candidate = checkpoint_document(source, states[step], fixed_png, step, metadata)
        record = {"candidate_id": candidate_id, "generator": configuration["generator"], "command": command,
                  "checkpoint": step, "source_method_id": source_record["source_method_id"],
                  "source_uv_sha256": hashes["source_uv"], "anchor_uv_sha256": hashes["anchor_uv"],
                  "configuration": str(config_path), "configuration_sha256": config_hash,
                  "implementation_hashes": implementation_hashes, "external_baseline_inputs": [],
                  "stored_texture": candidate["stored_texture"], "certified": False}
        probe_start = time.perf_counter()
        try:
            record.update(certify_candidate(candidate, output/candidate_id, executable=args.executable.resolve(),
                                           mesh=mesh, repository=repository, gutter=gutter, input_faces=input_faces,
                                           input_resolution=resolution, input_texels=input_texels, reference=reference,
                                           source_texture=texture_path, sae_samples=200000, render_size=512, target=anchor,
                                           maximum_l2=l2_max, maximum_linf=linf_max))
        except Exception as error:
            record.update(status="failed", error=f"{type(error).__name__}: {error}")
        record["probe_seconds"] = time.perf_counter()-probe_start
        trace["candidates"].append(record)
        save_trace()
        print(f"checkpoint={step}: {record['status']} SAE={record.get('sae_rgb255')} FLIP={record.get('flip_mean')}", flush=True)
    unchanged_input_hashes(tracked, hashes)
    if sha256(fixed_png) != hashes["source_png"] or sha256(config_path) != config_hash:
        raise RuntimeError("Frozen image or configuration changed")
    for name, expected in implementation_hashes.items():
        if sha256(snapshot/f"{name}.py") != expected:
            raise RuntimeError("Implementation snapshot changed")
    trace.update(completed=True, all_inputs_unchanged=True, fixed_RGB8_pixels_unchanged=True)
    save_trace()
    print(f"completed: {output/'search_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
