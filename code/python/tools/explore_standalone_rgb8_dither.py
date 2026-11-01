"""Finite standalone RGB8 quantization experiment, with unchanged full metrics."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

from sharedatlas.content_adaptive_density import ChartDensityOption, assemble_density_document, unique_chart_geometry
from sharedatlas.paper_l2_stretch import load_obj_face_uvs
from sharedatlas.paper_surface_metrics import prepare_surface_reference, save_rgb8
from sharedatlas.reconstruction_dither import BLOCK_QUANTIZERS, JOINT_QUANTIZERS, QUANTIZERS, VERSION, continuous_initializer, quantize_rgb8
from sharedatlas.stored_texture import stored_texture_descriptor
from tools.explore_standalone_reconstruction_round2 import load, save_new, sha256
from tools.refine_complex10_standalone_chart_phase import resolve_source_uv
from tools.refine_complex10_standalone_quality import fixed_target
from tools.refine_standalone_content_density import certify_candidate, compact_anchor_source, unchanged_input_hashes


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--asset", default="isocharts_gargoyle")
    parser.add_argument("--relative-scales", type=float, nargs="+", default=[.296875])
    parser.add_argument("--training-domain", choices=("quadrature", "surface"), default="quadrature")
    parser.add_argument("--quantizer-family", choices=("standard", "joint_palette", "block_round"), default="standard")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-namespace", required=True)
    parser.add_argument("--executable", type=Path, default=repository / "build_fill/sharedatlas_eval.exe")
    args = parser.parse_args()
    if (not re.fullmatch(r"[A-Za-z0-9]{1,24}", args.candidate_namespace)
            or not args.relative_scales or any(f not in (.296875, .265625) for f in args.relative_scales)
            or len(set(args.relative_scales)) != len(args.relative_scales)):
        parser.error("Use a fresh ASCII namespace and the declared density values only")
    if args.quantizer_family != "standard" and (args.training_domain != "surface" or args.relative_scales != [.296875]):
        parser.error("Joint controls are limited to surface training at density 0.296875")
    quantizers = {"standard": QUANTIZERS, "joint_palette": JOINT_QUANTIZERS,
                  "block_round": BLOCK_QUANTIZERS}[args.quantizer_family]
    fixed_path, compact_path, output = args.fixed.resolve(), args.compact.resolve(), args.output.resolve()
    if output.exists() or fixed_path == compact_path:
        parser.error("New output and distinct frozen inputs required")
    fixed, compact = load(fixed_path), load(compact_path)
    if any(d.get("experiment", {}).get("standalone_no_external_oracles") is not True for d in (fixed, compact)):
        parser.error("Own standalone inputs required")
    fixed_asset = next(a for a in fixed["assets"] if a["id"] == args.asset)
    asset = next(a for a in compact["assets"] if a["id"] == args.asset)
    anchor = fixed_target(fixed_asset)
    source_uv = resolve_source_uv(fixed_path.parent / "assets" / args.asset, anchor)
    if source_uv is None:
        raise ValueError("Original own-A UV artifact required")
    source = load(source_uv)
    if source.get("stored_texture") or source.get("texture_retiling"):
        raise ValueError("Only an ordinary original own A is supported")
    _, groups = unique_chart_geometry(source)
    source_method, compact_uv = compact_anchor_source(compact_path.parent / "assets" / args.asset, asset["methods"], sha256(source_uv))
    mesh = Path(asset["mesh"]).resolve()
    texture_value = asset.get("common_input", {}).get("source_texture")
    texture = Path(texture_value).resolve() if texture_value else None
    tracked = {"fixed": fixed_path, "compact": compact_path, "source_uv": source_uv, "compact_source_uv": compact_uv, "mesh": mesh}
    if texture:
        tracked["source_texture"] = texture
    hashes = {name: sha256(path) for name, path in tracked.items()}
    experiment = compact["experiment"]
    if int(experiment.get("sae_samples", 200000)) != 200000 or int(experiment.get("quality_render_size", 512)) != 512:
        raise ValueError("Frozen evaluation protocol differs")
    gutter, dimension = int(experiment.get("gutter_px", 4)), int(experiment.get("maximum_output_dimension", 2048))
    maximum_l2, maximum_linf = float(experiment.get("max_paper_l2", 1.55)), float(experiment.get("max_paper_linf", 3))
    resolution = int(asset.get("input_resolution", 1024))
    texels = int(asset.get("input_texture_texels", resolution**2))
    output.mkdir(parents=True, exist_ok=False)
    (output / "textures").mkdir()
    snapshot = output / "implementation_snapshot"
    snapshot.mkdir()
    implementations = {"quantizers": "python/sharedatlas/reconstruction_dither.py",
                       "quadrature_source": "python/sharedatlas/texture_reconstruction.py",
                       "search": "python/tools/explore_standalone_rgb8_dither.py",
                       "quality": "python/sharedatlas/paper_surface_metrics.py",
                       "stored_texture": "python/sharedatlas/stored_texture.py"}
    implementation_hashes = {}
    for name, path in implementations.items():
        data = (repository/path).read_bytes()
        (snapshot/f"{name}.py").write_bytes(data)
        implementation_hashes[name] = hashlib.sha256(data).hexdigest()
    spec = importlib.util.spec_from_file_location("dither_frozen_quadrature", snapshot/"quadrature_source.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    command = [sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:]]
    config = {"version": VERSION, "generator": "standalone_reconstruction_density", "command": command,
              "asset": args.asset, "source_method_id": source_method["id"], "source_uv_sha256": hashes["source_uv"],
              "input_paths": {k: str(p) for k, p in tracked.items()}, "input_hashes": hashes,
              "implementation_hashes": implementation_hashes,
              "relative_scales": args.relative_scales, "quantizer_family": args.quantizer_family,
              "quantizers": list(quantizers),
              "joint_palette": {"luminance_weights": [.2126, .7152, .0722], "cost_weights": [16, 64],
                                "construction_cost": "sum RGB error squared + w * (linear Y error / mean sRGB-to-linear slope) squared",
                                "construction_cost_is_not_a_reported_metric": True} if args.quantizer_family == "joint_palette" else None,
              "block_round": {"origins_xy": [[0, 0], [1, 0], [0, 1], [1, 1]],
                              "modes_d_h_v_c_weights": [64, 4, 4, 1], "choices_per_channel": 16,
                              "boundary_rule": "nearest; no cropping or UV changes",
                              "construction_cost_is_not_a_reported_metric": True} if args.quantizer_family == "block_round" else None,
              "initializer": {"training_domain": args.training_domain, "samples_per_axis": 2,
                              "training_samples": 1500000, "training_seed": 20261029,
                              "maximum_iterations": 48, "relative_tolerance": 1e-5, "regularization": 1e-6},
              "bayer_channel_offsets_yx": [[0, 0], [3, 4], [5, 3]],
              "evaluation": {"sae_samples": 200000, "render_size": 512, "pixels_per_degree": 67, "padding": 2},
              "quality_bounds": {"l2_stretch": maximum_l2, "linf_stretch": maximum_linf,
                                 "sae_rgb255": anchor["sae_rgb255"], "flip_mean": anchor["flip_mean"]},
              "external_baseline_inputs": [], "float_outputs_are_never_formal_results": True,
              "all_quantizer_results_retained_without_selection": True, "registered_or_fed_back_to_search": False}
    config_path = output/"configuration.json"
    save_new(config_path, config)
    config_hash = sha256(config_path)
    trace = {"configuration": str(config_path), "configuration_sha256": config_hash,
             "completed": False, "candidates": [], "external_baseline_inputs": []}
    started = time.perf_counter()
    def checkpoint() -> None:
        trace["search_seconds"] = time.perf_counter()-started
        (output/"search_manifest.json").write_text(json.dumps(trace, indent=2, allow_nan=False), encoding="utf-8")
    checkpoint()
    reference = prepare_surface_reference(mesh, None, 200000, 512, texture)
    input_faces = load_obj_face_uvs(mesh)
    for factor in args.relative_scales:
        unchanged_input_hashes(tracked, hashes)
        document = assemble_density_document(source, groups, [ChartDensityOption(factor, 0, 0, 0, 0, 0, 0, 1) for _ in groups],
                                             gutter_px=gutter, maximum_dimension=dimension,
                                             container_widths=[512, 768, 1024, 1280, 1536, 2048], source_uv_sha256=hashes["source_uv"])
        width, height = int(document["atlas_width"]), int(document["atlas_height"])
        uv = np.asarray([f["uv"] for f in sorted(document["faces"], key=lambda f: f["face"])])
        print(f"{args.asset} factor={factor} continuous construction {width}x{height}", flush=True)
        floating, statistics = continuous_initializer(reference, uv, width, height,
                                                       quadrature=module.reconstruction_quadrature,
                                                       surface_sampler=module.surface_training_samples,
                                                       training_domain=args.training_domain)
        for quantizer in quantizers:
            token = hashlib.sha256(json.dumps([config_hash, factor, quantizer]).encode()).hexdigest()[:12]
            candidate_id = f"sharedatlas_standalone_reconstruction_{args.candidate_namespace}_{token}"
            record = {"candidate_id": candidate_id, "command": command, "generator": config["generator"],
                      "source_method_id": source_method["id"], "source_uv_sha256": hashes["source_uv"],
                      "configuration": str(config_path), "configuration_sha256": config_hash,
                      "implementation_hashes": implementation_hashes, "external_baseline_inputs": [],
                      "relative_factor": factor, "quantizer": quantizer, "certified": False}
            probe_start = time.perf_counter()
            try:
                pixels = quantize_rgb8(floating, quantizer)
                png = output/"textures"/f"{candidate_id}.png"
                save_rgb8(png, pixels.astype(np.float64)/255)
                candidate = copy.deepcopy(document)
                candidate["stored_texture"] = stored_texture_descriptor(png, candidate)
                candidate["texture_reconstruction_optimization"] = {
                    **statistics, "quantizer": quantizer, "quantization_passes": 0,
                    "source_uv_sha256": hashes["source_uv"], "external_baseline_inputs": [],
                    "uniform_factor_relative_to_own_A": factor, "stored_representation": "ordinary RGB8 PNG"}
                validation = certify_candidate(candidate, output/candidate_id, executable=args.executable.resolve(),
                                               mesh=mesh, repository=repository, gutter=gutter, input_faces=input_faces,
                                               input_resolution=resolution, input_texels=texels, reference=reference,
                                               source_texture=texture, sae_samples=200000, render_size=512, target=anchor,
                                               maximum_l2=maximum_l2, maximum_linf=maximum_linf)
                record.update(validation, reconstruction=candidate["texture_reconstruction_optimization"],
                              stored_texture=candidate["stored_texture"])
            except Exception as error:
                record.update(status="failed", error=f"{type(error).__name__}: {error}")
            record["probe_seconds"] = time.perf_counter()-probe_start
            trace["candidates"].append(record)
            checkpoint()
            print(f"factor={factor} {quantizer}: {record['status']} SAE={record.get('sae_rgb255')} FLIP={record.get('flip_mean')}", flush=True)
    unchanged_input_hashes(tracked, hashes)
    for name, expected in implementation_hashes.items():
        if sha256(snapshot/f"{name}.py") != expected:
            raise RuntimeError("Implementation snapshot changed")
    if sha256(config_path) != config_hash:
        raise RuntimeError("Declared experiment configuration changed")
    trace.update(completed=True, all_inputs_unchanged=True)
    checkpoint()
    print(f"completed: {output/'search_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
