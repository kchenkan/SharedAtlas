"""Own-anchor RGB8 QAT proposals using independent FLIP training domains.

Training checkpoints are selected before any formal SAE/FLIP certification.
This tool never registers candidates or changes existing fixed/compact inputs.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from sharedatlas.content_adaptive_density import ChartDensityOption, assemble_density_document, unique_chart_geometry
from sharedatlas.paper_l2_stretch import load_obj_face_uvs
from sharedatlas.paper_surface_metrics import prepare_surface_reference, save_rgb8
try:
    from sharedatlas.quantization_aware_reconstruction import (
        GENERIC_CAMERAS, INTEGER_VERSION, OFFICIAL_COMMIT, OFFICIAL_PATH, OFFICIAL_SHA256, TEXTURE_VERSION, VERSION,
        load_training_signal, train_rgb8_integer_descent, train_rgb8_quantization, train_rgb8_texture_plane,
    )
except ModuleNotFoundError as error:
    if error.name == "torch":
        raise SystemExit("This optional QAT developer tool requires PyTorch with CUDA; the ordinary CPU atlas pipeline does not.") from error
    raise
from sharedatlas.stored_texture import stored_texture_descriptor
from sharedatlas.texture_reconstruction import fit_rgb8_texture, reconstruction_quadrature, surface_training_samples
from sharedatlas.reconstruction_dither import continuous_initializer
from tools.refine_complex10_standalone_chart_phase import resolve_source_uv
from tools.refine_complex10_standalone_quality import fixed_target
from tools.refine_standalone_content_density import certify_candidate, compact_anchor_source, unchanged_input_hashes
from tools.standalone_small_experiment import load, save_new


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def initialize_rgb8(signal, uv, width: int, height: int, *,
                    training_domain: str = "quadrature", maximum_iterations: int = 48):
    """Fit only independent source samples; no formal-evaluation data is passed."""
    return fit_rgb8_texture(signal, uv, width, height,
        maximum_iterations=maximum_iterations, samples_per_axis=2, quantization_passes=2,
        training_domain=training_domain, training_samples=1500000,
        training_seed=20261029, generic_view_weight=0.)


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixed", "compact", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--asset", required=True)
    parser.add_argument("--candidate-namespace", required=True)
    parser.add_argument("--relative-scales", nargs="+", type=float, default=[.296875, .265625])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--optimizer", choices=("ste-adam", "integer-descent"), default="ste-adam")
    parser.add_argument("--quantization-domain", choices=("generic-views", "texture-plane"), default="generic-views")
    parser.add_argument("--checkpoints", nargs="+", type=int, default=[0, 50, 100, 200])
    parser.add_argument("--learning-rate", type=float, default=1./(255.*8.))
    parser.add_argument("--training-size", type=int, choices=(128, 256), default=256)
    parser.add_argument("--surface-samples", type=int, default=131072)
    parser.add_argument("--training-seed", type=int, default=2026102907)
    parser.add_argument("--surface-weight", type=float, default=512.)
    parser.add_argument("--prior-weight", type=float, default=1.)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--initial-ls-iterations", type=int, default=48)
    parser.add_argument("--initial-training-domain", choices=("quadrature", "surface"), default="quadrature")
    parser.add_argument("--executable", type=Path, default=repo / "build_fill/sharedatlas_eval.exe")
    args = parser.parse_args()
    texture_domain = args.quantization_domain == "texture-plane"
    if texture_domain and (args.optimizer != "integer-descent" or args.initial_training_domain != "surface"):
        parser.error("Texture-plane mode requires integer-descent and independent surface initialization")
    if (not args.candidate_namespace.isalnum() or len(args.candidate_namespace) > 24
            or not args.relative_scales or any(not np.isfinite(x) or not 0 < x <= 1 for x in args.relative_scales)
            or args.steps <= 0 or any(x < 0 or x > args.steps for x in args.checkpoints)):
        parser.error("Predeclare valid namespace, scales in (0,1], steps, and checkpoint steps")
    fixed_path, compact_path, output = args.fixed.resolve(), args.compact.resolve(), args.output.resolve()
    if output.exists() or fixed_path == compact_path:
        parser.error("Output must be a new directory; fixed and compact must differ")
    fixed, compact = load(fixed_path), load(compact_path)
    if any(d.get("experiment", {}).get("standalone_no_external_oracles") is not True for d in (fixed, compact)):
        parser.error("Both input experiments must be standalone")
    fixed_asset = next(a for a in fixed["assets"] if a["id"] == args.asset)
    asset = next(a for a in compact["assets"] if a["id"] == args.asset)
    anchor = fixed_target(fixed_asset)
    source_uv = resolve_source_uv(fixed_path.parent / "assets" / args.asset, anchor)
    if source_uv is None:
        raise ValueError("Missing own frozen anchor UV")
    source = load(source_uv)
    if source.get("stored_texture") or source.get("texture_retiling") or source.get("repeat_groups"):
        raise ValueError("QAT starts from the original uncarved, unique own-A UV")
    source_method, _ = compact_anchor_source(compact_path.parent / "assets" / args.asset,
                                             asset["methods"], sha256(source_uv))
    mesh = Path(asset["mesh"]).resolve()
    texture_value = asset.get("common_input", {}).get("source_texture")
    source_texture = Path(texture_value).resolve() if texture_value else None
    experiment = compact["experiment"]
    if int(experiment.get("sae_samples", 200000)) != 200000 or int(experiment.get("quality_render_size", 512)) != 512:
        raise ValueError("This QAT protocol retains formal SAE=200k and render size=512")
    tracked = {"fixed": fixed_path, "compact": compact_path, "source_uv": source_uv, "mesh": mesh,
               "official_pytorch_flip": OFFICIAL_PATH}
    if source_texture is not None:
        tracked["source_texture"] = source_texture
    hashes = {name: sha256(path) for name, path in tracked.items()}
    if hashes["official_pytorch_flip"] != OFFICIAL_SHA256:
        raise ValueError("Pinned official training loss changed")
    implementations = {
        "solver": repo / "python/sharedatlas/quantization_aware_reconstruction.py",
        "search": Path(__file__), "initializer": repo / "python/sharedatlas/texture_reconstruction.py",
        "quality": repo / "python/sharedatlas/paper_surface_metrics.py",
        "stored_texture": repo / "python/sharedatlas/stored_texture.py", "official_pytorch_flip": OFFICIAL_PATH,
    }
    if texture_domain:
        implementations["continuous_initializer"] = repo / "python/sharedatlas/reconstruction_dither.py"
    implementation_hashes = {name: sha256(path) for name, path in implementations.items()}
    command = [sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:]]
    version = TEXTURE_VERSION if texture_domain else (INTEGER_VERSION if args.optimizer == "integer-descent" else VERSION)
    training_cameras = () if texture_domain else GENERIC_CAMERAS
    configuration = {
        "version": version, "generator": "standalone_reconstruction_density", "variant": "quantization-aware RGB8",
        "asset": args.asset, "source_method_id": source_method["id"], "source_uv_sha256": hashes["source_uv"],
        "command": command, "input_paths": {k: str(p) for k, p in tracked.items()}, "input_hashes": hashes,
        "relative_scales": args.relative_scales,
        "training": {"optimizer": args.optimizer, "quantization_domain": args.quantization_domain,
            "cameras": training_cameras, "size": None if texture_domain else args.training_size, "steps": args.steps,
            "checkpoints": sorted(set((0, args.steps, *args.checkpoints))), "learning_rate": args.learning_rate,
            "surface_samples": args.surface_samples, "seed": args.training_seed,
            "surface_weight": args.surface_weight, "prior_weight": args.prior_weight,
            "device": args.device, "pixels_per_degree": 67.,
            "initializer": f"independent {args.initial_training_domain} RGB8 LS",
            "initial_training_domain": args.initial_training_domain,
            "initial_training_samples": 1500000 if args.initial_training_domain == "surface" else None,
            "initial_training_seed": 20261029 if args.initial_training_domain == "surface" else None,
            "initial_ls_iterations": args.initial_ls_iterations,
            "float_target_is_construction_only": texture_domain,
            "texture_plane_active_region": "bilinear geometry support plus 2px; inactive target=initial RGB8" if texture_domain else None,
            "integer_candidate_batches": [256,64,16,1] if args.optimizer == "integer-descent" else None,
            "integer_spatial_color_classes": [4,4] if args.optimizer == "integer-descent" else None,
            "integer_early_stop_unchanged_classes": 32 if args.optimizer == "integer-descent" else None,
            "checkpoint_selection": "Fixed steps plus best declared-domain training loss; not formal certification scores"},
        "formal_evaluation": {"sae_samples": 200000, "render_size": 512, "native_flip": "flip-evaluator 1.7", "padding": 2},
        "quality_bounds": {"l2_stretch": experiment.get("max_paper_l2", 1.55),
            "linf_stretch": experiment.get("max_paper_linf", 3.), "sae_rgb255": anchor["sae_rgb255"], "flip_mean": anchor["flip_mean"]},
        "official_training_loss_commit": OFFICIAL_COMMIT, "official_training_loss_sha256": OFFICIAL_SHA256,
        "external_baseline_inputs": [], "evaluation_samples_or_cameras_used_for_fitting": False,
        "implementation_hashes": implementation_hashes,
    }
    output.mkdir(parents=True, exist_ok=False)
    save_new(output / "configuration.json", configuration)
    snapshot = output / "implementation_snapshot"
    snapshot.mkdir()
    for name, path in implementations.items():
        shutil.copy2(path, snapshot / f"{name}.py")
    shutil.copy2(OFFICIAL_PATH.parent / "LICENSE", snapshot / "NVIDIA_FLIP_LICENSE")
    config_hash = sha256(output / "configuration.json")
    trace = {"configuration": str(output / "configuration.json"), "configuration_sha256": config_hash,
             "completed": False, "external_baseline_inputs": [], "training_runs": [], "candidates": []}
    started = time.perf_counter()
    signal = load_training_signal(mesh, source_texture)
    _, groups = unique_chart_geometry(source)
    input_faces = load_obj_face_uvs(mesh)
    gutter = int(experiment.get("gutter_px", 4))
    formal_reference = None
    for factor in args.relative_scales:
        unchanged_input_hashes(tracked, hashes)
        document = assemble_density_document(source, groups,
            [ChartDensityOption(factor, 0, 0, 0, 0, 0, 0, 1) for _ in groups],
            gutter_px=gutter, maximum_dimension=int(experiment.get("maximum_output_dimension", 2048)),
            container_widths=[512, 768, 1024, 1280, 1536, 2048], source_uv_sha256=hashes["source_uv"])
        width, height = document["atlas_width"], document["atlas_height"]
        uv = np.asarray([face["uv"] for face in document["faces"]])
        float_target = None
        if texture_domain:
            float_target, initial_stats = continuous_initializer(signal, uv, width, height,
                quadrature=reconstruction_quadrature, surface_sampler=surface_training_samples,
                training_domain="surface", training_samples=1500000, training_seed=20261029,
                maximum_iterations=args.initial_ls_iterations)
            initial = np.rint(float_target*255)/255.
            initial_stats["rgb8_initializer_quantizer"] = "nearest"
        else:
            initial, initial_stats = initialize_rgb8(signal, uv, width, height,
                maximum_iterations=args.initial_ls_iterations, training_domain=args.initial_training_domain)
        print(f"QAT factor={factor}, {width}x{height}; domain={args.quantization_domain}; training cameras={training_cameras}", flush=True)
        optimizer = train_rgb8_texture_plane if texture_domain else (train_rgb8_integer_descent if args.optimizer == "integer-descent" else train_rgb8_quantization)
        optimizer_options = {} if args.optimizer == "integer-descent" else {"learning_rate": args.learning_rate}
        if texture_domain:
            optimizer_options.update(float_target=float_target, padding=2)
        checkpoints, statistics = optimizer(signal, uv, initial,
            device=args.device, steps=args.steps, checkpoints=tuple(args.checkpoints),
            training_size=args.training_size,
            surface_samples=args.surface_samples, training_seed=args.training_seed,
            surface_weight=args.surface_weight, prior_weight=args.prior_weight,
            progress=lambda item: print(json.dumps(item), flush=True), **optimizer_options)
        trace["training_runs"].append({"factor": factor, **statistics})
        # Only now construct evaluation samples/views. Neither arrays nor scores
        # are available to the optimizer or the training-checkpoint selector.
        if formal_reference is None:
            formal_reference = prepare_surface_reference(mesh, None, 200000, 512, source_texture)
        for checkpoint in checkpoints:
            token = hashlib.sha256(json.dumps([config_hash, factor, checkpoint["step"]]).encode()).hexdigest()[:12]
            candidate_id = f"sharedatlas_standalone_reconstruction_{args.candidate_namespace}_{token}"
            candidate = copy.deepcopy(document)
            png = output / "textures" / f"{candidate_id}.png"
            save_rgb8(png, checkpoint["rgb8"].astype(np.float64)/255.)
            candidate["stored_texture"] = stored_texture_descriptor(png, candidate)
            candidate["texture_reconstruction_optimization"] = {
                "version": version, "source_uv_sha256": hashes["source_uv"],
                "uniform_factor_relative_to_own_A": factor, "chart_factors_relative_to_own_A": [factor]*len(groups),
                "external_baseline_inputs": [], "evaluation_samples_or_cameras_used_for_fitting": False,
                "initialization": initial_stats, "checkpoint_step": checkpoint["step"],
                "checkpoint_training": checkpoint["training"], "generic_training_cameras": training_cameras,
                "quantization_domain": args.quantization_domain,
                "float_target_is_construction_only": texture_domain,
                "device": statistics["device"], "device_name": statistics["device_name"],
                "official_training_loss_commit": OFFICIAL_COMMIT, "official_training_loss_sha256": OFFICIAL_SHA256,
                "stored_representation": "ordinary RGB8 PNG",
            }
            record = certify_candidate(candidate, output / candidate_id, executable=args.executable.resolve(),
                mesh=mesh, repository=repo, gutter=gutter, input_faces=input_faces,
                input_resolution=int(asset.get("input_resolution", 1024)),
                input_texels=int(asset.get("input_texture_texels", 1024**2)), reference=formal_reference,
                source_texture=source_texture, sae_samples=200000, render_size=512, target=anchor,
                maximum_l2=float(experiment.get("max_paper_l2", 1.55)), maximum_linf=float(experiment.get("max_paper_linf", 3.)))
            record.update(candidate_id=candidate_id, relative_factor=factor, checkpoint_step=checkpoint["step"],
                command=command, generator="standalone_reconstruction_density", source_method_id=source_method["id"],
                source_uv_sha256=hashes["source_uv"], configuration=str(output / "configuration.json"),
                configuration_sha256=config_hash, implementation_hashes=implementation_hashes,
                external_baseline_inputs=[], stored_texture=candidate["stored_texture"],
                reconstruction=candidate["texture_reconstruction_optimization"])
            trace["candidates"].append(record)
            trace["search_seconds"] = time.perf_counter()-started
            (output / "search_manifest.json").write_text(json.dumps(trace, indent=2, allow_nan=False), encoding="utf-8")
            print(f"step={checkpoint['step']}: {record['status']}, SAE={record.get('sae_rgb255')}, FLIP={record.get('flip_mean')}", flush=True)
    unchanged_input_hashes(tracked, hashes)
    trace.update(completed=True, search_seconds=time.perf_counter()-started)
    (output / "search_manifest.json").write_text(json.dumps(trace, indent=2, allow_nan=False), encoding="utf-8")
    print(output / "search_manifest.json", flush=True)


if __name__ == "__main__":
    main()
