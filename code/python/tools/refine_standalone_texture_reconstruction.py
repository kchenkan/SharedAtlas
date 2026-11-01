"""Standalone density search with independently fitted stored RGB8 textures."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from tools.refine_standalone_content_density import (
    certify_candidate, compact_anchor_source, unchanged_input_hashes,
)
from sharedatlas.content_adaptive_density import (
    ChartDensityOption, assemble_density_document, unique_chart_geometry,
)
from sharedatlas.paper_l2_stretch import l2_stretch, load_obj_face_uvs
from sharedatlas.paper_surface_metrics import prepare_surface_reference, save_rgb8
from tools.refine_complex10_standalone_chart_phase import resolve_source_uv
from sharedatlas.run_sota_dataset import load_json
from sharedatlas.stored_texture import stored_texture_descriptor
from sharedatlas.texture_reconstruction import VERSION, fit_rgb8_texture
from tools.refine_complex10_standalone_quality import fixed_target


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--asset", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-namespace", required=True)
    parser.add_argument("--relative-scales", type=float, nargs="+", default=[1, .875, .75, .625])
    parser.add_argument("--intrinsic-stretch-frontier", action="store_true",
                        help="Use own-A geometry only: propose a 1.5-stretch uniform scale on a 1/64 grid, plus a denser neighbor and unchanged control.")
    parser.add_argument("--maximum-iterations", type=int, default=48)
    parser.add_argument("--quadrature-per-axis", type=int, default=2)
    parser.add_argument("--quantization-passes", type=int, default=2)
    parser.add_argument("--training-domain", choices=("quadrature", "surface"), default="quadrature")
    parser.add_argument("--training-samples", type=int, default=1500000)
    parser.add_argument("--training-seed", type=int, default=20261029)
    parser.add_argument("--generic-view-weight", type=float, default=0.)
    parser.add_argument("--generic-view-size", type=int, default=128)
    parser.add_argument("--chart-phase", type=float, nargs=2, default=[0., 0.])
    parser.add_argument("--chart-factors", type=float, nargs="+",
                        help="Optional per-chart own-A density proposal; always paired with an unchanged control.")
    parser.add_argument("--sae-samples", type=int, default=200000)
    parser.add_argument("--quality-render-size", type=int, default=512)
    parser.add_argument("--executable", type=Path, default=repository / "build_fill/sharedatlas_eval.exe")
    args = parser.parse_args()
    if (not args.candidate_namespace.isalnum() or not 1 <= len(args.candidate_namespace) <= 24
            or not args.relative_scales or 1. not in args.relative_scales
            or any(not math.isfinite(s) or not 0 < s <= 1 for s in args.relative_scales)):
        parser.error("declare an alphanumeric namespace and scales in (0,1] including 1")
    if any(not math.isfinite(p) or not 0 <= p < 1 for p in args.chart_phase):
        parser.error("chart phases must lie in [0,1)")
    fixed_path, compact_path, output = args.fixed.resolve(), args.compact.resolve(), args.output.resolve()
    if output.exists() or fixed_path == compact_path:
        parser.error("output must be new and fixed/compact must be distinct")
    fixed, compact = load_json(fixed_path), load_json(compact_path)
    if any(d.get("experiment", {}).get("standalone_no_external_oracles") is not True
           for d in (fixed, compact)):
        parser.error("both inputs must be standalone")
    fixed_asset = next(a for a in fixed["assets"] if a["id"] == args.asset)
    asset = next(a for a in compact["assets"] if a["id"] == args.asset)
    anchor = fixed_target(fixed_asset)
    source_uv = resolve_source_uv(fixed_path.parent / "assets" / args.asset, anchor)
    if source_uv is None:
        raise ValueError("missing own fixed anchor UV")
    source = load_json(source_uv)
    if source.get("stored_texture") or source.get("texture_retiling"):
        raise ValueError("reconstruction search starts only from the original uncarved own A")
    _, groups = unique_chart_geometry(source)
    if args.chart_factors and (len(args.chart_factors) != len(groups)
                              or any(not math.isfinite(f) or not 0 < f <= 1 for f in args.chart_factors)):
        parser.error("chart-factors must give one factor in (0,1] per original chart")
    compact_source, _ = compact_anchor_source(compact_path.parent / "assets" / args.asset,
                                             asset["methods"], sha256(source_uv))
    mesh = Path(asset["mesh"]).resolve()
    texture_value = asset.get("common_input", {}).get("source_texture")
    source_texture = Path(texture_value).resolve() if texture_value else None
    tracked = {"fixed": fixed_path, "compact": compact_path, "source_uv": source_uv, "mesh": mesh}
    if source_texture:
        tracked["source_texture"] = source_texture
    hashes = {key: sha256(path) for key, path in tracked.items()}
    output.mkdir(parents=True, exist_ok=False)
    (output / "textures").mkdir()
    experiment = compact["experiment"]
    for key, actual in (("sae_samples", args.sae_samples), ("quality_render_size", args.quality_render_size)):
        expected = int(experiment.get(key, 200000 if key == "sae_samples" else 512))
        if actual != expected:
            parser.error(f"{key} must match the frozen own-A protocol ({expected})")
    gutter = int(experiment.get("gutter_px", 4))
    max_dimension = int(experiment.get("maximum_output_dimension", 2048))
    max_l2, max_linf = float(experiment.get("max_paper_l2", 1.55)), float(experiment.get("max_paper_linf", 3))
    input_resolution = int(asset.get("input_resolution", 1024))
    input_texels = int(asset.get("input_texture_texels", input_resolution**2))
    input_faces = load_obj_face_uvs(mesh)
    if args.intrinsic_stretch_frontier:
        own_stretch = l2_stretch(input_faces, source, input_resolution)
        required = max(float(own_stretch["l2_stretch"]), float(own_stretch["linf_stretch"])) / 1.5
        minimum_factor = min(1., math.ceil(required * 64) / 64)
        args.relative_scales = sorted({1., minimum_factor, min(1., minimum_factor + 2/64)}, reverse=True)
    command = [sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:]]
    configuration = {"version": VERSION, "generator": "standalone_reconstruction_density",
                     "command": command, "asset": args.asset,
                     "source_method_id": compact_source["id"],
                     "source_uv_sha256": hashes["source_uv"],
                     "input_paths": {k: str(p) for k, p in tracked.items()}, "input_hashes": hashes,
                     "relative_scales": args.relative_scales,
                     "chart_phase": args.chart_phase,
                     "chart_factors": args.chart_factors,
                     "intrinsic_stretch_frontier": args.intrinsic_stretch_frontier,
                     "proposal_stretch_reserve": 1.5 if args.intrinsic_stretch_frontier else None,
                     "solver": {"quadrature_per_axis": args.quadrature_per_axis,
                                "maximum_iterations": args.maximum_iterations,
                                "training_domain": args.training_domain, "training_samples": args.training_samples,
                                "training_seed": args.training_seed,
                                "generic_view_weight": args.generic_view_weight,
                                "generic_view_size": args.generic_view_size,
                                "quantization_passes": args.quantization_passes},
                     "quality_bounds": {"l2_stretch": max_l2, "linf_stretch": max_linf,
                                        "sae_rgb255": anchor["sae_rgb255"], "flip_mean": anchor["flip_mean"]},
                     "evaluation": {"sae_samples": args.sae_samples, "render_size": args.quality_render_size,
                                    "pixels_per_degree": 67, "padding": 2},
                     "external_baseline_inputs": [],
                     "fitting_uses_evaluation_samples_or_cameras": False,
                     "implementation_hashes": {name: sha256(repository / path) for name, path in {
                         "solver": "python/sharedatlas/texture_reconstruction.py",
                         "search": "python/tools/refine_standalone_texture_reconstruction.py",
                         "quality": "python/sharedatlas/paper_surface_metrics.py",
                         "generic_views": "python/sharedatlas/multiview_reconstruction.py",
                         "stored_texture": "python/sharedatlas/stored_texture.py"}.items()}}
    # Retain the precise implementation even when later development edits the
    # working copy; provenance hashes must resolve to recoverable source bytes.
    snapshot = output / "implementation_snapshot"
    snapshot.mkdir()
    for name, relative in {"solver": "python/sharedatlas/texture_reconstruction.py",
                           "search": "python/tools/refine_standalone_texture_reconstruction.py",
                           "quality": "python/sharedatlas/paper_surface_metrics.py",
                           "generic_views": "python/sharedatlas/multiview_reconstruction.py",
                           "stored_texture": "python/sharedatlas/stored_texture.py"}.items():
        shutil.copy2(repository / relative, snapshot / f"{name}.py")
    configuration_path = output / "configuration.json"
    configuration_path.write_text(json.dumps(configuration, indent=2), encoding="utf-8")
    config_sha = sha256(configuration_path)
    trace = {"configuration": str(configuration_path), "configuration_sha256": config_sha,
             "candidates": [], "completed": False, "external_baseline_inputs": []}
    started = time.perf_counter()
    def save() -> None:
        trace["search_seconds"] = time.perf_counter() - started
        (output / "search_manifest.json").write_text(json.dumps(trace, indent=2, allow_nan=False), encoding="utf-8")
    reference = prepare_surface_reference(mesh, None, args.sae_samples, args.quality_render_size, source_texture)
    recipes = [(scale, [scale] * len(groups)) for scale in args.relative_scales]
    if args.chart_factors:
        recipes = [(1., [1.] * len(groups)), (None, args.chart_factors)]
    for scale, factors in recipes:
        unchanged_input_hashes(tracked, hashes)
        token = hashlib.sha256(json.dumps([factors, config_sha]).encode()).hexdigest()[:12]
        candidate_id = f"sharedatlas_standalone_reconstruction_{args.candidate_namespace}_{token}"
        print(f"constructing {args.asset} scale={scale}", flush=True)
        choices = [ChartDensityOption(f, *args.chart_phase, 0, 0, 0, 0, 1) for f in factors]
        document = assemble_density_document(source, groups, choices, gutter_px=gutter,
                                              maximum_dimension=max_dimension,
                                              container_widths=[512, 768, 1024, 1280, 1536, 2048],
                                              source_uv_sha256=hashes["source_uv"])
        width, height = int(document["atlas_width"]), int(document["atlas_height"])
        uv = np.asarray([face["uv"] for face in document["faces"]])
        texture, stats = fit_rgb8_texture(reference, uv, width, height,
                                          maximum_iterations=args.maximum_iterations,
                                          samples_per_axis=args.quadrature_per_axis,
                                          training_domain=args.training_domain, training_samples=args.training_samples,
                                          training_seed=args.training_seed,
                                          generic_view_weight=args.generic_view_weight,
                                          generic_view_size=args.generic_view_size,
                                          quantization_passes=args.quantization_passes)
        png = output / "textures" / f"{candidate_id}.png"
        save_rgb8(png, texture)
        document["stored_texture"] = stored_texture_descriptor(png, document)
        document["texture_reconstruction_optimization"] = {
            **stats, "source_uv_sha256": hashes["source_uv"],
            "external_baseline_inputs": [], "uniform_factor_relative_to_own_A": scale,
            "chart_factors_relative_to_own_A": factors}
        print(f"fitted {width}x{height}; quadrature error {stats['training_rgb_squared_error_before']:.8g} -> {stats['training_rgb_squared_error_after']:.8g}", flush=True)
        record = certify_candidate(document, output / candidate_id, executable=args.executable.resolve(),
                                   mesh=mesh, repository=repository, gutter=gutter, input_faces=input_faces,
                                   input_resolution=input_resolution, input_texels=input_texels, reference=reference,
                                   source_texture=source_texture, sae_samples=args.sae_samples,
                                   render_size=args.quality_render_size, target=anchor,
                                   maximum_l2=max_l2, maximum_linf=max_linf)
        record.update(candidate_id=candidate_id, command=command, generator=configuration["generator"],
                      source_method_id=compact_source["id"], source_uv_sha256=hashes["source_uv"],
                      configuration=str(configuration_path), configuration_sha256=config_sha,
                      external_baseline_inputs=[], relative_factor=scale,
                      chart_factors=factors,
                      implementation_hashes=configuration["implementation_hashes"],
                      reconstruction=stats, stored_texture=document["stored_texture"])
        trace["candidates"].append(record)
        save()
        print(f"scale={scale}: {record['status']}; SAE={record.get('sae_rgb255')} FLIP={record.get('flip_mean')}", flush=True)
    unchanged_input_hashes(tracked, hashes)
    trace["completed"] = True
    save()
    print(f"completed: {output / 'search_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
