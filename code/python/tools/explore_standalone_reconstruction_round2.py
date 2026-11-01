"""Finite own-anchor density/phase/reconstruction grid; no external inputs.

The ten proposals and ranking rules are frozen before fitting. All successful
and unsuccessful probes are retained. Shelf layouts are intermediates for later
carving, never registered by this tool or presented as final atlas improvements.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np

from sharedatlas.content_adaptive_density import ChartDensityOption, assemble_density_document, unique_chart_geometry
from sharedatlas.paper_l2_stretch import l2_stretch, load_obj_face_uvs
from sharedatlas.paper_surface_metrics import prepare_surface_reference, save_rgb8
from sharedatlas.stored_texture import stored_texture_descriptor
from tools.refine_complex10_standalone_chart_phase import resolve_source_uv
from tools.refine_complex10_standalone_quality import fixed_target
from tools.refine_standalone_content_density import certify_candidate, compact_anchor_source, unchanged_input_hashes


VERSION = "own-anchor-reconstruction-finite-grid-v1"
EVALUATION = {"sae_samples": 200000, "render_size": 512, "pixels_per_degree": 67, "padding": 2}
RANK_KEYS = ("output_texture_texels", "sae_rgb255", "flip_mean", "l2_stretch", "linf_stretch")


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_new(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def proposal_grid(own_stretch: dict[str, float]) -> list[dict[str, Any]]:
    maximum = max(own_stretch["l2_stretch"], own_stretch["linf_stretch"])
    if not math.isfinite(maximum) or maximum <= 0:
        raise ValueError("A positive finite own-A stretch is required")
    factor = min(1., math.ceil(maximum / 1.5 * 64) / 64)
    recipes = [
        ("own_A_control", 1., (0., 0.), "surface", 1500000, 48, 2, 2),
        ("density_center", factor, (0., 0.), "surface", 3000000, 96, 4, 2),
        ("density_lower", max(1/64, factor-1/64), (0., 0.), "surface", 3000000, 96, 4, 2),
        ("density_upper", min(1., factor+1/64), (0., 0.), "surface", 3000000, 96, 4, 2),
        ("quadrature_center", factor, (0., 0.), "quadrature", 1500000, 96, 4, 4),
        ("quadrature_phase_x", factor, (.25, 0.), "quadrature", 1500000, 96, 4, 4),
        ("quadrature_phase_y", factor, (0., .25), "quadrature", 1500000, 96, 4, 4),
        ("quadrature_phase_half", factor, (.5, .5), "quadrature", 1500000, 96, 4, 4),
        ("surface_phase_xy", factor, (.75, .25), "surface", 3000000, 96, 4, 2),
        ("surface_phase_yx", factor, (.25, .75), "surface", 3000000, 96, 4, 2),
    ]
    return [{"probe_index": i, "branch": name, "factor": f, "phase_px": list(phase),
             "solver": {"training_domain": domain, "training_samples": count,
                        "training_seed": 20261029, "maximum_iterations": iterations,
                        "quantization_passes": passes, "samples_per_axis": axis,
                        "regularization": 1e-6, "relative_tolerance": 1e-5}}
            for i, (name, f, phase, domain, count, iterations, passes, axis) in enumerate(recipes)]


def pareto_ids(records: list[dict[str, Any]]) -> list[str]:
    """Own feasible candidates only; lexicographic ordering is not admission."""
    feasible = [record for record in records if record.get("certified") is True]
    def vector(record: dict[str, Any]) -> tuple[float, ...]:
        return tuple(float(record[key]) for key in RANK_KEYS) + (-float(record["occupancy"]),)
    front = []
    for candidate in feasible:
        values = vector(candidate)
        dominated = any(all(a <= b for a, b in zip(vector(other), values, strict=True))
                        and any(a < b for a, b in zip(vector(other), values, strict=True))
                        for other in feasible if other is not candidate)
        if not dominated:
            front.append(candidate)
    return [item["candidate_id"] for item in sorted(front, key=lambda item: (*vector(item), item["candidate_id"]))]


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--asset", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-namespace", required=True)
    parser.add_argument("--executable", type=Path, default=repository / "build_fill/sharedatlas_eval.exe")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9]{1,24}", args.candidate_namespace):
        parser.error("candidate namespace must be 1-24 ASCII alphanumeric characters")
    fixed_path, compact_path, output = args.fixed.resolve(), args.compact.resolve(), args.output.resolve()
    if fixed_path == compact_path or output.exists():
        parser.error("require distinct frozen inputs and a new output directory")
    fixed, compact = load(fixed_path), load(compact_path)
    if any(item.get("experiment", {}).get("standalone_no_external_oracles") is not True for item in (fixed, compact)):
        parser.error("both inputs must be standalone")
    fixed_asset = next(asset for asset in fixed["assets"] if asset["id"] == args.asset)
    asset = next(asset for asset in compact["assets"] if asset["id"] == args.asset)
    anchor = fixed_target(fixed_asset)
    source_uv = resolve_source_uv(fixed_path.parent / "assets" / args.asset, anchor)
    if source_uv is None:
        raise ValueError("Own anchor UV artifact is missing")
    source = load(source_uv)
    if source.get("stored_texture") or source.get("texture_retiling"):
        raise ValueError("Only the original ordinary own A is a source")
    _, groups = unique_chart_geometry(source)
    compact_source, compact_uv = compact_anchor_source(compact_path.parent / "assets" / args.asset,
                                                      asset["methods"], sha256(source_uv))
    mesh = Path(asset["mesh"]).resolve()
    texture_value = asset.get("common_input", {}).get("source_texture")
    texture = Path(texture_value).resolve() if texture_value else None
    tracked = {"fixed": fixed_path, "compact": compact_path, "source_uv": source_uv,
               "compact_source_uv": compact_uv, "mesh": mesh}
    if texture:
        tracked["source_texture"] = texture
    hashes = {name: sha256(path) for name, path in tracked.items()}
    experiment = compact["experiment"]
    if (int(experiment.get("sae_samples", 200000)) != EVALUATION["sae_samples"]
            or int(experiment.get("quality_render_size", 512)) != EVALUATION["render_size"]):
        raise ValueError("Frozen own-A evaluation protocol differs")
    gutter, maximum_dimension = int(experiment.get("gutter_px", 4)), int(experiment.get("maximum_output_dimension", 2048))
    maximum_l2, maximum_linf = float(experiment.get("max_paper_l2", 1.55)), float(experiment.get("max_paper_linf", 3))
    resolution = int(asset.get("input_resolution", 1024))
    texels = int(asset.get("input_texture_texels", resolution**2))
    input_faces = load_obj_face_uvs(mesh)
    own_stretch = l2_stretch(input_faces, source, resolution)
    recipes = proposal_grid(own_stretch)
    output.mkdir(parents=True, exist_ok=False)
    (output / "textures").mkdir()
    snapshot = output / "implementation_snapshot"
    snapshot.mkdir()
    implementations = {
        "solver": "python/sharedatlas/texture_reconstruction.py",
        "search": "python/tools/explore_standalone_reconstruction_round2.py",
        "quality": "python/sharedatlas/paper_surface_metrics.py",
        "stored_texture": "python/sharedatlas/stored_texture.py",
        "density_geometry": "python/sharedatlas/content_adaptive_density.py",
        "certification": "python/tools/refine_standalone_content_density.py",
    }
    implementation_hashes = {}
    for name, path in implementations.items():
        data = (repository / path).read_bytes()
        (snapshot / f"{name}.py").write_bytes(data)
        implementation_hashes[name] = hashlib.sha256(data).hexdigest()
    spec = importlib.util.spec_from_file_location("round2_frozen_reconstruction_solver", snapshot / "solver.py")
    solver = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = solver
    spec.loader.exec_module(solver)
    command = [sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:]]
    configuration = {
        "version": VERSION, "generator": "standalone_reconstruction_density", "command": command,
        "asset": args.asset, "source_method_id": compact_source["id"],
        "source_uv_sha256": hashes["source_uv"], "input_paths": {k: str(p) for k, p in tracked.items()},
        "input_hashes": hashes, "implementation_hashes": implementation_hashes,
        "solver_snapshot_version": solver.VERSION, "evaluation": EVALUATION,
        "quality_bounds": {"l2_stretch": maximum_l2, "linf_stretch": maximum_linf,
                           "sae_rgb255": anchor["sae_rgb255"], "flip_mean": anchor["flip_mean"]},
        "own_A_stretch": own_stretch, "proposal_stretch_reserve": 1.5,
        "proposals": recipes, "maximum_full_probes": len(recipes),
        "proposal_derivation": "own-A raw stretch only, ceil to 1/64 at 1.5 reserve; fixed density, phase, and solver grid",
        "ranking": {"feasibility": "unchanged own-A SAE/FLIP and declared stretch bounds",
                    "pareto_minimize": list(RANK_KEYS), "pareto_maximize": ["occupancy"],
                    "ordered_by": [*RANK_KEYS, "negative occupancy", "candidate_id"],
                    "all_candidates_retained": True, "temporary_shelf_not_final_storage_improvement": True},
        "external_baseline_inputs": [], "fitting_uses_evaluation_samples_or_cameras": False,
    }
    config_path = output / "configuration.json"
    save_new(config_path, configuration)
    config_hash = sha256(config_path)
    trace = {"configuration": str(config_path), "configuration_sha256": config_hash,
             "candidates": [], "completed": False, "external_baseline_inputs": [],
             "registered_or_fed_back_to_search": False}
    started = time.perf_counter()
    def checkpoint() -> None:
        trace["search_seconds"] = time.perf_counter()-started
        trace["own_feasible_pareto_candidate_ids"] = pareto_ids(trace["candidates"])
        (output / "search_manifest.json").write_text(json.dumps(trace, indent=2, allow_nan=False), encoding="utf-8")
    checkpoint()
    reference = prepare_surface_reference(mesh, None, EVALUATION["sae_samples"], EVALUATION["render_size"], texture)
    for recipe in recipes:
        unchanged_input_hashes(tracked, hashes)
        token = hashlib.sha256(json.dumps([config_hash, recipe], sort_keys=True).encode()).hexdigest()[:12]
        candidate_id = f"sharedatlas_standalone_reconstruction_{args.candidate_namespace}_{token}"
        record: dict[str, Any] = {"candidate_id": candidate_id, "command": command,
                                 "generator": configuration["generator"], "source_method_id": compact_source["id"],
                                 "source_uv_sha256": hashes["source_uv"], "configuration": str(config_path),
                                 "configuration_sha256": config_hash, "implementation_hashes": implementation_hashes,
                                 "proposal": recipe, "relative_factor": recipe["factor"],
                                 "external_baseline_inputs": [], "certified": False}
        probe_started = time.perf_counter()
        print(f"{args.asset} probe={recipe['probe_index']} {recipe['branch']} factor={recipe['factor']} phase={recipe['phase_px']}", flush=True)
        try:
            choices = [ChartDensityOption(recipe["factor"], *recipe["phase_px"], 0, 0, 0, 0, 1) for _ in groups]
            document = assemble_density_document(source, groups, choices, gutter_px=gutter,
                                                 maximum_dimension=maximum_dimension,
                                                 container_widths=[512, 768, 1024, 1280, 1536, 2048],
                                                 source_uv_sha256=hashes["source_uv"])
            width, height = int(document["atlas_width"]), int(document["atlas_height"])
            uv = np.asarray([face["uv"] for face in sorted(document["faces"], key=lambda f: f["face"])])
            pixels = uv*np.asarray((width, height))
            a, b = pixels[:, 1]-pixels[:, 0], pixels[:, 2]-pixels[:, 0]
            record["geometric_covered_area_px"] = float(.5*np.abs(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]).sum())
            image, statistics = solver.fit_rgb8_texture(reference, uv, width, height, padding=2, **recipe["solver"])
            png = output / "textures" / f"{candidate_id}.png"
            save_rgb8(png, image)
            document["stored_texture"] = stored_texture_descriptor(png, document)
            document["texture_reconstruction_optimization"] = {
                **statistics, "source_uv_sha256": hashes["source_uv"], "external_baseline_inputs": [],
                "uniform_factor_relative_to_own_A": recipe["factor"],
                "chart_factors_relative_to_own_A": [recipe["factor"]]*len(groups),
                "chart_phase_px": recipe["phase_px"], "finite_grid_version": VERSION}
            validation = certify_candidate(
                document, output / candidate_id, executable=args.executable.resolve(), mesh=mesh,
                repository=repository, gutter=gutter, input_faces=input_faces,
                input_resolution=resolution, input_texels=texels, reference=reference,
                source_texture=texture, sae_samples=EVALUATION["sae_samples"], render_size=EVALUATION["render_size"],
                target=anchor, maximum_l2=maximum_l2, maximum_linf=maximum_linf)
            record.update(validation, reconstruction=statistics, stored_texture=document["stored_texture"])
        except Exception as error:
            record.update(status="failed", error=f"{type(error).__name__}: {error}")
        record["probe_seconds"] = time.perf_counter()-probe_started
        trace["candidates"].append(record)
        checkpoint()
        print(f"{args.asset} probe={recipe['probe_index']} status={record['status']} SAE={record.get('sae_rgb255')} FLIP={record.get('flip_mean')}", flush=True)
    unchanged_input_hashes(tracked, hashes)
    for name, expected in implementation_hashes.items():
        if sha256(snapshot / f"{name}.py") != expected:
            raise RuntimeError("Frozen implementation snapshot changed")
    if sha256(config_path) != config_hash:
        raise RuntimeError("Frozen search configuration changed")
    trace.update(completed=True, all_inputs_unchanged=True)
    checkpoint()
    print(f"completed: {output / 'search_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
