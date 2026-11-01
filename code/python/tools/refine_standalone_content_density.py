"""Generate and certify content-adaptive density sources from a frozen own A.

This first-stage tool never registers results or changes fixed/compact JSON.
It retains certified intermediate shelf layouts for later rigid carving.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from sharedatlas.content_adaptive_density import (
    VERSION, assemble_density_document, choice_signature, coordinate_proposals,
    initial_assignments, measure_chart_options,
)
from sharedatlas.paper_l2_stretch import l2_stretch, load_obj_face_uvs
from sharedatlas.paper_surface_metrics import evaluate_surface_metrics, prepare_surface_reference
from sharedatlas.run_sota_dataset import (
    FLIP_EQUIVALENCE_TOLERANCE, SANDER_REPORTING_EQUALITY_TOLERANCE,
    load_json, sha256,
)
from tools.refine_complex10_standalone_chart_phase import resolve_source_uv
from tools.refine_complex10_standalone_quality import candidate_namespace, fixed_target


def unchanged_input_hashes(paths: dict[str, Path], hashes: dict[str, str]) -> None:
    for name, path in paths.items():
        if sha256(path) != hashes[name]:
            raise RuntimeError(f"read-only input changed during content-density search: {name}")


def compact_anchor_source(asset_directory: Path, methods: list[dict[str, Any]], source_sha256: str) -> tuple[dict[str, Any], Path]:
    """Resolve the compact source by geometry identity, never by reused ID."""
    candidates = sorted(
        (method for method in methods if method.get("status") == "ok"
         and method.get("standalone_no_external_oracle") is True),
        key=lambda method: (method.get("id") != "sharedatlas_standalone_fixed_1024_anchor", str(method.get("id"))),
    )
    for method in candidates:
        path = resolve_source_uv(asset_directory, method)
        if path is not None and sha256(path) == source_sha256:
            return method, path
    raise ValueError("compact input contains no source UV matching the frozen own anchor SHA")


def certify_candidate(
    document: dict[str, Any], directory: Path, *, executable: Path, mesh: Path,
    repository: Path, gutter: int, input_faces: list, input_resolution: int,
    input_texels: int, reference: Any, source_texture: Path | None,
    sae_samples: int, render_size: int, target: dict[str, Any], maximum_l2: float,
    maximum_linf: float,
) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=False)
    uv = directory / "uv.json"
    uv.write_text(json.dumps(document, separators=(",", ":")), encoding="utf-8")
    validity_path = directory / "validity.json"
    completed = subprocess.run([
        str(executable), "--mesh", str(mesh), "--gutter", str(gutter),
        "--validate-packed-uv", str(uv), "--diagnostic-output", str(validity_path),
    ], cwd=repository, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace")
    record: dict[str, Any] = {"uv": str(uv), "uv_sha256": sha256(uv), "certified": False}
    if completed.returncode not in (0, 2) or not validity_path.is_file():
        raise RuntimeError(completed.stderr or "packed-UV validator did not produce a result")
    validity = load_json(validity_path)
    if validity.get("valid") is not True:
        record.update(status="validity_rejected", validity=str(validity_path))
        return record
    paper = l2_stretch(input_faces, document, input_resolution)
    (directory / "paper_metrics.json").write_text(json.dumps(paper, indent=2), encoding="utf-8")
    record.update(l2_stretch=paper["l2_stretch"], linf_stretch=paper["linf_stretch"])
    if (not all(math.isfinite(float(paper[key])) for key in ("l2_stretch", "linf_stretch"))
            or paper["l2_stretch"] > maximum_l2 + SANDER_REPORTING_EQUALITY_TOLERANCE
            or paper["linf_stretch"] > maximum_linf + SANDER_REPORTING_EQUALITY_TOLERANCE):
        record["status"] = "stretch_rejected"
        return record
    quality = evaluate_surface_metrics(
        mesh, uv, input_resolution=input_resolution, input_texture_texels=input_texels,
        source_texture_path=source_texture, repeat_manifest_path=None,
        sae_samples=sae_samples, render_size=render_size, pixels_per_degree=67.0, padding=2,
        atlas_output=directory / "quality_atlas.png",
        reference_render_output=directory / "quality_reference_render.png",
        test_render_output=directory / "quality_test_render.png",
        flip_output=directory / "quality_flip_error.png", reference_cache=reference,
    )
    (directory / "quality_metrics.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    sae, flip = float(quality["sae"]["sae_rgb255"]), float(quality["flip"]["mean"])
    record.update(sae_rgb255=sae, flip_mean=flip, **quality["storage"])
    if (not math.isfinite(sae) or not math.isfinite(flip)
            or sae > float(target["sae_rgb255"]) + 1e-6
            or flip > float(target["flip_mean"]) + FLIP_EQUIVALENCE_TOLERANCE):
        record["status"] = "quality_rejected"
        return record
    record.update(status="certified_intermediate", certified=True)
    return record


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--asset", required=True)
    parser.add_argument("--output", type=Path, required=True, help="New, nonexistent artifact directory.")
    parser.add_argument("--candidate-namespace", type=candidate_namespace, required=True)
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--executable", type=Path, default=repository / "build_fill" / "sharedatlas_eval.exe")
    parser.add_argument("--relative-scales", type=float, nargs="+", default=[1, 63 / 64, 31 / 32, 15 / 16, 7 / 8, 3 / 4])
    parser.add_argument("--phase-steps", type=int, default=4)
    parser.add_argument("--maximum-full-probes", type=int, default=12)
    parser.add_argument("--maximum-coordinate-rounds", type=int, default=3)
    parser.add_argument("--sae-samples", type=int, default=200000)
    parser.add_argument("--quality-render-size", type=int, default=512)
    args = parser.parse_args()
    if args.maximum_full_probes < 3 or args.maximum_coordinate_rounds < 0 or args.phase_steps <= 0:
        parser.error("require at least three full probes, nonnegative rounds, and positive phase steps")
    if not args.relative_scales or 1.0 not in args.relative_scales or any(not math.isfinite(s) or not 0 < s <= 1 for s in args.relative_scales):
        parser.error("relative scales must include one and lie in (0, 1]")
    fixed_path, compact_path, output = args.fixed.resolve(), args.compact.resolve(), args.output.resolve()
    executable = args.executable.resolve()
    if fixed_path == compact_path:
        parser.error("fixed and compact inputs must be different files")
    if output.exists():
        parser.error("output directory already exists; refusing to overwrite any search artifacts")
    fixed, compact = load_json(fixed_path), load_json(compact_path)
    for label, document in (("fixed", fixed), ("compact", compact)):
        if document.get("experiment", {}).get("standalone_no_external_oracles") is not True:
            parser.error(f"{label} input is not standalone")
    fixed_asset = next((asset for asset in fixed.get("assets", []) if asset["id"] == args.asset), None)
    asset = next((asset for asset in compact.get("assets", []) if asset["id"] == args.asset), None)
    if fixed_asset is None or asset is None:
        parser.error("asset must exist in both input documents")
    anchor = fixed_target(fixed_asset)
    if anchor is None:
        parser.error("fixed input has no successful standalone own anchor")
    source_uv = resolve_source_uv(fixed_path.parent / "assets" / args.asset, anchor)
    if source_uv is None:
        parser.error("own anchor UV artifact is missing")
    repeat_path = args.prepared_root.resolve() / f"{args.asset}_repeats.json"
    if repeat_path.is_file() and load_json(repeat_path).get("repeat_groups"):
        parser.error("first content-density version does not support repeat groups")
    source_document = load_json(source_uv)
    compact_source, compact_source_uv = compact_anchor_source(
        compact_path.parent / "assets" / args.asset, asset.get("methods", []), sha256(source_uv)
    )
    mesh = Path(asset["mesh"]).resolve()
    source_texture_value = asset.get("common_input", {}).get("source_texture")
    source_texture = Path(source_texture_value).resolve() if source_texture_value else None
    input_paths = {"fixed": fixed_path, "compact": compact_path, "source_uv": source_uv, "mesh": mesh}
    input_paths["compact_source_uv"] = compact_source_uv
    if source_texture is not None:
        input_paths["source_texture"] = source_texture
    input_hashes = {name: sha256(path) for name, path in input_paths.items()}
    output.mkdir(parents=True, exist_ok=False)
    experiment = compact["experiment"]
    gutter = int(experiment.get("gutter_px", 4))
    maximum_dimension = int(experiment.get("maximum_output_dimension", 2048))
    maximum_l2, maximum_linf = float(experiment.get("max_paper_l2", 1.55)), float(experiment.get("max_paper_linf", 3))
    input_resolution = int(asset.get("input_resolution", 1024))
    input_texels = int(asset.get("input_texture_texels", input_resolution**2))
    generator_command = [
        sys.executable, "-B", str(Path(__file__).resolve()),
        "--fixed", str(fixed_path), "--compact", str(compact_path),
        "--asset", args.asset, "--output", str(output),
        "--candidate-namespace", args.candidate_namespace,
        "--prepared-root", str(args.prepared_root.resolve()), "--executable", str(executable),
        "--relative-scales", *[str(value) for value in args.relative_scales],
        "--phase-steps", str(args.phase_steps),
        "--maximum-full-probes", str(args.maximum_full_probes),
        "--maximum-coordinate-rounds", str(args.maximum_coordinate_rounds),
        "--sae-samples", str(args.sae_samples), "--quality-render-size", str(args.quality_render_size),
    ]
    configuration = {
        "version": VERSION, "generator": "standalone_content_adaptive_density",
        "candidate_namespace": args.candidate_namespace, "command": generator_command,
        "working_directory": str(repository), "replay_requires_new_output_directory": True,
        "asset": args.asset, "source_method_id": compact_source["id"], "own_anchor_method_id": anchor["id"],
        "source_provenance": compact_source.get("provenance"),
        "source_uv": str(source_uv), "source_uv_sha256": input_hashes["source_uv"],
        "input_paths": {name: str(path) for name, path in input_paths.items()}, "input_hashes": input_hashes,
        "relative_scales": sorted(set(args.relative_scales), reverse=True), "phase_steps": args.phase_steps,
        "local_proposal_objective": "global sample-weighted RGB squared-error increase per saved padded-bbox texel; ranking only",
        "maximum_full_probes": args.maximum_full_probes, "maximum_coordinate_rounds": args.maximum_coordinate_rounds,
        "quality_bounds": {"l2_stretch": maximum_l2, "linf_stretch": maximum_linf,
                           "sae_rgb255": anchor["sae_rgb255"], "flip_mean": anchor["flip_mean"]},
        "evaluation": {"sae_samples": args.sae_samples, "render_size": args.quality_render_size,
                       "pixels_per_degree": 67.0, "bake_padding": 2, "gutter_px": gutter},
        "maximum_dimension": maximum_dimension, "external_baseline_inputs": [],
        "registration": "not performed; certified shelf intermediates require subsequent registration and carving",
        "implementation_hashes": {name: sha256(path) for name, path in {
            "search": Path(__file__), "content_density": repository / "python/sharedatlas/content_adaptive_density.py",
            "chart_phase": repository / "python/sharedatlas/chart_phase_refinement.py",
            "shelf": repository / "python/sharedatlas/microchart_shelf_repack.py",
            "quality": repository / "python/sharedatlas/paper_surface_metrics.py",
            "stretch": repository / "python/sharedatlas/paper_l2_stretch.py", "validator": executable,
        }.items()},
    }
    configuration_path = output / "configuration.json"
    configuration_path.write_text(json.dumps(configuration, indent=2), encoding="utf-8")
    configuration_sha256 = sha256(configuration_path)
    started = time.perf_counter()
    reference = prepare_surface_reference(mesh, None, args.sae_samples, args.quality_render_size, source_texture)
    input_faces = load_obj_face_uvs(mesh)
    groups, options = measure_chart_options(
        source_document, reference, relative_scales=args.relative_scales,
        phase_steps=args.phase_steps, gutter_px=gutter,
        progress=lambda index, total: print(f"local density options: chart {index}/{total}", flush=True),
    )
    (output / "local_options.json").write_text(json.dumps({
        "chart_groups": groups, "options": [[asdict(item) for item in chart] for chart in options],
        "local_errors_are_proposal_scores_only": True,
    }, indent=2), encoding="utf-8")
    source_width = int(source_document["atlas_width"])
    footprint = sum(min(item.footprint_texels for item in chart) for chart in options)
    widths = sorted({maximum_dimension, source_width, *[
        max(1, min(maximum_dimension, math.ceil(math.sqrt(footprint) * ratio)))
        for ratio in (0.75, 1, 1.25, 1.5, 2)
    ]})
    widths = [width for width in widths if width <= maximum_dimension]
    trace: dict[str, Any] = {"configuration": str(configuration_path), "configuration_sha256": configuration_sha256,
                             "candidates": [], "certified_candidates": [], "full_probe_count": 0,
                             "completed": False}
    seen = set()
    accepted: list[tuple[float, float, list]] = []

    def save_trace() -> None:
        trace["search_seconds"] = time.perf_counter() - started
        (output / "search_manifest.json").write_text(json.dumps(trace, indent=2, allow_nan=False), encoding="utf-8")

    def evaluate(label: str, choices: list) -> bool:
        signature = choice_signature(choices)
        if signature in seen or trace["full_probe_count"] >= args.maximum_full_probes:
            return False
        seen.add(signature)
        token = hashlib.sha256(json.dumps(signature).encode()).hexdigest()[:12]
        candidate_id = f"sharedatlas_standalone_content_density_{args.candidate_namespace}_{token}"
        candidate_metadata = {
            "candidate_id": candidate_id, "label": label,
            "command": generator_command, "working_directory": str(repository),
            "generator": configuration["generator"], "source_method_id": compact_source["id"],
            "own_anchor_method_id": anchor["id"], "source_uv_sha256": input_hashes["source_uv"],
            "configuration": str(configuration_path), "configuration_sha256": configuration_sha256,
            "external_baseline_inputs": [],
        }
        try:
            document = assemble_density_document(source_document, groups, choices, gutter_px=gutter,
                                                 maximum_dimension=maximum_dimension, container_widths=widths,
                                                 source_uv_sha256=input_hashes["source_uv"])
        except ValueError as error:
            trace["candidates"].append({**candidate_metadata,
                                         "status": "packing_rejected", "reason": str(error), "certified": False})
            save_trace()
            return False
        trace["full_probe_count"] += 1
        unchanged_input_hashes(input_paths, input_hashes)
        record = certify_candidate(document, output / candidate_id, executable=executable, mesh=mesh,
                                   repository=repository, gutter=gutter, input_faces=input_faces,
                                   input_resolution=input_resolution, input_texels=input_texels, reference=reference,
                                   source_texture=source_texture, sae_samples=args.sae_samples,
                                   render_size=args.quality_render_size, target=anchor,
                                   maximum_l2=maximum_l2, maximum_linf=maximum_linf)
        record.update(**candidate_metadata,
                      chart_factors=[item.factor for item in choices],
                      temporary_padded_footprint=sum(item.footprint_texels for item in choices))
        trace["candidates"].append(record)
        if record["certified"]:
            trace["certified_candidates"].append(candidate_id)
            accepted.append((sum(item.footprint_texels for item in choices), sum(item.local_score for item in choices), list(choices)))
        print(f"probe {trace['full_probe_count']}/{args.maximum_full_probes}: {label}: {record['status']}", flush=True)
        save_trace()
        return bool(record["certified"])

    initial = initial_assignments(options)
    for label, choices in initial:
        evaluate(label, choices)
    current = min(accepted, key=lambda item: item[:2])[2] if accepted else initial[0][1]
    rounds = 0
    for round_index in range(args.maximum_coordinate_rounds):
        if trace["full_probe_count"] >= args.maximum_full_probes:
            break
        improved = False
        for proposal in coordinate_proposals(current, options):
            if trace["full_probe_count"] >= args.maximum_full_probes:
                break
            if evaluate(f"coordinate_round_{round_index + 1}", proposal):
                current = proposal
                improved = True
                rounds += 1
                break
        if not improved:
            break
    trace.update(coordinate_rounds_completed=rounds,
                 full_probe_budget_exhausted=trace["full_probe_count"] >= args.maximum_full_probes,
                 coordinate_round_limit_reached=rounds >= args.maximum_coordinate_rounds,
                 finite_search_not_global_optimum=True,
                 fixed_and_compact_unchanged=True,
                 completed=True,
                 external_baseline_inputs=[])
    unchanged_input_hashes(input_paths, input_hashes)
    if sha256(configuration_path) != configuration_sha256:
        raise RuntimeError("frozen search configuration changed while searching")
    save_trace()
    print(f"certified {len(trace['certified_candidates'])} intermediate(s); manifest: {output / 'search_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
