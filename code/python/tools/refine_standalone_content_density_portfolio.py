"""V3 joint density proposals from an immutable, verified V2 local-error cache."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import sys
import time

from sharedatlas.content_adaptive_density import (
    assemble_density_document, choice_signature, coordinate_proposals,
    initial_assignments, unique_chart_geometry,
)
from sharedatlas.content_density_portfolio import (
    VERSION, allocation_token, lagrangian_portfolio, verify_local_cache,
)
from sharedatlas.paper_l2_stretch import load_obj_face_uvs
from sharedatlas.paper_surface_metrics import prepare_surface_reference
from sharedatlas.run_sota_dataset import load_json, sha256
from tools.refine_complex10_standalone_chart_phase import resolve_source_uv
from tools.refine_complex10_standalone_quality import candidate_namespace, fixed_target
from tools.refine_standalone_content_density import (
    certify_candidate, compact_anchor_source, unchanged_input_hashes,
)


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--asset", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-local-options", type=Path, required=True, help="Completed immutable V2 search directory.")
    parser.add_argument("--candidate-namespace", type=candidate_namespace, required=True)
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--executable", type=Path, default=repository / "build_fill/sharedatlas_eval.exe")
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0, *[2.0**(step / 4) for step in range(-32, 49)]])
    parser.add_argument("--mus", type=float, nargs="+", default=[0, 0.125, 0.5, 2, 8])
    parser.add_argument("--maximum-full-probes", type=int, default=12, help="Total bound including at most two all-one controls.")
    parser.add_argument("--coordinate-reserve-probes", type=int, default=2)
    parser.add_argument("--sae-samples", type=int, default=200000)
    parser.add_argument("--quality-render-size", type=int, default=512)
    args = parser.parse_args()
    if args.maximum_full_probes < 4 or not 0 <= args.coordinate_reserve_probes <= args.maximum_full_probes - 3:
        parser.error("require at least four total probes and a reserve leaving at least one joint probe")
    if any(not math.isfinite(value) or value < 0 for value in [*args.lambdas, *args.mus]):
        parser.error("Lagrangian weights must be finite and nonnegative")
    fixed_path, compact_path, cache = args.fixed.resolve(), args.compact.resolve(), args.reuse_local_options.resolve()
    output, executable = args.output.resolve(), args.executable.resolve()
    if output.exists() or output.is_relative_to(cache) or fixed_path == compact_path:
        parser.error("output must be new and outside the read-only cache; fixed/compact must differ")
    fixed, compact = load_json(fixed_path), load_json(compact_path)
    if any(document.get("experiment", {}).get("standalone_no_external_oracles") is not True for document in (fixed, compact)):
        parser.error("both inputs must be standalone")
    fa = next((asset for asset in fixed.get("assets", []) if asset["id"] == args.asset), None)
    asset = next((asset for asset in compact.get("assets", []) if asset["id"] == args.asset), None)
    if fa is None or asset is None:
        parser.error("asset must exist in both documents")
    anchor = fixed_target(fa)
    if anchor is None:
        parser.error("successful own anchor is missing")
    source_uv = resolve_source_uv(fixed_path.parent / "assets" / args.asset, anchor)
    if source_uv is None:
        parser.error("own anchor UV is missing")
    source, compact_source_uv = compact_anchor_source(compact_path.parent / "assets" / args.asset,
                                                     asset.get("methods", []), sha256(source_uv))
    repeat = args.prepared_root.resolve() / f"{args.asset}_repeats.json"
    if repeat.is_file() and load_json(repeat).get("repeat_groups"):
        parser.error("joint density currently supports only unique, uncarved inputs")
    source_document = load_json(source_uv)
    _, actual_groups = unique_chart_geometry(source_document)
    mesh = Path(asset["mesh"]).resolve()
    texture_value = asset.get("common_input", {}).get("source_texture")
    texture = Path(texture_value).resolve() if texture_value else None
    experiment = compact["experiment"]
    gutter, maximum_dimension = int(experiment.get("gutter_px", 4)), int(experiment.get("maximum_output_dimension", 2048))
    quality_bounds = {"l2_stretch": float(experiment.get("max_paper_l2", 1.55)),
                      "linf_stretch": float(experiment.get("max_paper_linf", 3)),
                      "sae_rgb255": float(anchor["sae_rgb255"]), "flip_mean": float(anchor["flip_mean"])}
    evaluation = {"sae_samples": args.sae_samples, "render_size": args.quality_render_size,
                  "pixels_per_degree": 67.0, "bake_padding": 2, "gutter_px": gutter}
    implementation_paths = {name: repository / path for name, path in {
        "search": "python/tools/refine_standalone_content_density.py",
        "content_density": "python/sharedatlas/content_adaptive_density.py",
        "chart_phase": "python/sharedatlas/chart_phase_refinement.py",
        "shelf": "python/sharedatlas/microchart_shelf_repack.py",
        "quality": "python/sharedatlas/paper_surface_metrics.py",
        "stretch": "python/sharedatlas/paper_l2_stretch.py",
    }.items()}
    implementation_paths["validator"] = executable
    cache_config, groups, options, cache_hashes = verify_local_cache(
        cache, asset_id=args.asset, source_uv_sha256=sha256(source_uv), mesh_sha256=sha256(mesh),
        source_texture_sha256=sha256(texture) if texture else None, evaluation=evaluation,
        quality_bounds=quality_bounds, implementation_paths=implementation_paths,
    )
    if [sorted(group) for group in groups] != [sorted(group) for group in actual_groups]:
        parser.error("cached chart groups differ from the frozen anchor topology")
    tracked_paths = {"fixed": fixed_path, "compact": compact_path, "source_uv": source_uv,
                     "compact_source_uv": compact_source_uv, "mesh": mesh,
                     "cache_configuration": cache / "configuration.json",
                     "cache_manifest": cache / "search_manifest.json", "cache_options": cache / "local_options.json"}
    if texture:
        tracked_paths["source_texture"] = texture
    tracked_hashes = {name: sha256(path) for name, path in tracked_paths.items()}
    eligible, predictions = lagrangian_portfolio(options, maximum_sae_rgb255=quality_bounds["sae_rgb255"] + 1e-6,
                                               lambdas=args.lambdas, mus=args.mus)
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / "immutable_inputs"
    snapshot.mkdir()
    for name, path in tracked_paths.items():
        if name != "mesh" and name != "source_texture":
            shutil.copy2(path, snapshot / f"{name}{path.suffix}")
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--fixed", str(fixed_path),
               "--compact", str(compact_path), "--asset", args.asset, "--output", str(output),
               "--reuse-local-options", str(cache), "--candidate-namespace", args.candidate_namespace,
               "--prepared-root", str(args.prepared_root.resolve()), "--executable", str(executable),
               "--lambdas", *map(str, args.lambdas), "--mus", *map(str, args.mus),
               "--maximum-full-probes", str(args.maximum_full_probes),
               "--coordinate-reserve-probes", str(args.coordinate_reserve_probes),
               "--sae-samples", str(args.sae_samples), "--quality-render-size", str(args.quality_render_size)]
    configuration = {
        "version": VERSION, "generator": "standalone_content_adaptive_density", "command": command,
        "working_directory": str(repository), "asset": args.asset, "source_method_id": source["id"],
        "own_anchor_method_id": anchor["id"], "source_uv_sha256": tracked_hashes["source_uv"],
        "quality_bounds": quality_bounds, "evaluation": evaluation, "cache_directory": str(cache),
        "cache_hashes": cache_hashes, "cache_version": cache_config["version"],
        "cache_historical_local_options_hash": "not recorded by v2; exact input bytes pinned in v3",
        "input_paths": {name: str(path) for name, path in tracked_paths.items()}, "input_hashes": tracked_hashes,
        "lambdas": args.lambdas, "mus": args.mus, "maximum_full_probes": args.maximum_full_probes,
        "coordinate_reserve_probes": args.coordinate_reserve_probes,
        "control_policy": "up to two all-one controls included in the total probe budget",
        "joint_order": "smallest predicted padded footprint, then surface SSE, then render SSE",
        "prediction_is_not_certification": True, "external_baseline_inputs": [],
        "implementation_hashes": {name: sha256(path) for name, path in {
            **implementation_paths, "portfolio": repository / "python/sharedatlas/content_density_portfolio.py",
            "portfolio_search": Path(__file__),
        }.items()},
        "registration": "not performed; all admitted sources require full unchanged certification",
    }
    config_path = output / "configuration.json"
    config_path.write_text(json.dumps(configuration, indent=2), encoding="utf-8")
    config_sha = sha256(config_path)
    trace = {"configuration": str(config_path), "configuration_sha256": config_sha, "completed": False,
             "predictions": predictions, "eligible_joint_allocations": [row["allocation_token"] for row, _ in eligible],
             "candidates": [], "certified_candidates": [], "full_probe_count": 0}
    started = time.perf_counter()
    reference = prepare_surface_reference(mesh, None, args.sae_samples, args.quality_render_size, texture)
    input_faces = load_obj_face_uvs(mesh)
    input_resolution = int(asset.get("input_resolution", 1024))
    input_texels = int(asset.get("input_texture_texels", input_resolution**2))
    min_footprint = sum(min(item.footprint_texels for item in chart) for chart in options)
    widths = sorted({maximum_dimension, min(maximum_dimension, int(source_document["atlas_width"])), *[
        max(1, min(maximum_dimension, math.ceil(math.sqrt(min_footprint) * ratio))) for ratio in (0.75, 1, 1.25, 1.5, 2)
    ]})
    seen, evaluated_tokens, accepted = set(), {}, []

    def save() -> None:
        trace["search_seconds"] = time.perf_counter() - started
        (output / "search_manifest.json").write_text(json.dumps(trace, indent=2, allow_nan=False), encoding="utf-8")

    def evaluate(label: str, choices: list) -> bool:
        signature, token = choice_signature(choices), allocation_token(choices)
        if signature in seen or trace["full_probe_count"] >= args.maximum_full_probes:
            return False
        seen.add(signature)
        candidate_id = f"sharedatlas_standalone_content_density_{args.candidate_namespace}_{token}"
        metadata = {"candidate_id": candidate_id, "label": label, "allocation_token": token,
                    "command": command, "working_directory": str(repository), "source_method_id": source["id"],
                    "source_uv_sha256": tracked_hashes["source_uv"], "external_baseline_inputs": [],
                    "configuration": str(config_path), "configuration_sha256": config_sha}
        try:
            document = assemble_density_document(source_document, groups, choices, gutter_px=gutter,
                                                 maximum_dimension=maximum_dimension, container_widths=widths,
                                                 source_uv_sha256=tracked_hashes["source_uv"])
        except ValueError as error:
            record = {**metadata, "status": "packing_rejected", "reason": str(error), "certified": False}
            trace["candidates"].append(record)
            evaluated_tokens[token] = record["status"]
            save()
            return False
        document["content_adaptive_density"].update(version=VERSION, allocation="joint_lagrangian_portfolio",
                                                    cache_local_options_sha256=cache_hashes["local_options"])
        unchanged_input_hashes(tracked_paths, tracked_hashes)
        trace["full_probe_count"] += 1
        record = certify_candidate(document, output / candidate_id, executable=executable, mesh=mesh, repository=repository,
                                   gutter=gutter, input_faces=input_faces, input_resolution=input_resolution,
                                   input_texels=input_texels, reference=reference, source_texture=texture,
                                   sae_samples=args.sae_samples, render_size=args.quality_render_size, target=anchor,
                                   maximum_l2=quality_bounds["l2_stretch"], maximum_linf=quality_bounds["linf_stretch"])
        record.update(**metadata, chart_factors=[item.factor for item in choices],
                      predicted_padded_footprint=sum(item.footprint_texels for item in choices))
        trace["candidates"].append(record)
        evaluated_tokens[token] = record["status"]
        if record["certified"]:
            accepted.append((sum(item.footprint_texels for item in choices), sum(item.surface_squared_error for item in choices), list(choices)))
            trace["certified_candidates"].append(candidate_id)
        print(f"probe {trace['full_probe_count']}/{args.maximum_full_probes}: {label}: {record['status']}", flush=True)
        save()
        return bool(record["certified"])

    controls = initial_assignments(options)[:2]
    for label, choices in controls:
        evaluate(label, choices)
    joint_limit = args.maximum_full_probes - args.coordinate_reserve_probes
    for row, choices in eligible:
        if trace["full_probe_count"] >= joint_limit:
            break
        evaluate("joint_lagrangian", choices)
    coordinate_probes = 0
    current = min(accepted, key=lambda item: item[:2])[2] if accepted else controls[0][1]
    while coordinate_probes < args.coordinate_reserve_probes and trace["full_probe_count"] < args.maximum_full_probes:
        improved = False
        for proposal in coordinate_proposals(current, options):
            if choice_signature(proposal) in seen:
                continue
            if coordinate_probes >= args.coordinate_reserve_probes or trace["full_probe_count"] >= args.maximum_full_probes:
                break
            before = trace["full_probe_count"]
            passed = evaluate("coordinate_followup", proposal)
            coordinate_probes += trace["full_probe_count"] - before
            if passed:
                current, improved = proposal, True
                break
        if not improved:
            break
    # Unused coordinate reserve goes back to the joint portfolio, not wasted.
    for row, choices in eligible:
        if trace["full_probe_count"] >= args.maximum_full_probes:
            break
        evaluate("joint_remaining_budget", choices)
    for row in predictions:
        token = row["allocation_token"]
        row["full_certification_status"] = evaluated_tokens.get(token, (
            "not_probed_budget_limit" if row["predicted_sae_passes"] else "not_probed_predicted_SAE_rejected"))
    trace.update(completed=True, full_probe_budget_exhausted=trace["full_probe_count"] >= args.maximum_full_probes,
                 coordinate_probes=coordinate_probes, fixed_and_compact_unchanged=True,
                 finite_search_not_global_optimum=True, external_baseline_inputs=[])
    unchanged_input_hashes(tracked_paths, tracked_hashes)
    if sha256(config_path) != config_sha:
        raise RuntimeError("v3 search configuration changed during search")
    save()
    print(f"{len(trace['certified_candidates'])} certified intermediates; {output / 'search_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
