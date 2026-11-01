"""Baseline-independent global sampling-phase refinement for one atlas."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable

from sharedatlas.chart_phase_refinement import (
    CHART_PHASE_SEMANTICS_VERSION,
    annotate_canonical_charts_document,
    apply_chart_phases_document,
    apply_global_phase_document,
)
from sharedatlas.standalone_analysis import audit_standalone
from sharedatlas.paper_surface_metrics import (
    prepare_surface_reference,
    probe_surface_quality_metrics,
)
from sharedatlas.run_sota_dataset import (
    FLIP_EQUIVALENCE_TOLERANCE,
    density_repair_source_token,
    load_json,
    sha256,
)


SAE_TOLERANCE = 1e-6
GENERATOR = "standalone_validity_aware_chart_phase"
SEARCH_VERSION = "global_true_metrics_v2"


def successful(method: dict[str, Any]) -> bool:
    return (
        method.get("status") == "ok"
        and method.get("standalone_no_external_oracle") is True
    )


def selected_own_anchor(fixed: dict[str, Any], asset_id: str) -> dict[str, Any]:
    asset = next((a for a in fixed.get("assets", []) if a.get("id") == asset_id), None)
    if asset is None:
        raise ValueError("asset is missing from fixed result")
    anchors = [m for m in asset.get("methods", []) if successful(m)
               and m.get("id") == asset.get("primary_sharedatlas_method_id")]
    if len(anchors) != 1:
        raise ValueError("missing unique frozen own anchor; no fallback anchor is selected")
    return anchors[0]


def resolve_source_uv(asset_directory: Path, method: dict[str, Any]) -> tuple[Path, Path]:
    method_id = str(method.get("id", ""))
    if not method_id or Path(method_id).name != method_id:
        raise ValueError("source method ID must be a single directory name")
    direct = (asset_directory / method_id / "uv.json").resolve()
    if not direct.is_relative_to(asset_directory.resolve()):
        raise ValueError("source UV escapes the current asset directory")
    if not method.get("provenance"):
        raise ValueError("source provenance is required")
    inherited = Path(method["provenance"]).resolve().parent / "uv.json"
    if not inherited.is_file():
        raise FileNotFoundError(inherited)
    if direct.is_file() and sha256(direct) != sha256(inherited):
        raise ValueError("source UV hash conflict between local and inherited artifacts")
    return inherited, direct


def materialize_source_uv(asset_directory: Path, method: dict[str, Any]) -> Path:
    """Copy only this explicitly selected UV; leave its provenance unchanged."""
    inherited, direct = resolve_source_uv(asset_directory, method)
    if not direct.is_file():
        data = inherited.read_bytes()
        direct.parent.mkdir(parents=True, exist_ok=True)
        with direct.open("xb") as stream:
            stream.write(data)
    if sha256(direct) != sha256(inherited):
        raise ValueError("source UV changed during materialization")
    return direct


def phase_document(source: dict[str, Any], offset: tuple[float, float],
                   *, integer_recrop: bool, outer_padding: float) -> dict[str, Any]:
    if source.get("texture_retiling"):
        raise ValueError("global resampling phase requires an uncarved source without texture_retiling")
    if integer_recrop:
        annotated = annotate_canonical_charts_document(source)
        document = apply_chart_phases_document(
            source, [offset] * int(annotated["canonical_chart_count"]), outer_padding=outer_padding,
        )
        document["global_phase_refinement"] = {
            "offset_px": list(offset), "integer_recrop": True,
            "semantics_version": CHART_PHASE_SEMANTICS_VERSION,
            "density_preserving": True, "topology_preserving": True,
            "pairwise_separation_preserving": True, "external_baseline_inputs": [],
        }
        return document
    return apply_global_phase_document(source, offset)


def probe_passes(sae: float, flip: float, *, guard_sae: float, guard_flip: float) -> bool:
    return (math.isfinite(sae) and math.isfinite(flip)
            and sae <= guard_sae + SAE_TOLERANCE
            and flip <= guard_flip + FLIP_EQUIVALENCE_TOLERANCE)


def sweep_phases(
    source: dict[str, Any], scratch: Path, *, phase_steps: int,
    integer_recrop: bool, outer_padding: float, guard_sae: float, guard_flip: float,
    maximum_dimension: int | None, trace: dict[str, Any],
    validate_candidate: Callable[[dict[str, Any], Path, Path], bool],
    probe_candidate: Callable[[Path], dict[str, Any]],
) -> dict[str, Any] | None:
    """Probe both real quality metrics for every geometrically valid grid point."""
    best = None
    best_rank = None
    trace["candidates"] = []
    trace_path = scratch / "probe_trace.json"
    for x_step in range(phase_steps):
        for y_step in range(phase_steps):
            if x_step == 0 and y_step == 0:
                continue
            started = time.perf_counter()
            offset = (x_step / phase_steps, y_step / phase_steps)
            document = phase_document(source, offset, integer_recrop=integer_recrop,
                                      outer_padding=outer_padding)
            uv = scratch / f"phase_{x_step}_{y_step}.json"
            validity = scratch / f"phase_{x_step}_{y_step}_validity.json"
            row = {"phase_indices": [x_step, y_step], "offset_px": list(offset),
                   "texture_texels": int(document["atlas_width"]) * int(document["atlas_height"]),
                   "uv": str(uv.resolve()), "validity": str(validity.resolve()),
                   "command": trace["command"], "external_baseline_inputs": [],
                   "sae_rgb255": None, "flip_mean": None, "flip_evaluated": False}
            if maximum_dimension is not None and max(document["atlas_width"], document["atlas_height"]) > maximum_dimension:
                row["status"] = "dimension_rejected"
            elif not validate_candidate(document, uv, validity):
                row["status"] = "validity_rejected"
            else:
                probe = probe_candidate(uv)
                sae, flip = float(probe["sae_rgb255"]), float(probe["flip_mean"])
                row.update({"sae_rgb255": sae if math.isfinite(sae) else None,
                            "flip_mean": flip if math.isfinite(flip) else None,
                            "flip_evaluated": bool(probe.get("flip_evaluated", True))})
                passed = row["flip_evaluated"] and probe_passes(
                    sae, flip, guard_sae=guard_sae, guard_flip=guard_flip,
                )
                row["status"] = "quality_feasible" if passed else "quality_rejected"
                if passed:
                    # Existing global search ranking; never changes acceptance limits.
                    rank = (sae / max(guard_sae, 1e-12) + flip / max(guard_flip, 1e-12),
                            sae, flip, row["texture_texels"], x_step, y_step)
                    if best_rank is None or rank < best_rank:
                        best, best_rank = row, rank
            row["probe_wall_seconds"] = time.perf_counter() - started
            trace["candidates"].append(row)
            trace_path.write_text(json.dumps(trace, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return best


def phase_candidate_id(source_id: str, semantic_hash: str, x_step: int, y_step: int) -> str:
    return (f"sharedatlas_standalone_global_phase_v2_{density_repair_source_token(source_id)}"
            f"_{semantic_hash[:16]}_x{x_step}_y{y_step}")


def registration_flags(quality_target: str, preserve_fixed_anchor: bool,
                       retain_only: bool) -> list[str]:
    if retain_only and quality_target != "own-fixed":
        raise ValueError("--retain-only requires --quality-target own-fixed")
    flags = ["--quality-target", quality_target]
    if quality_target == "own-fixed" or preserve_fixed_anchor:
        flags.append("--preserve-fixed-anchor")
    if retain_only:
        flags.append("--retain-only")
    return flags


def validate(
    document: dict[str, Any],
    *,
    uv_path: Path,
    validity_path: Path,
    executable: Path,
    mesh: Path,
    gutter: int,
    repository: Path,
) -> bool:
    uv_path.write_text(json.dumps(document, separators=(",", ":")), encoding="utf-8")
    completed = subprocess.run(
        [
            str(executable),
            "--mesh",
            str(mesh),
            "--gutter",
            str(gutter),
            "--validate-packed-uv",
            str(uv_path),
            "--diagnostic-output",
            str(validity_path),
        ],
        cwd=repository,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return (
        completed.returncode == 0
        and validity_path.is_file()
        and load_json(validity_path).get("valid") is True
    )


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--asset", required=True)
    parser.add_argument("--source-method", required=True)
    parser.add_argument("--phase-steps", type=int, default=8)
    parser.add_argument(
        "--executable",
        type=Path,
        default=repository / "build_fill" / "sharedatlas_eval.exe",
    )
    parser.add_argument(
        "--prepared-root",
        type=Path,
        default=repository / "data" / "external" / "partobjaverse_tiny" / "prepared",
    )
    parser.add_argument("--sae-samples", type=int, default=200_000)
    parser.add_argument("--quality-render-size", type=int, default=512)
    parser.add_argument("--quality-target", choices=("source", "own-fixed"), default="source")
    parser.add_argument("--preserve-fixed-anchor", action="store_true")
    parser.add_argument("--retain-only", action="store_true",
                        help="Keep an own-anchor-feasible intermediate without replacing either primary.")
    parser.add_argument("--integer-recrop", action="store_true",
                        help="Use lattice-preserving integer crop bounds and sufficient outer padding for every phase.")
    parser.add_argument("--outer-padding-px", type=float,
                        help="Integer-recrop outer margin, default gutter+1; must be at least gutter.")
    args = parser.parse_args()
    if args.phase_steps <= 1:
        parser.error("--phase-steps must be greater than one")
    if args.sae_samples <= 0 or args.quality_render_size <= 0:
        parser.error("metric sample counts and render size must be positive")
    try:
        register_flags = registration_flags(args.quality_target, args.preserve_fixed_anchor, args.retain_only)
    except ValueError as error:
        parser.error(str(error))
    preserve_fixed = "--preserve-fixed-anchor" in register_flags

    started = time.perf_counter()
    fixed_path = args.fixed.resolve()
    compact_path = args.compact.resolve()
    if preserve_fixed and fixed_path == compact_path:
        parser.error("a preserved fixed anchor must be separate from compact output")
    fixed_hash, compact_hash = sha256(fixed_path), sha256(compact_path)
    fixed = load_json(fixed_path)
    compact = load_json(compact_path)
    if compact.get("experiment", {}).get("standalone_no_external_oracles") is not True:
        parser.error("compact result is not standalone")
    asset = next(
        (item for item in compact.get("assets", []) if str(item.get("id")) == args.asset),
        None,
    )
    if asset is None:
        parser.error("asset is missing from compact result")
    source = next(
        (item for item in asset.get("methods", []) if str(item.get("id")) == args.source_method),
        None,
    )
    if source is None or not successful(source):
        parser.error("source is not a successful standalone method")
    errors = audit_standalone(fixed) + audit_standalone(compact)
    if errors:
        parser.error("standalone audit failed: " + "; ".join(errors))
    own_anchor = selected_own_anchor(fixed, args.asset)
    guard = own_anchor if args.quality_target == "own-fixed" else source
    if any(not math.isfinite(float(guard[key])) or float(guard[key]) < 0.0
           for key in ("sae_rgb255", "flip_mean")):
        parser.error("quality target must contain finite nonnegative SAE and FLIP")
    if args.quality_target == "own-fixed":
        fixed_asset = next(a for a in fixed["assets"] if a.get("id") == args.asset)
        identity = fixed_asset.get("common_input", {}).get("physical_obj_sha256")
        if not identity or identity != asset.get("common_input", {}).get("physical_obj_sha256"):
            parser.error("fixed and compact physical input identities must match")
    manifest_path = compact_path.parent.parent / "manifest.json"
    if args.quality_target == "own-fixed" and manifest_path.is_file():
        manifest = load_json(manifest_path)
        if fixed_hash != manifest.get("frozen_fixed_json_sha256"):
            parser.error("fixed JSON no longer matches the experiment's frozen anchor")

    experiment = compact["experiment"]
    gutter = int(experiment.get("gutter_px", 4))
    outer_padding = float(gutter + 1) if args.outer_padding_px is None else args.outer_padding_px
    if not math.isfinite(outer_padding) or outer_padding < gutter:
        parser.error("outer padding must be finite and at least gutter")
    if args.outer_padding_px is not None and not args.integer_recrop:
        parser.error("--outer-padding-px requires --integer-recrop")
    if args.quality_target == "own-fixed":
        for key, value in (("sae_samples", args.sae_samples), ("quality_render_size", args.quality_render_size)):
            if key in experiment and int(experiment[key]) != value:
                parser.error(f"{key} must match the frozen experiment protocol")
    for key, limit in (("l2_stretch", float(experiment.get("max_paper_l2", 1.55))),
                       ("linf_stretch", float(experiment.get("max_paper_linf", 3.0)))):
        if not math.isfinite(float(source[key])) or float(source[key]) > limit + 5e-5:
            parser.error("global phase preserves stretch, so the source must pass declared stretch limits")
    mesh = Path(asset["mesh"]).resolve()
    if args.quality_target == "own-fixed" and sha256(mesh) != identity:
        parser.error("physical input mesh changed since the frozen anchor")
    source_texture_value = asset.get("common_input", {}).get("source_texture")
    source_texture = Path(source_texture_value).resolve() if source_texture_value else None
    repeat_candidate = args.prepared_root.resolve() / f"{args.asset}_repeats.json"
    repeat_manifest = repeat_candidate if repeat_candidate.is_file() else None
    asset_directory = compact_path.parent / "assets" / args.asset
    inherited_uv, _ = resolve_source_uv(asset_directory, source)
    source_document = load_json(inherited_uv)
    if source_document.get("texture_retiling"):
        parser.error("select an uncarved UV source: fractional phase cannot reuse old texture_retiling maps")
    source_hash = sha256(inherited_uv)
    source_provenance = Path(source["provenance"]).resolve()
    source_provenance_hash = sha256(source_provenance)
    sampled_inputs = {mesh: sha256(mesh)}
    for path in (source_texture, repeat_manifest):
        if path is not None:
            sampled_inputs[path] = sha256(path)
    protocol = {
        "search_version": SEARCH_VERSION, "source_uv_sha256": source_hash,
        "source_provenance_sha256": source_provenance_hash, "fixed_sha256": fixed_hash,
        "quality_target": args.quality_target, "guard_sae_rgb255": float(guard["sae_rgb255"]),
        "guard_flip_mean": float(guard["flip_mean"]), "phase_steps": args.phase_steps,
        "integer_recrop": args.integer_recrop, "outer_padding_px": outer_padding,
        "gutter_px": gutter, "sae_samples": args.sae_samples,
        "quality_render_size": args.quality_render_size,
        "script_sha256": sha256(Path(__file__).resolve()),
        "phase_implementation_sha256": sha256(repository / "python/sharedatlas/chart_phase_refinement.py"),
        "metric_implementation_sha256": sha256(repository / "python/sharedatlas/paper_surface_metrics.py"),
        "validator_sha256": sha256(args.executable.resolve()),
        "sampled_inputs_sha256": {str(path): value for path, value in sampled_inputs.items()},
    }
    semantic_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    scratch = asset_directory / f"_global_phase_v2_{semantic_hash[:16]}"
    scratch.mkdir(parents=True, exist_ok=False)
    source_uv = materialize_source_uv(asset_directory, source)
    reference = prepare_surface_reference(
        mesh,
        repeat_manifest,
        args.sae_samples,
        args.quality_render_size,
        source_texture,
    )
    trace = {"schema_version": 2, "protocol": protocol,
             "source_method_id": args.source_method, "fixed_anchor_method_id": own_anchor["id"],
             "command": [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
             "generator_subtype": SEARCH_VERSION, "external_baseline_inputs": [],
             "metric_note": "Every valid grid point uses actual RGB8 SAE and official FLIP, not the local MSE surrogate.",
             "ranking": "Minimum normalized SAE+FLIP among candidates satisfying the unchanged declared quality bounds."}
    best = sweep_phases(
        source_document, scratch, phase_steps=args.phase_steps, integer_recrop=args.integer_recrop,
        outer_padding=outer_padding, guard_sae=float(guard["sae_rgb255"]), guard_flip=float(guard["flip_mean"]),
        maximum_dimension=experiment.get("maximum_output_dimension"), trace=trace,
        validate_candidate=lambda doc, uv, validity: validate(
            doc, uv_path=uv, validity_path=validity, executable=args.executable.resolve(),
            mesh=mesh, gutter=gutter, repository=repository),
        probe_candidate=lambda uv: probe_surface_quality_metrics(reference, uv, padding=2, pixels_per_degree=67.0),
    )
    search_seconds = time.perf_counter() - started
    trace.update({"search_wall_seconds": search_seconds, "completed": True,
                  "selected_uv": best["uv"] if best else None})
    trace_path = scratch / "probe_trace.json"
    trace_path.write_text(json.dumps(trace, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if (sha256(fixed_path) != fixed_hash or sha256(compact_path) != compact_hash
            or sha256(inherited_uv) != source_hash or sha256(source_uv) != source_hash
            or sha256(source_provenance) != source_provenance_hash
            or any(sha256(path) != expected for path, expected in sampled_inputs.items())):
        raise RuntimeError("frozen input or candidate pool changed during phase search; registration aborted")
    if best is None:
        print(f"No global phase passed the {args.quality_target} quality bounds; trace: {trace_path}")
        return
    x_step, y_step = best["phase_indices"]
    offset_x, offset_y = best["offset_px"]
    candidate_uv = Path(best["uv"])
    candidate_id = phase_candidate_id(args.source_method, semantic_hash, x_step, y_step)
    if (asset_directory / candidate_id).exists() or any(m.get("id") == candidate_id for m in asset["methods"]):
        raise FileExistsError("refusing to overwrite an existing global-phase candidate")
    environment = dict(os.environ)
    python_root = str((repository / "python").resolve())
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in (python_root, environment.get("PYTHONPATH", "")) if value
    )
    print(
        f"selected phase ({offset_x:.3f}, {offset_y:.3f}): "
        f"SAE {best['sae_rgb255']:.9f}, FLIP {best['flip_mean']:.10f}; search {search_seconds:.2f}s",
        flush=True,
    )
    subprocess.run(
        [
            sys.executable,
            str((repository / "python" / "tools" / "register_standalone_candidate.py").resolve()),
            "--fixed",
            str(args.fixed.resolve()),
            "--compact",
            str(compact_path),
            "--asset",
            args.asset,
            "--source-method",
            args.source_method,
            "--candidate-id",
            candidate_id,
            "--candidate-label",
            "SharedAtlas standalone global sampling phase",
            "--candidate-uv",
            str(candidate_uv.resolve()),
            "--generator",
            GENERATOR,
            "--candidate-metadata",
            str(trace_path.resolve()),
            "--search-seconds",
            str(search_seconds),
            "--executable",
            str(args.executable.resolve()),
            "--prepared-root",
            str(args.prepared_root.resolve()),
            "--sae-samples",
            str(args.sae_samples),
            "--quality-render-size",
            str(args.quality_render_size),
            *register_flags,
        ],
        cwd=repository,
        env=environment,
        check=True,
    )
    if preserve_fixed and sha256(fixed_path) != fixed_hash:
        raise RuntimeError("registration changed the frozen fixed anchor")


if __name__ == "__main__":
    main()
