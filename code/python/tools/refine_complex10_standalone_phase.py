"""Recover near-feasible standalone atlases with bounded subpixel phase search.

This stage reads only SharedAtlas candidates and the method's own fixed 1024
quality target.  It never reads an external baseline.  A global pixel-space
translation followed by an exact recrop leaves chart shapes and pairwise chart
separation unchanged, but changes the finite-resolution sampling lattice.  We
use that degree of freedom only for candidates that already satisfy the hard
stretch bounds and narrowly miss SAE and/or FLIP.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from sharedatlas.paper_l2_stretch import load_obj_face_uvs, l2_stretch
from sharedatlas.paper_surface_metrics import (
    evaluate_surface_metrics,
    prepare_surface_reference,
    probe_surface_quality_metrics,
    rasterized_covered_pixel_count,
)
from sharedatlas.run_sota_dataset import (
    FLIP_EQUIVALENCE_TOLERANCE,
    SANDER_REPORTING_EQUALITY_TOLERANCE,
    axis_scaled_uv_document,
    density_repair_source_token,
    load_json,
    method_result,
    sha256,
)


SAE_TOLERANCE = 1e-6


def successful(method: dict[str, Any]) -> bool:
    return (
        method.get("status") == "ok"
        and method.get("standalone_no_external_oracle") is True
        and all(
            key in method
            for key in (
                "l2_stretch",
                "linf_stretch",
                "sae_rgb255",
                "flip_mean",
                "texture_texels",
            )
        )
    )


def quality_passes(
    method: dict[str, Any],
    target: dict[str, Any],
    *,
    maximum_l2: float,
    maximum_linf: float,
) -> bool:
    return (
        successful(method)
        and float(method["l2_stretch"])
        <= maximum_l2 + SANDER_REPORTING_EQUALITY_TOLERANCE
        and float(method["linf_stretch"])
        <= maximum_linf + SANDER_REPORTING_EQUALITY_TOLERANCE
        and float(method["sae_rgb255"])
        <= float(target["sae_rgb255"]) + SAE_TOLERANCE
        and float(method["flip_mean"])
        <= float(target["flip_mean"]) + FLIP_EQUIVALENCE_TOLERANCE
    )


def fixed_target(asset: dict[str, Any]) -> dict[str, Any] | None:
    methods = [method for method in asset.get("methods", []) if successful(method)]
    primary = asset.get("primary_sharedatlas_method_id")
    return next(
        (method for method in methods if method.get("id") == primary),
        methods[0] if methods else None,
    )


def merge_method(methods: list[dict[str, Any]], candidate: dict[str, Any]) -> None:
    for index, method in enumerate(methods):
        if method.get("id") == candidate.get("id"):
            methods[index] = candidate
            return
    methods.append(candidate)


def phase_id(
    source_id: str,
    phase_x: float,
    phase_y: float,
    density_increment: float = 0.0,
) -> str:
    token = density_repair_source_token(source_id)
    value = (
        f"sharedatlas_standalone_phase_{token}_"
        f"px{phase_x:+.5f}_py{phase_y:+.5f}_di{density_increment:+.3f}"
    )
    return value.replace("+", "p").replace("-", "m").replace(".", "d")


def padded_id(source_id: str, gutter: int) -> str:
    return (
        f"sharedatlas_standalone_padded_g{gutter}_"
        f"{density_repair_source_token(source_id)}"
    )


def padded_method_definition(
    source: dict[str, Any],
    *,
    input_resolution: int,
    minimum_declared_scale: float,
    scale_steps: int,
    padded_gutter: int,
) -> dict[str, Any] | None:
    """Recreate a standalone search state with extra inter-chart clearance.

    The result depends only on the SharedAtlas source state.  In particular,
    no external atlas or external quality value participates in this packing
    call.  Synchronized-merge candidates are omitted because the compact
    result intentionally does not retain their merge-orbit input path.
    """
    source_id = str(source.get("id", ""))
    if "reuse_merge" in source_id:
        return None
    explicit_scale = source.get("standalone_quality_scale")
    if explicit_scale is not None:
        scale = float(explicit_scale)
    elif source_id.startswith("sharedatlas_standalone_source_density"):
        scale = 1.0
    elif source_id in {
        "sharedatlas_standalone_integer",
        "sharedatlas_standalone_adaptive",
        "sharedatlas_standalone_reuse",
        "sharedatlas_standalone_reuse_adaptive",
    }:
        scale = minimum_declared_scale
    else:
        # A compact result must provide a declared search scale for a state to
        # be reproducible.  Do not guess one from realized chart statistics.
        return None
    if not scale > 0.0:
        return None

    adaptive = bool(source.get("adaptive_chart_scales", False))
    arguments = [
        "--packing-oracle",
        "integer",
        "--silhouette-compaction",
        "--packing-starts",
        "16",
        "--texture-scale",
        f"{scale:.12g}",
        "--texture-scale-steps",
        str(scale_steps),
    ]
    if adaptive:
        arguments.extend(["--adaptive-chart-scales", "--adaptive-only"])
    else:
        # Pin the source density.  Without this flag the texture-size solver is
        # allowed to choose a different state, which would no longer be a
        # controlled clearance refinement of the selected source.
        arguments.append("--single-texture-scale")
    if "_free" in source_id:
        arguments.append("--free-rotation")

    method: dict[str, Any] = {
        "id": padded_id(source_id, padded_gutter),
        "label": (
            "SharedAtlas standalone clearance refinement "
            f"({source_id}, gutter {padded_gutter})"
        ),
        "classification": "ours_standalone",
        "ranking_comparable": True,
        "comparison_scope": "standalone_end_to_end_atlas",
        "standalone_no_external_oracle": True,
        "standalone_padded_source_id": source_id,
        "standalone_padded_gutter_px": padded_gutter,
        "standalone_quality_scale": scale,
        "arguments": arguments,
    }
    physical_charts = int(source.get("physical_charts", 0))
    stored_charts = int(source.get("stored_charts", physical_charts))
    if "_reuse" in source_id or (
        physical_charts > 0 and stored_charts < physical_charts
    ):
        method["use_repeats"] = True
    return method


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument(
        "--executable",
        type=Path,
        default=repository / "build_fill" / "sharedatlas_eval.exe",
    )
    parser.add_argument(
        "--prepared-root",
        type=Path,
        default=(
            repository
            / "data"
            / "external"
            / "partobjaverse_tiny"
            / "prepared"
        ),
    )
    parser.add_argument("--sae-samples", type=int, default=200_000)
    parser.add_argument("--quality-render-size", type=int, default=512)
    parser.add_argument("--maximum-sources", type=int, default=4)
    parser.add_argument(
        "--clearance-extra-px",
        type=int,
        default=2,
        help=(
            "extra inter-chart gutter used to make fractional phase search "
            "raster-valid"
        ),
    )
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--only-asset", action="append", default=[])
    parser.add_argument("--only-source-id", action="append", default=[])
    args = parser.parse_args()

    fixed_path = args.fixed.resolve()
    compact_path = args.compact.resolve()
    executable = args.executable.resolve()
    prepared_root = args.prepared_root.resolve()
    for required in (fixed_path, compact_path, executable, prepared_root):
        if not required.exists():
            raise FileNotFoundError(required)
    if args.maximum_sources <= 0:
        parser.error("--maximum-sources must be positive")
    if args.clearance_extra_px < 0:
        parser.error("--clearance-extra-px cannot be negative")

    fixed_document = load_json(fixed_path)
    compact_document = load_json(compact_path)
    fixed_assets = {asset["id"]: asset for asset in fixed_document.get("assets", [])}
    requested = set(args.only_asset)
    unknown = requested - {asset["id"] for asset in compact_document.get("assets", [])}
    if unknown:
        parser.error("unknown --only-asset value(s): " + ", ".join(sorted(unknown)))

    experiment = compact_document.get("experiment", {})
    if experiment.get("standalone_no_external_oracles") is not True:
        parser.error("compact input is not standalone")
    maximum_l2 = float(experiment.get("max_paper_l2", 1.55))
    maximum_linf = float(experiment.get("max_paper_linf", 3.0))
    gutter = int(experiment.get("gutter_px", 4))
    padded_gutter = gutter + args.clearance_extra_px
    minimum_declared_scale = float(experiment.get("texture_scale", 0.5))
    scale_steps = int(experiment.get("texture_scale_steps", 64))
    maximum_output_dimension = int(experiment.get("maximum_output_dimension", 2048))
    # A texture sampling lattice is periodic after one texel.  The complete
    # 8x8 fractional grid therefore covers the global phase degree of freedom
    # without an arbitrary or unbounded translation search.
    phase_pairs = [
        (step_x / 8.0, step_y / 8.0)
        for step_x in range(8)
        for step_y in range(8)
    ]
    implementation_fingerprints = {
        "sharedatlas_eval": sha256(executable),
        "run_sota_dataset": sha256(
            repository / "python" / "sharedatlas" / "run_sota_dataset.py"
        ),
        "standalone_phase_refinement": sha256(Path(__file__).resolve()),
        "paper_l2_stretch": sha256(
            repository / "python" / "sharedatlas" / "paper_l2_stretch.py"
        ),
        "paper_surface_metrics": sha256(
            repository / "python" / "sharedatlas" / "paper_surface_metrics.py"
        ),
        "render_atlas": sha256(
            repository / "python" / "sharedatlas" / "render_atlas.py"
        ),
    }
    environment = dict(os.environ)
    python_root = str((repository / "python").resolve())
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in (python_root, environment.get("PYTHONPATH", "")) if value
    )

    for asset_index, asset in enumerate(compact_document.get("assets", []), start=1):
        asset_id = str(asset["id"])
        if requested and asset_id not in requested:
            continue
        fixed_asset = fixed_assets.get(asset_id)
        target = fixed_target(fixed_asset) if fixed_asset is not None else None
        if target is None:
            continue
        methods = asset.setdefault("methods", [])
        protected = [
            method
            for method in methods
            if quality_passes(
                method,
                target,
                maximum_l2=maximum_l2,
                maximum_linf=maximum_linf,
            )
        ]
        if not protected:
            continue
        incumbent_texels = min(int(method["texture_texels"]) for method in protected)
        target_sae = float(target["sae_rgb255"])
        target_flip = float(target["flip_mean"])
        maximum_sae_gap = max(0.25, 0.05 * target_sae)
        maximum_flip_gap = max(5e-4, 0.25 * target_flip)
        invalidity_keys = (
            "flip_count",
            "degenerate_3d_count",
            "degenerate_uv_count",
            "geometric_self_overlap_pair_count",
            "inter_chart_overlap_pixels",
            "out_of_bounds_pixels",
        )
        sources: list[tuple[dict[str, Any], Path]] = []
        seen_hashes: set[str] = set()
        asset_directory = compact_path.parent / "assets" / asset_id
        for method in methods:
            method_id = str(method.get("id", ""))
            if not successful(method) or method_id.startswith(
                "sharedatlas_standalone_phase_"
            ):
                continue
            if int(method["texture_texels"]) >= incumbent_texels:
                continue
            if (
                float(method["l2_stretch"])
                > maximum_l2 + SANDER_REPORTING_EQUALITY_TOLERANCE
                or float(method["linf_stretch"])
                > maximum_linf + SANDER_REPORTING_EQUALITY_TOLERANCE
            ):
                continue
            sae_gap = max(0.0, float(method["sae_rgb255"]) - target_sae)
            flip_gap = max(0.0, float(method["flip_mean"]) - target_flip)
            if sae_gap <= SAE_TOLERANCE and flip_gap <= FLIP_EQUIVALENCE_TOLERANCE:
                continue
            if sae_gap > maximum_sae_gap or flip_gap > maximum_flip_gap:
                continue
            if any(int(method.get(key, 0)) != 0 for key in invalidity_keys):
                continue
            uv = asset_directory / method_id / "uv.json"
            if not uv.is_file():
                continue
            uv_hash = sha256(uv)
            if uv_hash in seen_hashes:
                continue
            seen_hashes.add(uv_hash)
            sources.append((method, uv))
        sources.sort(
            key=lambda item: (
                int(item[0]["texture_texels"]),
                max(0.0, float(item[0]["sae_rgb255"]) - target_sae),
                max(0.0, float(item[0]["flip_mean"]) - target_flip),
                str(item[0]["id"]),
            )
        )
        original_sources = sources[: args.maximum_sources]
        if not original_sources:
            continue

        mesh = Path(asset["mesh"]).resolve()
        input_resolution = int(asset.get("input_resolution", 1024))
        input_texture_texels = int(
            asset.get("input_texture_texels", input_resolution * input_resolution)
        )
        source_texture_value = asset.get("common_input", {}).get("source_texture")
        source_texture = (
            Path(source_texture_value).resolve() if source_texture_value else None
        )
        repeat_candidate = prepared_root / f"{asset_id}_repeats.json"
        repeat_manifest = repeat_candidate if repeat_candidate.is_file() else None
        # A fractional translation can change the integer raster certificate
        # of an exactly four-pixel geometric gutter.  Repack each bounded
        # near-feasible state with two additional pixels of clearance, then
        # phase-search both the original and padded layouts.  This is an
        # internal packing variable, not a quality relaxation.
        sources = list(original_sources)
        if args.clearance_extra_px > 0:
            common = [
                str(executable),
                "--mesh",
                str(mesh),
                "--resolution",
                str(maximum_output_dimension),
                "--gutter",
                str(padded_gutter),
                "--max-conformal",
                "1000000000",
                "--max-area-stretch",
                "1000000000",
                "--texture-size-protocol",
                "--input-resolution",
                str(input_resolution),
                "--texture-scale",
                str(minimum_declared_scale),
                "--texture-scale-steps",
                str(scale_steps),
                "--max-paper-l2",
                str(maximum_l2),
                "--max-paper-linf",
                str(maximum_linf),
            ]
            for source, _ in original_sources:
                definition = padded_method_definition(
                    source,
                    input_resolution=input_resolution,
                    minimum_declared_scale=minimum_declared_scale,
                    scale_steps=scale_steps,
                    padded_gutter=padded_gutter,
                )
                if definition is None:
                    continue
                if args.only_source_id and str(definition["id"]) not in set(
                    args.only_source_id
                ):
                    continue
                padded = method_result(
                    asset_directory,
                    definition,
                    mesh,
                    repeat_manifest,
                    common,
                    repository=repository,
                    environment=environment,
                    timeout=args.timeout,
                    force=args.force,
                    input_resolution=input_resolution,
                    input_texture_texels=input_texture_texels,
                    source_texture=source_texture,
                    sae_samples=args.sae_samples,
                    quality_render_size=args.quality_render_size,
                    implementation_fingerprints=implementation_fingerprints,
                    protocol="texture-size",
                )
                padded.update(
                    {
                        "standalone_padded_source_id": str(source["id"]),
                        "standalone_padded_gutter_px": padded_gutter,
                        "standalone_quality_scale": definition[
                            "standalone_quality_scale"
                        ],
                    }
                )
                merge_method(methods, padded)
                padded_uv = asset_directory / str(padded["id"]) / "uv.json"
                if (
                    successful(padded)
                    and padded_uv.is_file()
                    and all(int(padded.get(key, 0)) == 0 for key in invalidity_keys)
                    and float(padded["l2_stretch"])
                    <= maximum_l2 + SANDER_REPORTING_EQUALITY_TOLERANCE
                    and float(padded["linf_stretch"])
                    <= maximum_linf + SANDER_REPORTING_EQUALITY_TOLERANCE
                ):
                    sources.append((padded, padded_uv))
                    if quality_passes(
                        padded,
                        target,
                        maximum_l2=maximum_l2,
                        maximum_linf=maximum_linf,
                    ):
                        incumbent_texels = min(
                            incumbent_texels, int(padded["texture_texels"])
                        )
        # The phase search remains lexicographically texture-first.  Padded
        # sources are not preferred merely because they were generated later.
        sources.sort(
            key=lambda item: (
                int(item[0]["texture_texels"]),
                str(item[0]["id"]),
            )
        )
        if args.only_source_id:
            requested_sources = set(args.only_source_id)
            sources = [
                item for item in sources if str(item[0]["id"]) in requested_sources
            ]
            if not sources:
                print(
                    f"[{asset_index}] {asset.get('label', asset_id)}: "
                    "requested phase source is not near-feasible",
                    flush=True,
                )
                continue
        reference = prepare_surface_reference(
            mesh,
            repeat_manifest,
            args.sae_samples,
            args.quality_render_size,
            source_texture,
        )
        input_faces = load_obj_face_uvs(mesh)
        accepted: dict[str, Any] | None = None
        best_probe: tuple[float, float, float, str] | None = None
        search_started = time.perf_counter()
        scratch_directory = asset_directory / "_standalone_phase_scratch"
        scratch_directory.mkdir(parents=True, exist_ok=True)
        scratch_uv = scratch_directory / "uv.json"
        print(
            f"[{asset_index}] {asset.get('label', asset_id)}: "
            f"phase-refining {len(sources)} near-feasible source(s)",
            flush=True,
        )
        for source, source_uv in sources:
            source_document = load_json(source_uv)
            base_density = float(source.get("maximum_chart_texel_scale", 0.0))
            if not base_density > 0.0:
                base_density = float(input_resolution)
            # Reserve one full texel beyond the requested gutter so every
            # phase in [0, 1) preserves at least the requested outer border.
            phase_padding = float(gutter + 1)
            origin = axis_scaled_uv_document(
                source_document,
                axis="xy",
                density_increment=0.0,
                base_density=base_density,
                padding=phase_padding,
            )
            paper_document = l2_stretch(input_faces, origin, input_resolution)
            if (
                float(paper_document["l2_stretch"])
                > maximum_l2 + SANDER_REPORTING_EQUALITY_TOLERANCE
                or float(paper_document["linf_stretch"])
                > maximum_linf + SANDER_REPORTING_EQUALITY_TOLERANCE
            ):
                continue
            output_texels = int(origin["atlas_width"]) * int(origin["atlas_height"])
            if output_texels >= incumbent_texels:
                continue
            for phase_x, phase_y in phase_pairs:
                try:
                    document = axis_scaled_uv_document(
                        source_document,
                        axis="xy",
                        density_increment=0.0,
                        base_density=base_density,
                        padding=phase_padding,
                        phase_x=phase_x,
                        phase_y=phase_y,
                    )
                except ValueError:
                    continue
                candidate_id = phase_id(str(source["id"]), phase_x, phase_y)
                # Rejected phases are probes, not experiment artifacts.  Reuse
                # one scratch file and materialize a permanent directory only
                # after the exact SAE/FLIP target has passed.  Large meshes can
                # otherwise multiply a multi-megabyte UV document by every
                # point on the phase grid.
                scratch_uv.write_text(
                    json.dumps(document, indent=2) + "\n", encoding="utf-8"
                )
                probe = probe_surface_quality_metrics(
                    reference,
                    scratch_uv,
                    padding=2,
                    pixels_per_degree=67.0,
                    maximum_sae_rgb255=target_sae + SAE_TOLERANCE,
                )
                probe_score = (
                    max(0.0, float(probe["sae_rgb255"]) - target_sae)
                    / max(SAE_TOLERANCE, target_sae)
                    + max(0.0, float(probe["flip_mean"]) - target_flip)
                    / max(FLIP_EQUIVALENCE_TOLERANCE, target_flip)
                )
                probe_record = (
                    probe_score,
                    float(probe["sae_rgb255"]),
                    float(probe["flip_mean"]),
                    candidate_id,
                )
                if best_probe is None or probe_record < best_probe:
                    best_probe = probe_record
                if (
                    float(probe["sae_rgb255"]) > target_sae + SAE_TOLERANCE
                    or float(probe["flip_mean"])
                    > target_flip + FLIP_EQUIVALENCE_TOLERANCE
                ):
                    continue

                scratch_validity = scratch_directory / "validity.json"
                command = [
                    str(executable),
                    "--mesh",
                    str(mesh),
                    "--gutter",
                    str(gutter),
                    "--validate-packed-uv",
                    str(scratch_uv),
                    "--diagnostic-output",
                    str(scratch_validity),
                ]
                completed = subprocess.run(
                    command,
                    cwd=repository,
                    env=os.environ,
                    check=False,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                if completed.returncode != 0:
                    continue
                validity_document = load_json(scratch_validity)
                if validity_document.get("valid") is not True:
                    # Preserve the quality-favorable layout and add only the
                    # minimum bounded isotropic expansion needed to restore a
                    # four-pixel raster gutter.  Repacking would change chart
                    # placement and can discard the phase improvement.  These
                    # increments are absolute texel-density units (at most
                    # 16/1024 at source density), so the search remains small
                    # and its extra texel cost is explicit.
                    recovered = False
                    for density_increment in (1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0):
                        expanded = axis_scaled_uv_document(
                            source_document,
                            axis="xy",
                            density_increment=density_increment,
                            base_density=base_density,
                            padding=phase_padding,
                            phase_x=phase_x,
                            phase_y=phase_y,
                        )
                        expanded_texels = int(expanded["atlas_width"]) * int(
                            expanded["atlas_height"]
                        )
                        if expanded_texels >= incumbent_texels:
                            break
                        scratch_uv.write_text(
                            json.dumps(expanded, indent=2) + "\n",
                            encoding="utf-8",
                        )
                        expanded_probe = probe_surface_quality_metrics(
                            reference,
                            scratch_uv,
                            padding=2,
                            pixels_per_degree=67.0,
                            maximum_sae_rgb255=target_sae + SAE_TOLERANCE,
                        )
                        expanded_id = phase_id(
                            str(source["id"]),
                            phase_x,
                            phase_y,
                            density_increment,
                        )
                        expanded_record = (
                            max(
                                0.0,
                                float(expanded_probe["sae_rgb255"]) - target_sae,
                            )
                            / max(SAE_TOLERANCE, target_sae)
                            + max(
                                0.0,
                                float(expanded_probe["flip_mean"]) - target_flip,
                            )
                            / max(FLIP_EQUIVALENCE_TOLERANCE, target_flip),
                            float(expanded_probe["sae_rgb255"]),
                            float(expanded_probe["flip_mean"]),
                            expanded_id,
                        )
                        if best_probe is None or expanded_record < best_probe:
                            best_probe = expanded_record
                        if (
                            float(expanded_probe["sae_rgb255"])
                            > target_sae + SAE_TOLERANCE
                            or float(expanded_probe["flip_mean"])
                            > target_flip + FLIP_EQUIVALENCE_TOLERANCE
                        ):
                            continue
                        expanded_paper = l2_stretch(
                            input_faces, expanded, input_resolution
                        )
                        if (
                            float(expanded_paper["l2_stretch"])
                            > maximum_l2 + SANDER_REPORTING_EQUALITY_TOLERANCE
                            or float(expanded_paper["linf_stretch"])
                            > maximum_linf + SANDER_REPORTING_EQUALITY_TOLERANCE
                        ):
                            continue
                        completed = subprocess.run(
                            [
                                str(executable),
                                "--mesh",
                                str(mesh),
                                "--gutter",
                                str(gutter),
                                "--validate-packed-uv",
                                str(scratch_uv),
                                "--diagnostic-output",
                                str(scratch_validity),
                            ],
                            cwd=repository,
                            env=os.environ,
                            check=False,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                        )
                        if completed.returncode != 0:
                            continue
                        expanded_validity = load_json(scratch_validity)
                        if expanded_validity.get("valid") is not True:
                            continue
                        document = expanded
                        probe = expanded_probe
                        paper_document = expanded_paper
                        validity_document = expanded_validity
                        candidate_id = expanded_id
                        recovered = True
                        break
                    if not recovered:
                        continue

                directory = asset_directory / candidate_id
                directory.mkdir(parents=True, exist_ok=True)
                uv = directory / "uv.json"
                uv.write_text(
                    json.dumps(document, indent=2) + "\n", encoding="utf-8"
                )
                validity = directory / "validity.json"
                validity.write_text(
                    json.dumps(validity_document, indent=2) + "\n",
                    encoding="utf-8",
                )
                quality = directory / "quality_metrics.json"
                quality_atlas = directory / "quality_atlas.png"
                reference_render = directory / "quality_reference_render.png"
                test_render = directory / "quality_test_render.png"
                flip_error = directory / "quality_flip_error.png"
                uv_faces = __import__("numpy").asarray(
                    [face["uv"] for face in document["faces"]], dtype=float
                )
                covered = rasterized_covered_pixel_count(
                    uv_faces,
                    int(document["atlas_width"]),
                    int(document["atlas_height"]),
                )
                quality_document = evaluate_surface_metrics(
                    mesh,
                    uv,
                    input_resolution=input_resolution,
                    input_texture_texels=input_texture_texels,
                    source_texture_path=source_texture,
                    repeat_manifest_path=repeat_manifest,
                    sae_samples=args.sae_samples,
                    render_size=args.quality_render_size,
                    pixels_per_degree=67.0,
                    padding=2,
                    atlas_output=quality_atlas,
                    reference_render_output=reference_render,
                    test_render_output=test_render,
                    flip_output=flip_error,
                    reference_cache=reference,
                    precomputed_unique_covered_pixels=covered,
                )
                paper = directory / "paper_metrics.json"
                paper.write_text(
                    json.dumps(paper_document, indent=2) + "\n", encoding="utf-8"
                )
                quality.write_text(
                    json.dumps(quality_document, indent=2) + "\n", encoding="utf-8"
                )
                provenance = directory / "run_provenance.json"
                provenance_document = {
                    "schema_version": 1,
                    "generator": "standalone_global_subpixel_phase_refinement",
                    "source_method_id": str(source["id"]),
                    "source_uv_sha256": sha256(source_uv),
                    "mesh_sha256": sha256(mesh),
                    "phase_x_px": phase_x,
                    "phase_y_px": phase_y,
                    "density_increment_texels": float(
                        document.get("axis_density_repair", {}).get(
                            "density_increment_texels", 0.0
                        )
                    ),
                    "implementations": implementation_fingerprints,
                    "external_baseline_inputs": [],
                }
                provenance.write_text(
                    json.dumps(provenance_document, indent=2) + "\n",
                    encoding="utf-8",
                )
                storage = quality_document["storage"]
                candidate = copy.deepcopy(source)
                candidate.update(
                    {
                        "id": candidate_id,
                        "label": (
                            "SharedAtlas standalone global subpixel phase "
                            f"({source['id']}, {phase_x:+.5f}, {phase_y:+.5f})"
                        ),
                        "classification": "ours_standalone",
                        "ranking_comparable": True,
                        "comparison_scope": "standalone_end_to_end_atlas",
                        "standalone_no_external_oracle": True,
                        "standalone_phase_candidate": True,
                        "standalone_phase_source_id": str(source["id"]),
                        "phase_x_px": phase_x,
                        "phase_y_px": phase_y,
                        "density_increment_texels": float(
                            document.get("axis_density_repair", {}).get(
                                "density_increment_texels", 0.0
                            )
                        ),
                        "status": "ok",
                        "l2_stretch": float(paper_document["l2_stretch"]),
                        "linf_stretch": float(paper_document["linf_stretch"]),
                        "occupancy": float(storage["occupancy"]),
                        "atlas_width": int(document["atlas_width"]),
                        "atlas_height": int(document["atlas_height"]),
                        "cropped_occupancy": float(storage["occupancy"]),
                        "cropped_atlas_width": int(document["atlas_width"]),
                        "cropped_atlas_height": int(document["atlas_height"]),
                        "texture_texels": int(storage["output_texture_texels"]),
                        "texture_texel_ratio": float(
                            storage["output_to_input_texel_ratio"]
                        ),
                        "compression_ratio": float(storage["compression_ratio"]),
                        "cropped_texture_texels": int(
                            storage["output_texture_texels"]
                        ),
                        "cropped_texture_texel_ratio": float(
                            storage["output_to_input_texel_ratio"]
                        ),
                        "texture_uncompressed_rgb8_bytes": int(
                            storage["output_uncompressed_rgb8_bytes"]
                        ),
                        "texture_png_bytes": int(storage["encoded_png_bytes"]),
                        "sae_rgb255": float(
                            quality_document["sae"]["sae_rgb255"]
                        ),
                        "flip_mean": float(quality_document["flip"]["mean"]),
                        "flip_count": int(paper_document["flip_count"]),
                        "degenerate_3d_count": int(
                            validity_document["degenerate_3d_count"]
                        ),
                        "degenerate_uv_count": int(
                            validity_document["degenerate_uv_count"]
                        ),
                        "geometric_self_overlap_pair_count": int(
                            validity_document["geometric_self_overlap_pair_count"]
                        ),
                        "inter_chart_overlap_pixels": int(
                            validity_document["inter_chart_overlap_pixels"]
                        ),
                        "out_of_bounds_pixels": int(
                            validity_document["out_of_bounds_pixels"]
                        ),
                        "minimum_gutter_px": int(
                            validity_document["minimum_gutter_px"]
                        ),
                        "atlas": str(quality_atlas.resolve()),
                        "quality_metrics": str(quality.resolve()),
                        "validity": str(validity.resolve()),
                        "provenance": str(provenance.resolve()),
                        "runtime_seconds": time.perf_counter() - search_started,
                        "total_time_ms": 1000.0
                        * (time.perf_counter() - search_started),
                        "elapsed_seconds": time.perf_counter() - search_started,
                    }
                )
                if quality_passes(
                    candidate,
                    target,
                    maximum_l2=maximum_l2,
                    maximum_linf=maximum_linf,
                ):
                    accepted = candidate
                    merge_method(methods, candidate)
                    incumbent_texels = int(candidate["texture_texels"])
                    print(
                        f"  accepted {candidate_id}: "
                        f"{100.0 * float(candidate['texture_texel_ratio']):.2f}% "
                        "texels",
                        flush=True,
                    )
                    break
            if accepted is not None:
                break

        if accepted is None and best_probe is not None:
            print(
                "  no phase passed; best probe "
                f"{best_probe[3]}: SAE {best_probe[1]:.4f}, "
                f"FLIP {best_probe[2]:.6f}",
                flush=True,
            )

        protected = [
            method
            for method in methods
            if quality_passes(
                method,
                target,
                maximum_l2=maximum_l2,
                maximum_linf=maximum_linf,
            )
        ]
        if protected:
            selected = min(
                protected,
                key=lambda method: (
                    int(method["texture_texels"]),
                    float(method["linf_stretch"]),
                    float(method["l2_stretch"]),
                    float(method["sae_rgb255"]),
                    float(method["flip_mean"]),
                    str(method["id"]),
                ),
            )
            asset["primary_sharedatlas_method_id"] = str(selected["id"])
        (asset_directory / "comparison.json").write_text(
            json.dumps(asset, indent=2) + "\n", encoding="utf-8"
        )

    experiment["standalone_phase_search"] = {
        "enabled": True,
        "phase_grid": "complete 8x8 fractional texel period",
        "inter_chart_clearance_refinement_px": padded_gutter,
        "inter_chart_clearance_extra_px": args.clearance_extra_px,
        "clearance_reason": (
            "preserve the requested raster gutter under fractional sampling phase"
        ),
        "phase_clearance_density_increments_texels": [
            1.0,
            2.0,
            3.0,
            4.0,
            6.0,
            8.0,
            12.0,
            16.0,
        ],
        "phase_clearance_policy": (
            "minimum isotropic expansion of a visually feasible phase"
        ),
        "outer_padding_px": gutter + 1,
        "outer_padding_reason": (
            "one reserved texel guarantees the requested gutter for every "
            "fractional phase"
        ),
        "maximum_sources_per_asset": args.maximum_sources,
        "source_policy": "hard-stretch-valid and near own-fixed SAE/FLIP",
        "external_baseline_inputs": [],
    }
    compact_path.write_text(
        json.dumps(compact_document, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
