"""Refine standalone texture-size candidates against SharedAtlas's own 1024 target.

This development search never reads or executes Chameleon, FastAtlas, xatlas,
or TABI.  For each asset it takes the frozen fixed-budget SharedAtlas result as
the SAE/FLIP target, retains every feasible internal orientation family at
source density, and probes deterministic coarse-to-fine uniform and adaptive-
floor density grids. The final selector remains in
:mod:`sharedatlas.standalone_analysis` so candidate generation and reporting
stay separate.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from sharedatlas.run_sota_dataset import (
    FLIP_EQUIVALENCE_TOLERANCE,
    SANDER_REPORTING_EQUALITY_TOLERANCE,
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


def merge_method(
    methods: list[dict[str, Any]], candidate: dict[str, Any]
) -> None:
    for index, method in enumerate(methods):
        if method.get("id") == candidate.get("id"):
            methods[index] = candidate
            return
    methods.append(candidate)


def anchor_artifact_identity(
    method: dict[str, Any], asset_directory: Path,
) -> tuple[str, str] | None:
    """Identify the actual UV and lineage, never an algorithm ID or alias."""
    provenance_value = method.get("provenance")
    if not provenance_value:
        return None
    provenance = Path(str(provenance_value)).resolve()
    if not provenance.is_file():
        return None
    paths = [provenance.parent / "uv.json"]
    method_id = str(method.get("id", ""))
    if method_id and Path(method_id).name == method_id:
        paths.append(asset_directory / method_id / "uv.json")
    uv_hashes = {sha256(path) for path in paths if path.is_file()}
    if len(uv_hashes) != 1:
        # Missing or conflicting UVs cannot establish identity. In particular,
        # a stale alias must not acquire the identity of a refreshed parent.
        return None
    return next(iter(uv_hashes)), sha256(provenance)


def retain_fixed_anchor(
    methods: list[dict[str, Any]], target: dict[str, Any], *,
    fixed_asset_directory: Path, compact_asset_directory: Path,
    namespace: str | None = None,
) -> dict[str, Any]:
    """Reuse an exact anchor or append a content-keyed fallback without overwrites.

    Existing rows retain their original labels, measured costs, paths and
    provenance. Legacy records without accessible artifacts can still receive
    a metadata-content-keyed fallback, but are not treated as UV-verified
    matches. No fixed file or artifact is modified by this operation.
    """
    identity = anchor_artifact_identity(target, fixed_asset_directory)
    content_hash = hashlib.sha256(json.dumps(
        target, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()
    for method in methods:
        if not successful(method):
            continue
        if identity is not None and anchor_artifact_identity(method, compact_asset_directory) == identity:
            return method
        if (
            identity is None
            and method.get("standalone_fixed_anchor_content_sha256") == content_hash
        ):
            return method
    identity_hash = (
        hashlib.sha256((identity[0] + ":" + identity[1]).encode("ascii")).hexdigest()
        if identity is not None else content_hash
    )
    prefix = "sharedatlas_standalone_fixed_1024_anchor"
    if namespace is not None:
        prefix += "_" + candidate_namespace(namespace)
    occupied_ids = {str(method.get("id", "")) for method in methods}
    fallback_id = next(
        (f"{prefix}_{identity_hash[:length]}" for length in (16, 32, 64)
         if f"{prefix}_{identity_hash[:length]}" not in occupied_ids),
        None,
    )
    if fallback_id is None:
        raise RuntimeError("fixed-anchor content ID conflicts with a different existing candidate")
    fallback = copy.deepcopy(target)
    fallback.update({
        "id": fallback_id,
        "label": "SharedAtlas standalone fixed 1024 anchor",
        "standalone_fixed_anchor_candidate": True,
        "standalone_quality_target_method_id": str(target["id"]),
        "standalone_fixed_anchor_content_sha256": content_hash,
        "standalone_fixed_anchor_identity_verified": identity is not None,
    })
    if identity is not None:
        fallback["standalone_fixed_anchor_uv_sha256"] = identity[0]
        fallback["standalone_fixed_anchor_provenance_sha256"] = identity[1]
    methods.append(fallback)
    return fallback


def scale_token(scale_step: int, denominator: int) -> str:
    return f"{scale_step:04d}of{denominator:04d}"


def candidate_namespace(value: str) -> str:
    """Validate a short path-safe namespace without changing legacy IDs."""

    if not 1 <= len(value) <= 24 or not value.isascii() or not value.isalnum():
        raise argparse.ArgumentTypeError(
            "candidate namespace must contain 1 to 24 ASCII letters or digits"
        )
    return value


def anchor_relative_search_interval(
    minimum_scale: float,
    maximum_scale: float,
    target_density_scale: float,
    relative_minimum: float | None = None,
    relative_maximum: float | None = None,
) -> tuple[float, float]:
    """Restrict the declared search using only the frozen own-anchor density.

    This changes which candidates are proposed, never their quality bounds.
    With no relative limits the historical search interval is unchanged.  An
    empty intersection is returned as lower > upper so adaptive branches can
    be skipped without lifting their source-density cap.
    """

    values = (minimum_scale, maximum_scale, target_density_scale)
    if any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError("density bounds and anchor scale must be finite and positive")
    if minimum_scale > maximum_scale:
        raise ValueError("minimum density exceeds maximum density")
    for value in (relative_minimum, relative_maximum):
        if value is not None and (not math.isfinite(value) or value <= 0.0):
            raise ValueError("anchor-relative bounds must be finite and positive")
    if (
        relative_minimum is not None
        and relative_maximum is not None
        and relative_minimum > relative_maximum
    ):
        raise ValueError("anchor-relative minimum exceeds maximum")
    lower = minimum_scale
    upper = maximum_scale
    if relative_minimum is not None:
        lower = max(lower, target_density_scale * relative_minimum)
    if relative_maximum is not None:
        upper = min(upper, target_density_scale * relative_maximum)
    return lower, upper


def closed_grid_bounds(lower: float, upper: float, denominator: int) -> tuple[int, int]:
    """First/last integer grid steps inside a closed, possibly empty interval."""

    if denominator <= 0:
        raise ValueError("grid denominator must be positive")
    return (
        math.ceil(lower * denominator - 1e-12),
        math.floor(upper * denominator + 1e-12),
    )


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
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--sae-samples", type=int, default=200_000)
    parser.add_argument("--quality-render-size", type=int, default=512)
    parser.add_argument("--coarse-denominator", type=int, default=16)
    parser.add_argument("--fine-denominator", type=int, default=64)
    parser.add_argument(
        "--fine-guard-coarse-intervals",
        type=int,
        default=1,
        help=(
            "also probe this many complete coarse intervals below the first "
            "quality-feasible interval; finite-resolution SAE/FLIP are not "
            "monotone in density because texel phase changes"
        ),
    )
    parser.add_argument("--only-asset", action="append", default=[])
    parser.add_argument(
        "--candidate-namespace",
        type=candidate_namespace,
        default=None,
        help=(
            "Append a short ASCII alphanumeric token to new candidate IDs so "
            "separate refinement runs preserve earlier candidates and artifacts."
        ),
    )
    parser.add_argument(
        "--only-orientation-family",
        action="append",
        choices=("quarter", "free"),
        default=[],
        help="Restrict to an existing intrinsic source-density orientation family.",
    )
    parser.add_argument(
        "--anchor-relative-minimum-scale",
        type=float,
        default=None,
        help="Restrict proposals to at least this multiple of the frozen own-anchor density.",
    )
    parser.add_argument(
        "--anchor-relative-maximum-scale",
        type=float,
        default=None,
        help="Restrict proposals to at most this multiple of the frozen own-anchor density.",
    )
    parser.add_argument(
        "--only-topology",
        action="append",
        choices=("unique", "reuse", "reuse_merge"),
        default=[],
    )
    parser.add_argument(
        "--only-density-kind",
        action="append",
        choices=("uniform", "adaptive"),
        default=[],
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    fixed_path = args.fixed.resolve()
    compact_path = args.compact.resolve()
    executable = args.executable.resolve()
    prepared_root = args.prepared_root.resolve()
    if fixed_path == compact_path:
        parser.error("fixed anchor and mutable compact result must be different files")
    for required in (fixed_path, compact_path, executable, prepared_root):
        if not required.exists():
            raise FileNotFoundError(required)
    if args.coarse_denominator <= 0 or args.fine_denominator <= 0:
        parser.error("search denominators must be positive")
    if args.fine_denominator % args.coarse_denominator != 0:
        parser.error("fine denominator must be divisible by coarse denominator")
    if args.fine_guard_coarse_intervals < 0:
        parser.error("fine guard interval count cannot be negative")
    try:
        anchor_relative_search_interval(
            0.5,
            1.0,
            1.0,
            args.anchor_relative_minimum_scale,
            args.anchor_relative_maximum_scale,
        )
    except ValueError as error:
        parser.error(str(error))

    fixed_document = load_json(fixed_path)
    fixed_input_sha256 = sha256(fixed_path)
    compact_document = load_json(compact_path)
    fixed_assets = {asset["id"]: asset for asset in fixed_document.get("assets", [])}
    requested = set(args.only_asset)
    unknown = requested - {asset["id"] for asset in compact_document.get("assets", [])}
    if unknown:
        parser.error("unknown --only-asset value(s): " + ", ".join(sorted(unknown)))

    experiment = compact_document.get("experiment", {})
    if experiment.get("standalone_no_external_oracles") is not True:
        parser.error("compact input is not a standalone result")
    if experiment.get("protocol") != "texture-size":
        parser.error("compact input is not a texture-size result")
    if fixed_document.get("experiment", {}).get("standalone_no_external_oracles") is not True:
        parser.error("fixed input is not a standalone result")
    maximum_l2 = float(experiment.get("max_paper_l2", 1.55))
    maximum_linf = float(experiment.get("max_paper_linf", 3.0))
    minimum_declared_scale = float(experiment.get("texture_scale", 0.5))
    maximum_output_dimension = int(experiment.get("maximum_output_dimension", 2048))
    gutter = int(experiment.get("gutter_px", 4))

    implementation_paths = {
        "sharedatlas_eval": executable,
        "run_sota_dataset": (
            repository / "python" / "sharedatlas" / "run_sota_dataset.py"
        ),
        "standalone_quality_refinement": Path(__file__).resolve(),
        "paper_l2_stretch": (
            repository / "python" / "sharedatlas" / "paper_l2_stretch.py"
        ),
        "paper_surface_metrics": (
            repository / "python" / "sharedatlas" / "paper_surface_metrics.py"
        ),
        "render_atlas": repository / "python" / "sharedatlas" / "render_atlas.py",
    }
    implementation_fingerprints = {
        name: sha256(path) for name, path in implementation_paths.items()
    }
    environment = dict(os.environ)
    python_root = str((repository / "python").resolve())
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in (python_root, environment.get("PYTHONPATH", "")) if value
    )
    search_intervals: list[dict[str, Any]] = []

    for asset_index, asset in enumerate(compact_document.get("assets", []), start=1):
        asset_id = str(asset["id"])
        if requested and asset_id not in requested:
            continue
        target_asset = fixed_assets.get(asset_id)
        target = fixed_target(target_asset) if target_asset is not None else None
        if target is None:
            print(f"[{asset_index}] {asset_id}: no fixed target; skipped", flush=True)
            continue
        methods = asset.setdefault("methods", [])
        # Keep the exact frozen atlas available without replacing a historical
        # anchor alias or refreshing a matching candidate's metadata.
        fixed_fallback = retain_fixed_anchor(
            methods, target,
            fixed_asset_directory=fixed_path.parent / "assets" / asset_id,
            compact_asset_directory=compact_path.parent / "assets" / asset_id,
            namespace=args.candidate_namespace,
        )
        input_resolution = int(asset.get("input_resolution", 1024))
        family_endpoints = [
            method
            for method in methods
            if successful(method)
            and str(method.get("id", "")).startswith(
                "sharedatlas_standalone_source_density"
            )
        ]
        if not family_endpoints:
            fixed_is_feasible = quality_passes(
                fixed_fallback,
                target,
                maximum_l2=maximum_l2,
                maximum_linf=maximum_linf,
            )
            if fixed_is_feasible:
                asset["primary_sharedatlas_method_id"] = fixed_fallback["id"]
            print(
                f"[{asset_index}] {asset_id}: no source-density family is "
                "available; "
                + (
                    "retained feasible fixed anchor"
                    if fixed_is_feasible
                    else "no feasible fixed fallback"
                ),
                flush=True,
            )
            continue
        source_density_feasible = any(
            quality_passes(
                method,
                target,
                maximum_l2=maximum_l2,
                maximum_linf=maximum_linf,
            )
            for method in family_endpoints
        )
        family_specs: list[tuple[str, bool]] = []
        for endpoint in family_endpoints:
            free_rotation = str(endpoint["id"]).endswith("_free")
            spec = ("free" if free_rotation else "quarter", free_rotation)
            if spec not in family_specs:
                family_specs.append(spec)
        if args.only_orientation_family:
            requested_families = set(args.only_orientation_family)
            family_specs = [spec for spec in family_specs if spec[0] in requested_families]
        print(
            f"[{asset_index}] {asset.get('label', asset_id)}: target="
            f"{target['id']}, families="
            + ",".join(family for family, _ in family_specs),
            flush=True,
        )

        target_density_scale = float(
            target.get("maximum_chart_texel_scale", input_resolution)
        ) / input_resolution
        unquantized_maximum_search_scale = max(
            1.0,
            target_density_scale + 1.0 / args.coarse_denominator,
        )
        maximum_search_scale = (
            math.ceil(
                unquantized_maximum_search_scale * args.coarse_denominator
                - 1e-12
            )
            / args.coarse_denominator
        )
        if not source_density_feasible:
            print(
                "  source density does not meet the fixed target; extending "
                f"the intrinsic search to {maximum_search_scale:.6f}x",
                flush=True,
            )
        input_texture_texels = int(
            asset.get("input_texture_texels", input_resolution * input_resolution)
        )
        mesh = Path(asset["mesh"]).resolve()
        common_input = asset.get("common_input", {})
        source_texture_value = common_input.get("source_texture")
        source_texture = (
            Path(source_texture_value).resolve() if source_texture_value else None
        )
        repeat_candidate = prepared_root / f"{asset_id}_repeats.json"
        repeat_manifest = repeat_candidate if repeat_candidate.is_file() else None
        topology_specs: list[tuple[str, bool, str | None]] = [
            ("unique", False, None)
        ]
        repeat_groups = (
            load_json(repeat_manifest).get("repeat_groups", [])
            if repeat_manifest is not None
            else []
        )
        reuse_endpoint_is_valid = any(
            successful(method)
            and str(method.get("id", "")).startswith(
                "sharedatlas_standalone_reuse"
            )
            for method in methods
        )
        if repeat_groups and reuse_endpoint_is_valid:
            topology_specs.append(("reuse", True, None))
        merge_template = next(
            (
                method
                for method in methods
                if method.get("id")
                == "sharedatlas_standalone_reuse_merge_adaptive"
                and method.get("merge_orbits")
            ),
            None,
        )
        if repeat_groups and merge_template is not None:
            topology_specs.append(
                ("reuse_merge", True, str(merge_template["merge_orbits"]))
            )
        if args.only_topology:
            requested_topologies = set(args.only_topology)
            topology_specs = [
                spec for spec in topology_specs if spec[0] in requested_topologies
            ]
        asset_directory = compact_path.parent / "assets" / asset_id
        common = [
            str(executable),
            "--mesh",
            str(mesh),
            "--resolution",
            str(maximum_output_dimension),
            "--gutter",
            str(gutter),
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
            str(args.fine_denominator),
            "--max-paper-l2",
            str(maximum_l2),
            "--max-paper-linf",
            str(maximum_linf),
        ]

        def evaluate(
            kind: str,
            topology: str,
            use_repeats: bool,
            merge_orbits: str | None,
            family: str,
            free_rotation: bool,
            step: int,
            denominator: int,
            tier: str,
        ) -> dict[str, Any]:
            scale = step / denominator
            prefix = "quality" if kind == "uniform" else "adaptive_quality"
            topology_token = "" if topology == "unique" else f"_{topology}"
            method_id = (
                f"sharedatlas_standalone_{prefix}{topology_token}_"
                f"{family}_{tier}_"
                f"{scale_token(step, denominator)}"
            )
            if args.candidate_namespace is not None:
                method_id += f"_{args.candidate_namespace}"
            arguments = [
                "--packing-oracle",
                "integer",
                "--silhouette-compaction",
                "--packing-starts",
                "16",
                "--texture-scale",
                f"{scale:.12g}",
                "--texture-scale-steps",
                str(denominator),
            ]
            if kind == "uniform":
                arguments.append("--single-texture-scale")
                if scale > 1.0 + 1e-12:
                    arguments.append("--allow-density-increase")
            else:
                arguments.extend(["--adaptive-chart-scales", "--adaptive-only"])
            if free_rotation:
                arguments.append("--free-rotation")
            method = {
                "id": method_id,
                "label": (
                    "SharedAtlas standalone internal-quality "
                    f"{kind} density search "
                    f"({topology}, {family}, {step}/{denominator})"
                ),
                "classification": "ours_standalone",
                "ranking_comparable": True,
                "comparison_scope": "standalone_end_to_end_atlas",
                "standalone_no_external_oracle": True,
                "standalone_quality_candidate": True,
                "standalone_density_kind": kind,
                "standalone_topology_kind": topology,
                "standalone_quality_target_method_id": str(target["id"]),
                "standalone_quality_scale": scale,
                "standalone_quality_candidate_namespace": args.candidate_namespace,
                "arguments": arguments,
            }
            if use_repeats:
                method["use_repeats"] = True
            if merge_orbits:
                method["merge_orbits"] = merge_orbits
            candidate = method_result(
                asset_directory,
                method,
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
            candidate["standalone_quality_target_method_id"] = str(target["id"])
            candidate["standalone_quality_scale"] = scale
            candidate["standalone_quality_candidate_namespace"] = args.candidate_namespace
            candidate["standalone_quality_candidate"] = True
            candidate["standalone_density_kind"] = kind
            candidate["standalone_topology_kind"] = topology
            candidate["standalone_maximum_search_scale"] = maximum_search_scale
            merge_method(methods, candidate)
            return candidate

        def search_family(
            kind: str,
            topology: str,
            use_repeats: bool,
            merge_orbits: str | None,
            family: str,
            free_rotation: bool,
        ) -> None:
            minimum_scale = minimum_declared_scale
            if kind == "uniform":
                minimum_scale = max(
                    minimum_scale,
                    1.0 / maximum_l2,
                    1.0 / maximum_linf,
                )
            family_maximum_scale = (
                maximum_search_scale if kind == "uniform" else 1.0
            )
            minimum_scale, family_maximum_scale = anchor_relative_search_interval(
                minimum_scale,
                family_maximum_scale,
                target_density_scale,
                args.anchor_relative_minimum_scale,
                args.anchor_relative_maximum_scale,
            )
            search_intervals.append(
                {
                    "asset": asset_id,
                    "anchor_method_id": str(target["id"]),
                    "anchor_density_scale": target_density_scale,
                    "density_kind": kind,
                    "topology": topology,
                    "orientation_family": family,
                    "minimum_scale": minimum_scale,
                    "maximum_scale": family_maximum_scale,
                    "empty": minimum_scale > family_maximum_scale,
                }
            )
            if minimum_scale > family_maximum_scale:
                print(f"  {kind}/{family}: empty anchor-relative search interval", flush=True)
                return
            first_coarse, last_coarse = closed_grid_bounds(
                minimum_scale, family_maximum_scale, args.coarse_denominator
            )
            first_coarse = max(1, first_coarse)
            lower_scale = minimum_scale
            upper_scale = family_maximum_scale
            step = first_coarse
            coarse_feasible = False
            while step <= last_coarse:
                declared_scale = step / args.coarse_denominator
                candidate = evaluate(
                    kind,
                    topology,
                    use_repeats,
                    merge_orbits,
                    family,
                    free_rotation,
                    step,
                    args.coarse_denominator,
                    "coarse",
                )
                # At a sufficiently high floor the adaptive assignment can
                # collapse to one common chart scale.  From that point onward
                # increasing the floor only reproduces uniform-density states
                # already searched immediately above for this topology and
                # orientation family.  Keep the collapsed candidate itself,
                # then stop this dominated adaptive branch.
                if (
                    kind == "adaptive"
                    and candidate.get("status") == "ok"
                    and candidate.get("adaptive_chart_scales") is False
                ):
                    return
                if quality_passes(
                    candidate,
                    target,
                    maximum_l2=maximum_l2,
                    maximum_linf=maximum_linf,
                ):
                    upper_scale = declared_scale
                    coarse_feasible = True
                    break
                lower_scale = declared_scale
                next_step = step + 1
                if kind == "adaptive" and candidate.get("status") == "ok":
                    # The C++ optimizer may raise the smallest assigned chart
                    # scale above the declared floor to satisfy L2.  Every
                    # declared floor up to that realized minimum generates the
                    # same assignment, so jump directly past the plateau.
                    realized_minimum = float(
                        candidate.get("minimum_chart_texel_scale", 0.0)
                    ) / input_resolution
                    plateau_end = math.floor(
                        realized_minimum * args.coarse_denominator + 1e-12
                    )
                    if plateau_end > step:
                        lower_scale = max(
                            lower_scale,
                            plateau_end / args.coarse_denominator,
                        )
                        next_step = plateau_end + 1
                step = next_step

            fine_steps_per_coarse = (
                args.fine_denominator // args.coarse_denominator
            )
            boundary_first_fine = (
                math.floor(lower_scale * args.fine_denominator + 1e-12) + 1
            )
            minimum_fine = max(
                1,
                math.ceil(minimum_scale * args.fine_denominator - 1e-12),
            )
            if coarse_feasible:
                first_fine = max(
                    minimum_fine,
                    boundary_first_fine
                    - args.fine_guard_coarse_intervals * fine_steps_per_coarse,
                )
                _, final_fine = closed_grid_bounds(
                    minimum_scale, upper_scale, args.fine_denominator
                )
            else:
                # SAE and FLIP at finite resolution are not monotone in
                # density: changing the scale changes the texel phase.  If
                # every coarse sample fails, refining only the final coarse
                # interval can therefore miss a feasible candidate in any
                # earlier interval.  Audit every non-coarse fine-grid point
                # across the declared range.  Runtime is secondary in this
                # quality-first development protocol.
                first_fine = minimum_fine
                _, final_fine = closed_grid_bounds(
                    minimum_scale, family_maximum_scale, args.fine_denominator
                )
            for step in range(first_fine, final_fine + 1):
                if step % fine_steps_per_coarse == 0:
                    # This exact density was already audited in the coarse
                    # sweep; avoid a duplicate atlas with a different ID.
                    continue
                evaluate(
                    kind,
                    topology,
                    use_repeats,
                    merge_orbits,
                    family,
                    free_rotation,
                    step,
                    args.fine_denominator,
                    "fine",
                )

        for topology, use_repeats, merge_orbits in topology_specs:
            for family, free_rotation in family_specs:
                requested_kinds = set(args.only_density_kind)
                if not requested_kinds or "uniform" in requested_kinds:
                    search_family(
                        "uniform",
                        topology,
                        use_repeats,
                        merge_orbits,
                        family,
                        free_rotation,
                    )
                if not requested_kinds or "adaptive" in requested_kinds:
                    search_family(
                        "adaptive",
                        topology,
                        use_repeats,
                        merge_orbits,
                        family,
                        free_rotation,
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
            asset["primary_sharedatlas_method_id"] = selected["id"]
            print(
                f"  selected {selected['id']}: "
                f"{100.0 * float(selected['texture_texel_ratio']):.2f}% texels",
                flush=True,
            )
        (asset_directory / "comparison.json").write_text(
            json.dumps(asset, indent=2) + "\n", encoding="utf-8"
        )

    experiment["selection_policy"] = "standalone_own_fixed_quality_bounded"
    experiment["standalone_quality_target"] = "own_fixed_1024_result"
    experiment["standalone_quality_target_path"] = str(fixed_path)
    if sha256(fixed_path) != fixed_input_sha256:
        raise RuntimeError("frozen fixed anchor changed while density refinement was running")
    experiment["standalone_quality_target_sha256"] = fixed_input_sha256
    experiment["standalone_quality_search"] = {
        "coarse_denominator": args.coarse_denominator,
        "fine_denominator": args.fine_denominator,
        "fine_guard_coarse_intervals": args.fine_guard_coarse_intervals,
        "candidate_namespace": args.candidate_namespace,
        "requested_orientation_families": args.only_orientation_family or "all intrinsic families",
        "anchor_relative_minimum_scale": args.anchor_relative_minimum_scale,
        "anchor_relative_maximum_scale": args.anchor_relative_maximum_scale,
        "resolved_search_intervals": search_intervals,
        "search_range_source": "declared range intersected with frozen own-anchor-relative bounds",
        "retain_intermediate_candidates_above_incumbent_texels": True,
        "fine_guard_reason": (
            "finite-resolution SAE/FLIP can change non-monotonically with "
            "texel phase"
        ),
        "no_coarse_feasible_policy": (
            "audit every non-coarse fine-grid density over the full range"
        ),
        "orientation_family_policy": (
            "search every source-density family satisfying own fixed SAE/FLIP target"
        ),
        "density_families": ["uniform", "adaptive-floor"],
        "topology_families": ["unique", "reuse", "reuse-merge-if-configured"],
        "reuse_topology_gate": (
            "non-empty repeat groups and a valid standalone reuse endpoint"
        ),
        "adaptive_uniform_collapse_early_exit": True,
        "adaptive_realized_floor_plateau_jump": True,
    }
    compact_path.write_text(
        json.dumps(compact_document, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
