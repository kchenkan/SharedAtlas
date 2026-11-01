"""Packing-aware carving of frozen standalone SharedAtlas candidates.

The refinement is deliberately baseline independent: each source is an
already-certified standalone candidate, the storage cap is that source's own
atlas area, and the quality guard is SharedAtlas's frozen fixed-budget anchor.
No Chameleon, FastAtlas, xatlas, or TABI artifact is read by this tool.
The optional sampling-diverse policy ranks sources by covered texels, not
temporary canvas area. This is only a source-search surrogate: final selection,
storage guards, and reported texels still use the actual output width * height.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from sharedatlas.run_sota_dataset import (
    FLIP_EQUIVALENCE_TOLERANCE,
    QUALITY_GUARD_KEYS,
    SANDER_REPORTING_EQUALITY_TOLERANCE,
    load_json,
    packing_aware_carving_candidates,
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


def fixed_target(asset: dict[str, Any]) -> dict[str, Any] | None:
    methods = [method for method in asset.get("methods", []) if successful(method)]
    primary = str(asset.get("primary_sharedatlas_method_id", ""))
    return next(
        (method for method in methods if str(method.get("id")) == primary),
        methods[0] if methods else None,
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
        and float(method.get("l2_stretch", math.inf))
        <= maximum_l2 + SANDER_REPORTING_EQUALITY_TOLERANCE
        and float(method.get("linf_stretch", math.inf))
        <= maximum_linf + SANDER_REPORTING_EQUALITY_TOLERANCE
        and float(method.get("sae_rgb255", math.inf))
        <= float(target["sae_rgb255"]) + SAE_TOLERANCE
        and float(method.get("flip_mean", math.inf))
        <= float(target["flip_mean"]) + FLIP_EQUIVALENCE_TOLERANCE
    )


def merge_method(methods: list[dict[str, Any]], candidate: dict[str, Any]) -> None:
    for index, method in enumerate(methods):
        if str(method.get("id")) == str(candidate.get("id")):
            methods[index] = candidate
            return
    methods.append(candidate)


def source_uv_path(asset_directory: Path, method: dict[str, Any]) -> Path | None:
    if method.get("standalone_retiling_candidate") is True:
        return None
    direct = asset_directory / str(method["id"]) / "uv.json"
    provenance_value = method.get("provenance")
    inherited = (
        Path(str(provenance_value)).resolve().parent / "uv.json"
        if provenance_value else None
    )
    if direct.is_file():
        if (
            inherited is not None and inherited.is_file()
            and inherited.resolve() != direct.resolve()
            and sha256(inherited) != sha256(direct)
        ):
            raise ValueError(f"{method['id']}: copied source UV differs from provenance")
        candidate = direct
    elif inherited is not None and inherited.is_file():
        candidate = inherited
    else:
        return None
    # Early replay records predate the explicit flag. Read only this new
    # operation's UV to prevent recursively carving a retiling layout; do not
    # load every historical source artifact during ranking.
    if (str(method.get("id", "")).startswith("sharedatlas_standalone_stored_retile_")
            or method.get("standalone_layout_generator") == "standalone_stored_texture_retile"):
        if load_json(candidate).get("texture_retiling") is not None:
            return None
    return candidate


def topology_key(method: dict[str, Any]) -> tuple[str, int]:
    document = str(method.get("id", ""))
    if "reuse_merge" in document:
        family = "reuse_merge"
    elif "reuse" in document:
        family = "reuse"
    else:
        family = "unique"
    return family, int(method.get("stored_charts", 0))


PARETO_KEYS = (
    "texture_texels",
    "l2_stretch",
    "linf_stretch",
    "sae_rgb255",
    "flip_mean",
)
SAMPLING_RANK_KEY = "_source_covered_texels_rank"


def pareto_front(
    methods: list[dict[str, Any]], *, keys: tuple[str, ...] = PARETO_KEYS,
) -> list[dict[str, Any]]:
    """Return the deterministic all-lower-is-better nondominated source set."""

    unique: dict[tuple[float, ...], dict[str, Any]] = {}
    for method in methods:
        values = tuple(float(method[key]) for key in keys)
        incumbent = unique.get(values)
        if incumbent is None or str(method["id"]) < str(incumbent["id"]):
            unique[values] = method
    candidates = list(unique.values())
    front: list[dict[str, Any]] = []
    for candidate in candidates:
        values = tuple(float(candidate[key]) for key in keys)
        dominated = False
        for other in candidates:
            if other is candidate:
                continue
            other_values = tuple(float(other[key]) for key in keys)
            if all(left <= right for left, right in zip(other_values, values)) and any(
                left < right for left, right in zip(other_values, values)
            ):
                dominated = True
                break
        if not dominated:
            front.append(candidate)
    return sorted(front, key=lambda method: (int(method[keys[0]]), str(method["id"])))


def diverse_pareto_sources(
    methods: list[dict[str, Any]], maximum_sources: int, *, keys: tuple[str, ...] = PARETO_KEYS,
) -> list[dict[str, Any]]:
    """Farthest-point sample the intrinsic metric frontier without pivots."""

    front = pareto_front(methods, keys=keys)
    if len(front) <= maximum_sources:
        return front
    values = np.asarray(
        [[float(method[key]) for key in keys] for method in front],
        dtype=np.float64,
    )
    # Texels span a much wider numerical range than the quality metrics.
    values[:, 0] = np.log(np.maximum(values[:, 0], 1.0))
    minima = values.min(axis=0)
    spans = values.max(axis=0) - minima
    normalized = (values - minima) / np.where(spans > 0.0, spans, 1.0)
    selected = [0]
    if maximum_sources > 1:
        selected.append(len(front) - 1)
    while len(selected) < maximum_sources:
        remaining = [index for index in range(len(front)) if index not in selected]
        next_index = max(
            remaining,
            key=lambda index: (
                min(
                    float(np.linalg.norm(normalized[index] - normalized[chosen]))
                    for chosen in selected
                ),
                -int(front[index][keys[0]]),
                str(front[index]["id"]),
            ),
        )
        selected.append(next_index)
    return [front[index] for index in sorted(selected)]


def source_covered_texels(method: dict[str, Any]) -> int | None:
    """Recover measured useful pixel count without inventing missing occupancy."""
    try:
        texels = float(method["texture_texels"])
        occupancy = float(method["occupancy"])
    except (KeyError, TypeError, ValueError):
        return None
    if (not math.isfinite(texels) or texels <= 0 or not texels.is_integer()
            or not math.isfinite(occupancy) or not 0 <= occupancy <= 1):
        return None
    return round(texels * occupancy)


def sampling_diverse_sources(
    methods: list[dict[str, Any]], maximum_sources: int,
) -> list[dict[str, Any]]:
    """Rank a copy by occupied samples, then return unchanged source objects."""
    proxies = []
    originals = {}
    for method in methods:
        covered = source_covered_texels(method)
        if covered is None:
            continue
        proxy = {**method, SAMPLING_RANK_KEY: covered}
        proxies.append(proxy)
        originals[id(proxy)] = method
    selected = diverse_pareto_sources(
        proxies, maximum_sources, keys=(SAMPLING_RANK_KEY, *PARETO_KEYS[1:]),
    )
    return [originals[id(proxy)] for proxy in selected]


def carving_source_budget(
    source: dict[str, Any], methods: list[dict[str, Any]], target: dict[str, Any],
    *, maximum_l2: float, maximum_linf: float, require_improvement: bool,
    gutter_px: int = 4,
) -> dict[str, Any]:
    """Bound this rigid search using only currently feasible own-method outputs."""
    source_texels = int(source["texture_texels"])
    result = {
        "source_method_id": str(source["id"]), "source_texels": source_texels,
        "maximum_search_texels": source_texels, "require_texel_improvement": require_improvement,
        "incumbent_method_id": None, "incumbent_texels": None, "incumbent_provenance": None,
        "source_covered_texels": source_covered_texels(source), "skip_reason": None,
        "lower_bound_scope": (
            "Only this source's fixed-sampling rigid carving/repacking; not a lower bound "
            "for resampling, adaptive density, or other content representations."
        ),
        "external_baseline_inputs": [],
    }
    if not require_improvement:
        return result
    feasible = [
        method for method in methods
        if str(method.get("id", "")).startswith("sharedatlas_")
        and quality_passes(method, target, maximum_l2=maximum_l2, maximum_linf=maximum_linf)
        and math.isfinite(float(method["texture_texels"]))
        and float(method["texture_texels"]).is_integer()
        and int(method["texture_texels"]) > 0
    ]
    if not feasible:
        result.update(maximum_search_texels=None, skip_reason="no_own_quality_feasible_incumbent")
        return result
    incumbent = min(feasible, key=lambda method: (int(method["texture_texels"]), str(method["id"])))
    cap = min(source_texels, int(incumbent["texture_texels"]) - 1)
    result.update(maximum_search_texels=cap, incumbent_method_id=str(incumbent["id"]),
                  incumbent_texels=int(incumbent["texture_texels"]),
                  incumbent_provenance=incumbent.get("provenance"))
    covered = result["source_covered_texels"]
    if cap <= 0:
        result["skip_reason"] = "no_positive_improving_texel_budget"
    elif covered is not None and (covered > cap or (covered == cap and gutter_px > 0)):
        # Equal coverage also leaves no room for the required positive gutter.
        # This does not prune later density/resampling searches on the asset.
        result["skip_reason"] = "fixed_sampling_covered_texels_exhaust_budget"
    return result


def select_sources(
    asset: dict[str, Any],
    target: dict[str, Any],
    *,
    asset_directory: Path,
    maximum_l2: float,
    maximum_linf: float,
    maximum_sources: int,
    source_policy: str = "quality-anchor",
) -> list[dict[str, Any]]:
    """Choose compact, topology-diverse, non-carved standalone sources."""

    eligible = [
        method
        for method in asset.get("methods", [])
        if successful(method)
        and float(method["l2_stretch"])
        <= maximum_l2 + SANDER_REPORTING_EQUALITY_TOLERANCE
        and float(method["linf_stretch"])
        <= maximum_linf + SANDER_REPORTING_EQUALITY_TOLERANCE
        and not str(method.get("id", "")).startswith(
            "sharedatlas_packing_aware_carving_"
        )
        and source_uv_path(asset_directory, method) is not None
    ]
    feasible = [
        method
        for method in eligible
        if quality_passes(
            method,
            target,
            maximum_l2=maximum_l2,
            maximum_linf=maximum_linf,
        )
    ]
    if source_policy in ("pareto-diverse", "sampling-diverse"):
        # Rigid carving/repacking preserves a source's sampling density and
        # cannot be relied upon to repair an SAE/FLIP failure.  Sample the
        # intrinsic Pareto frontier only after enforcing the same full quality
        # guard used by final selection; otherwise the minimum-texel point can
        # be an impossible source whose quality already exceeds the target.
        if source_policy == "sampling-diverse":
            # A sparse temporary shelf can be large despite containing fewer
            # sampled pixels. Its canvas size need not survive rigid repacking.
            # Only this proposal ranking changes; every original metric stays intact.
            return sampling_diverse_sources(feasible, maximum_sources)
        return diverse_pareto_sources(feasible, maximum_sources)
    feasible.sort(
        key=lambda method: (
            int(method["texture_texels"]),
            -float(method.get("occupancy", 0.0)),
            str(method["id"]),
        )
    )
    selected: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for method in feasible:
        key = topology_key(method)
        if key in seen:
            continue
        selected.append(method)
        seen.add(key)
        if len(selected) >= maximum_sources:
            break
    return selected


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
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--sae-samples", type=int, default=200_000)
    parser.add_argument("--quality-render-size", type=int, default=512)
    parser.add_argument("--maximum-sources", type=int, default=2)
    parser.add_argument(
        "--source-policy",
        choices=("quality-anchor", "pareto-diverse", "sampling-diverse"),
        default="quality-anchor",
        help="sampling-diverse uses covered pixels only to rank sources; final texels remain actual W*H.",
    )
    parser.add_argument("--maximum-carved-pieces", type=int, default=1024)
    parser.add_argument("--maximum-orders", type=int, default=32)
    parser.add_argument("--placement-beam-width", type=int, default=1)
    parser.add_argument("--placement-branching", type=int, default=2)
    parser.add_argument("--maximum-provisional-candidates", type=int, default=1)
    parser.add_argument("--require-texel-improvement", action="store_true",
                        help="Cap source search by the best current own-quality-feasible texels minus one; never uses external baselines.")
    parser.add_argument("--tile-size", type=int, action="append", default=[])
    parser.add_argument("--large-chart-threshold", type=int, default=0)
    parser.add_argument("--large-chart-maximum-sources", type=int, default=0)
    parser.add_argument("--large-chart-maximum-orders", type=int, default=0)
    parser.add_argument(
        "--large-chart-tile-size", type=int, action="append", default=[]
    )
    parser.add_argument("--only-asset", action="append", default=[])
    args = parser.parse_args()
    if args.maximum_sources <= 0:
        parser.error("--maximum-sources must be positive")
    if args.maximum_carved_pieces <= 0:
        parser.error("--maximum-carved-pieces must be positive")
    if args.maximum_orders <= 0:
        parser.error("--maximum-orders must be positive")
    if args.large_chart_threshold < 0:
        parser.error("--large-chart-threshold must be non-negative")
    if args.large_chart_maximum_sources < 0:
        parser.error("--large-chart-maximum-sources must be non-negative")
    if args.large_chart_maximum_orders < 0:
        parser.error("--large-chart-maximum-orders must be non-negative")
    if args.placement_beam_width <= 0 or args.placement_branching <= 0:
        parser.error("beam width and placement branching must be positive")
    if args.maximum_provisional_candidates <= 0:
        parser.error("maximum provisional candidates must be positive")
    if any(tile <= 0 for tile in args.tile_size):
        parser.error("--tile-size values must be positive")
    if any(tile <= 0 for tile in args.large_chart_tile_size):
        parser.error("--large-chart-tile-size values must be positive")
    large_chart_schedule_enabled = args.large_chart_threshold > 0
    if large_chart_schedule_enabled and (
        args.large_chart_maximum_sources <= 0
        or args.large_chart_maximum_orders <= 0
        or not args.large_chart_tile_size
    ):
        parser.error(
            "the enabled large-chart schedule requires positive source/order "
            "limits and at least one tile size"
        )

    fixed_path = args.fixed.resolve()
    compact_path = args.compact.resolve()
    executable = args.executable.resolve()
    fixed = load_json(fixed_path)
    compact = load_json(compact_path)
    experiment = compact.get("experiment", {})
    if experiment.get("standalone_no_external_oracles") is not True:
        parser.error("compact result is not a standalone experiment")
    maximum_l2 = float(experiment.get("max_paper_l2", 1.55))
    maximum_linf = float(experiment.get("max_paper_linf", 3.0))
    maximum_dimension = int(experiment.get("maximum_output_dimension", 2048))
    gutter = int(experiment.get("gutter_px", 4))
    fixed_assets = {str(asset["id"]): asset for asset in fixed.get("assets", [])}
    requested = set(map(str, args.only_asset))
    environment = dict(os.environ)
    python_root = str((repository / "python").resolve())
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in (python_root, environment.get("PYTHONPATH", "")) if value
    )
    implementation_fingerprints = dict(
        experiment.get("implementation_fingerprints", {})
    )
    for name, path in (
        ("run_sota_dataset", repository / "python" / "sharedatlas" / "run_sota_dataset.py"),
        ("packing_aware_carving", repository / "python" / "sharedatlas" / "packing_aware_carving.py"),
        ("paper_surface_metrics", repository / "python" / "sharedatlas" / "paper_surface_metrics.py"),
    ):
        implementation_fingerprints[name] = sha256(path)

    refinement_records: list[dict[str, Any]] = []
    source_budget_records: list[dict[str, Any]] = []
    for asset in compact.get("assets", []):
        asset_id = str(asset["id"])
        if requested and asset_id not in requested:
            continue
        target_asset = fixed_assets.get(asset_id)
        target = fixed_target(target_asset) if target_asset is not None else None
        if target is None:
            print(f"{asset_id}: no fixed target", flush=True)
            continue
        methods = asset.setdefault("methods", [])
        asset_directory = compact_path.parent / "assets" / asset_id
        sources = select_sources(
            asset,
            target,
            asset_directory=asset_directory,
            maximum_l2=maximum_l2,
            maximum_linf=maximum_linf,
            maximum_sources=args.maximum_sources,
            source_policy=args.source_policy,
        )
        if not sources:
            print(f"{asset.get('label', asset_id)}: no feasible carving source", flush=True)
            continue
        if large_chart_schedule_enabled:
            retained_sources: list[dict[str, Any]] = []
            retained_large_sources = 0
            for source in sources:
                chart_count = int(
                    source.get("stored_charts")
                    or source.get("canonical_charts")
                    or 0
                )
                if chart_count >= args.large_chart_threshold:
                    if retained_large_sources >= args.large_chart_maximum_sources:
                        continue
                    retained_large_sources += 1
                retained_sources.append(source)
            sources = retained_sources
        input_resolution = int(asset.get("input_resolution", 1024))
        input_texture_texels = int(
            asset.get("input_texture_texels", input_resolution * input_resolution)
        )
        mesh = Path(str(asset["mesh"])).resolve()
        common_input = asset.get("common_input", {})
        source_texture_value = common_input.get("source_texture")
        source_texture = (
            Path(str(source_texture_value)).resolve() if source_texture_value else None
        )
        repeat_candidate = args.prepared_root.resolve() / f"{asset_id}_repeats.json"
        repeat_manifest = repeat_candidate if repeat_candidate.is_file() else None
        for source in sources:
            budget = carving_source_budget(
                source, methods, target, maximum_l2=maximum_l2, maximum_linf=maximum_linf,
                require_improvement=args.require_texel_improvement, gutter_px=gutter,
            )
            if args.require_texel_improvement:
                source_budget_records.append({"asset": asset_id, **budget})
                if budget["skip_reason"] is not None:
                    print(f"{asset_id}: skip source {source['id']}: {budget['skip_reason']} "
                          f"(covered={budget['source_covered_texels']}, cap={budget['maximum_search_texels']})",
                          flush=True)
                    continue
                print(f"{asset_id}: source {source['id']} uses improving cap "
                      f"{budget['maximum_search_texels']} from own incumbent {budget['incumbent_method_id']}",
                      flush=True)
            source_uv = source_uv_path(asset_directory, source)
            direct_uv = asset_directory / str(source["id"]) / "uv.json"
            if source_uv is None:
                continue
            if source_uv != direct_uv:
                direct_uv.parent.mkdir(parents=True, exist_ok=True)
                direct_uv.write_bytes(source_uv.read_bytes())
            source_chart_count = int(
                source.get("stored_charts")
                or source.get("canonical_charts")
                or 0
            )
            is_large_chart_source = (
                large_chart_schedule_enabled
                and source_chart_count >= args.large_chart_threshold
            )
            effective_maximum_orders = (
                min(args.maximum_orders, args.large_chart_maximum_orders)
                if is_large_chart_source
                else args.maximum_orders
            )
            tile_sizes = (
                list(dict.fromkeys(args.large_chart_tile_size))
                if is_large_chart_source
                else (args.tile_size or [None])
            )
            if is_large_chart_source:
                print(
                    f"{asset.get('label', asset_id)}: large-chart hybrid "
                    f"schedule ({source_chart_count} charts, "
                    f"{effective_maximum_orders} orders, tiles {tile_sizes})",
                    flush=True,
                )
            generated: list[dict[str, Any]] = []
            for tile_size in tile_sizes:
                generated.extend(
                    packing_aware_carving_candidates(
                        asset_directory,
                        methods,
                        source,
                        mesh,
                        repeat_manifest,
                        executable=executable,
                        repository=repository,
                        environment=environment,
                        timeout=args.timeout,
                        input_resolution=input_resolution,
                        maximum_output_dimension=maximum_dimension,
                        input_texture_texels=input_texture_texels,
                        source_texture=source_texture,
                        sae_samples=args.sae_samples,
                        quality_render_size=args.quality_render_size,
                        gutter=gutter,
                        implementation_fingerprints=implementation_fingerprints,
                        tile_size_px=tile_size,
                        maximum_texels_override=int(budget["maximum_search_texels"]),
                        minimum_occupancy_override=0.0,
                        quality_targets_override={
                            key: float(source[key]) for key in QUALITY_GUARD_KEYS
                        },
                        maximum_carved_pieces=args.maximum_carved_pieces,
                        maximum_orders_override=effective_maximum_orders,
                        placement_beam_width=args.placement_beam_width,
                        placement_branching=args.placement_branching,
                        maximum_provisional_candidates=args.maximum_provisional_candidates,
                    )
                )
            for candidate in generated:
                candidate["standalone_no_external_oracle"] = True
                candidate["standalone_layout_refinement"] = True
                candidate["standalone_topology_kind"] = "packing_aware_carving"
                candidate["external_baseline_inputs"] = []
                guard_pass = quality_passes(
                    candidate,
                    target,
                    maximum_l2=maximum_l2,
                    maximum_linf=maximum_linf,
                )
                merge_method(methods, candidate)
                refinement_records.append(
                    {
                        "asset": asset_id,
                        "method_id": str(candidate["id"]),
                        "generator": "packing_aware_carving_candidates",
                        "source_method_id": str(source["id"]),
                        "source_texels": int(source["texture_texels"]),
                        "output_texels": int(candidate["texture_texels"]),
                        **({"source_search_budget": budget} if args.require_texel_improvement else {}),
                        "external_baseline_inputs": [],
                    }
                )
                print(
                    f"{asset.get('label', asset_id)}: {source['texture_texels']} -> "
                    f"{candidate['texture_texels']} texels by carving; "
                    f"full_quality_guard={'pass' if guard_pass else 'fail'} "
                    f"(SAE {candidate['sae_rgb255']:.4f}/"
                    f"{target['sae_rgb255']:.4f}, FLIP "
                    f"{candidate['flip_mean']:.6f}/"
                    f"{target['flip_mean']:.6f})",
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

    experiment["standalone_packing_aware_carving"] = {
        "enabled": True,
        "source_policy": (
            "own-quality-feasible covered-texel/quality frontier sampled by deterministic farthest-point coverage"
            if args.source_policy == "sampling-diverse"
            else
            "intrinsic nondominated metric frontier sampled by deterministic "
            "farthest-point coverage"
            if args.source_policy == "pareto-diverse"
            else "quality-feasible topology-diverse standalone candidates"
        ),
        "density_source_policy": args.source_policy,
        "source_ranking_storage_axis": (
            "round(texture_texels * occupancy)"
            if args.source_policy == "sampling-diverse" else "texture_texels"
        ),
        "source_ranking_note": (
            "Covered texels are a source-selection surrogate only; final selection, storage guards, "
            "and reported output texels remain actual atlas width * height."
        ),
        "maximum_sources_per_asset": args.maximum_sources,
        "maximum_carved_pieces": args.maximum_carved_pieces,
        "maximum_orders": args.maximum_orders,
        "placement_beam_width": args.placement_beam_width,
        "placement_branching": args.placement_branching,
        "maximum_provisional_candidates": args.maximum_provisional_candidates,
        "require_texel_improvement": args.require_texel_improvement,
        "source_search_budgets": source_budget_records,
        "tile_sizes_px": args.tile_size or "resolution-derived four-size frontier",
        "large_chart_hybrid": (
            {
                "minimum_source_charts": args.large_chart_threshold,
                "maximum_sources_per_asset": args.large_chart_maximum_sources,
                "maximum_orders": args.large_chart_maximum_orders,
                "tile_sizes_px": list(dict.fromkeys(args.large_chart_tile_size)),
                "order_policy": "five deterministic seed heuristics before swap variants",
            }
            if large_chart_schedule_enabled
            else {"enabled": False}
        ),
        "storage_guard": (
            "strictly smaller than source and best current own-quality-feasible output; cap=min(source T, incumbent T-1)"
            if args.require_texel_improvement else "strictly smaller than its own standalone source"
        ),
        "quality_guard": "own fixed-budget SAE/FLIP plus frozen stretch limits",
        "quarter_turns": True,
        "external_baseline_inputs": [],
    }
    experiment.setdefault("standalone_layout_refinements", []).extend(
        refinement_records
    )
    temporary = compact_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(compact, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, compact_path)


if __name__ == "__main__":
    main()
