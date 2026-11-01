"""Baseline-free, validity-aware chart-phase refinement for Complex-10."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np

from sharedatlas.chart_phase_refinement import (
    CHART_PHASE_SEMANTICS_VERSION,
    apply_chart_phases_document,
    chart_local_phase_portfolio_documents,
)
from sharedatlas.packing_aware_carving import _chart_face_groups
from sharedatlas.paper_surface_metrics import (
    prepare_surface_reference,
    probe_surface_quality_metrics,
)
from sharedatlas.run_sota_dataset import (
    FLIP_EQUIVALENCE_TOLERANCE,
    SANDER_REPORTING_EQUALITY_TOLERANCE,
    density_repair_source_token,
    load_json,
    sha256,
)


SAE_TOLERANCE = 1e-6


def successful(method: dict[str, Any]) -> bool:
    return (
        method.get("status") == "ok"
        and method.get("standalone_no_external_oracle") is True
    )


def topology_kind(method: dict[str, Any]) -> str:
    """Return the declared topology, with inference for pre-fix result files."""
    declared = method.get("standalone_topology_kind")
    if declared:
        return str(declared)
    method_id = str(method.get("id", ""))
    if "_reuse_" in method_id:
        return "reuse"
    stored = int(method.get("stored_charts", 0) or 0)
    physical = int(method.get("physical_charts", stored) or stored)
    return "reuse" if stored < physical else "unique"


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


def select_phase_sources(
    sources: list[tuple[dict[str, Any], Path]],
    *,
    target_sae: float,
    target_flip: float,
    maximum_sources: int,
    source_policy: str = "quality-nearest",
) -> list[tuple[dict[str, Any], Path]]:
    """Select intrinsic phase proposals, without changing their final guards.

    The historical policy retains quality-nearest sources and topology
    diversity. The optional policy additionally covers the storage/quality-gap
    frontier in log-density and log-texel space, so several similar high-density
    sources cannot consume all slots before a nearby lower-density proposal is
    repaired. Distances are normalized over this input's eligible sources; no
    asset names, external results, or absolute density levels are used.
    """
    if maximum_sources <= 0:
        raise ValueError("maximum_sources must be positive")
    if source_policy not in {"quality-nearest", "density-diverse"}:
        raise ValueError("unknown phase source policy")

    def gap(item: tuple[dict[str, Any], Path]) -> float:
        method = item[0]
        return (
            max(0.0, float(method["sae_rgb255"]) - target_sae)
            / max(target_sae, 1e-9)
            + max(0.0, float(method["flip_mean"]) - target_flip)
            / max(target_flip, 1e-9)
        )

    def quality_key(item: tuple[dict[str, Any], Path]) -> tuple[float, int, str]:
        return gap(item), int(item[0]["texture_texels"]), str(item[0]["id"])

    ordered = sorted(sources, key=quality_key)
    selected: list[tuple[dict[str, Any], Path]] = []
    selected_ids: set[str] = set()
    # Preserve the historical per-topology seed rule in both policies.
    for topology in sorted({topology_kind(item[0]) for item in ordered}):
        seed = next(item for item in ordered if topology_kind(item[0]) == topology)
        selected.append(seed)
        selected_ids.add(str(seed[0]["id"]))
        if len(selected) >= maximum_sources:
            return selected
    if source_policy == "quality-nearest":
        for item in ordered:
            if str(item[0]["id"]) not in selected_ids:
                selected.append(item)
                selected_ids.add(str(item[0]["id"]))
                if len(selected) >= maximum_sources:
                    break
        return selected
    if not ordered:
        return []

    def dominates(left: tuple[dict[str, Any], Path], right: tuple[dict[str, Any], Path]) -> bool:
        if topology_kind(left[0]) != topology_kind(right[0]):
            return False
        left_values = (int(left[0]["texture_texels"]), gap(left))
        right_values = (int(right[0]["texture_texels"]), gap(right))
        return all(a <= b for a, b in zip(left_values, right_values)) and any(
            a < b for a, b in zip(left_values, right_values)
        )

    frontier = [
        item for item in ordered
        if not any(dominates(other, item) for other in ordered)
    ]
    # If legacy records lack realized density, diversity remains well-defined
    # using texel count alone; do not mix declared scale floors with texel units.
    density_available = all(
        isinstance(item[0].get("maximum_chart_texel_scale"), (int, float))
        and math.isfinite(float(item[0]["maximum_chart_texel_scale"]))
        and float(item[0]["maximum_chart_texel_scale"]) > 0
        for item in ordered
    )
    raw_features = {
        str(item[0]["id"]): (
            math.log(max(1, int(item[0]["texture_texels"]))),
            *(
                (math.log(float(item[0]["maximum_chart_texel_scale"])),)
                if density_available else ()
            ),
        )
        for item in ordered
    }
    feature_count = 2 if density_available else 1
    lows = [min(point[axis] for point in raw_features.values()) for axis in range(feature_count)]
    spans = [
        max(point[axis] for point in raw_features.values()) - lows[axis]
        for axis in range(feature_count)
    ]
    features = {
        method_id: tuple(
            (point[axis] - lows[axis]) / spans[axis] if spans[axis] > 1e-12 else 0.0
            for axis in range(feature_count)
        )
        for method_id, point in raw_features.items()
    }

    def diverse_key(item: tuple[dict[str, Any], Path]) -> tuple[float, float, int, str]:
        point = features[str(item[0]["id"])]
        distance = min(
            sum((a - b) ** 2 for a, b in zip(point, features[str(seed[0]["id"])]))
            for seed in selected
        )
        # Among equally distant proposals, prefer the smaller quality deficit;
        # the strict SAE/FLIP certificate remains unchanged after refinement.
        priority = distance / (1.0 + gap(item))
        return -priority, *quality_key(item)

    while len(selected) < maximum_sources:
        remaining = [item for item in frontier if str(item[0]["id"]) not in selected_ids]
        if not remaining:
            remaining = [item for item in ordered if str(item[0]["id"]) not in selected_ids]
        if not remaining:
            break
        chosen = min(remaining, key=diverse_key)
        selected.append(chosen)
        selected_ids.add(str(chosen[0]["id"]))
    return selected


def validate_document(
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


def phase_texel_limit(
    *, source_texels: int, incumbent_texels: int, maximum_source_texel_ratio: float,
    quality_target: str, retain_quality_feasible_intermediates: bool,
) -> int:
    """Bound proposals separately from strict final-output improvement."""
    if quality_target == "source":
        return math.ceil(source_texels * maximum_source_texel_ratio)
    if retain_quality_feasible_intermediates:
        return math.ceil(incumbent_texels * maximum_source_texel_ratio)
    return incumbent_texels - 1


def phase_candidate_id(
    source_id: str, weight: float, checkpoint: str, *, phase_steps: int,
    source_uv_sha256: str | None = None,
) -> str:
    """Separate lattice-preserving outputs from historical recentering caches."""
    token = density_repair_source_token(source_id)
    weight_token = str(weight).replace(".", "d")
    candidate_id = f"sharedatlas_standalone_chart_phase_{token}_w{weight_token}_{checkpoint}"
    if source_uv_sha256 is not None:
        candidate_id += f"_p{phase_steps}_{source_uv_sha256[:8]}"
    return f"{candidate_id}_{CHART_PHASE_SEMANTICS_VERSION}"


def phase_trace_record(
    candidate_id: str, source_id: str, texels: int, *, status: str,
    sae: float | None = None, flip: float | None = None,
    rejection_reasons: list[str] | None = None,
) -> dict[str, Any]:
    """Record measured probe values without serializing NaN/Infinity as JSON."""
    return {
        "candidate_id": candidate_id, "source_method_id": source_id,
        "texture_texels": texels, "status": status,
        "sae_rgb255": sae if sae is not None and math.isfinite(sae) else None,
        "flip_mean": flip if flip is not None and math.isfinite(flip) else None,
        "rejection_reasons": rejection_reasons or [],
        "stage": "pre_registration_probe",
    }


def direct_source_uv(asset_directory: Path, method: dict[str, Any]) -> Path:
    method_id = str(method.get("id", ""))
    if not method_id or Path(method_id).name != method_id:
        raise ValueError("phase source ID must be a single directory name")
    direct = (asset_directory / method_id / "uv.json").resolve()
    if not direct.is_relative_to(asset_directory.resolve()):
        raise ValueError("phase source UV escapes the current asset directory")
    return direct


def resolve_source_uv(asset_directory: Path, method: dict[str, Any]) -> Path | None:
    """Read a direct or inherited UV, rejecting conflicting artifact identities."""
    direct = direct_source_uv(asset_directory, method)
    provenance = method.get("provenance")
    inherited = Path(str(provenance)).resolve().parent / "uv.json" if provenance else None
    direct_exists = direct.is_file()
    inherited_exists = inherited is not None and inherited.is_file()
    if direct_exists and inherited_exists and sha256(direct) != sha256(inherited):
        raise RuntimeError(f"source UV SHA mismatch between direct and inherited artifacts: {method['id']}")
    if direct_exists:
        return direct
    return inherited if inherited_exists else None


def materialize_selected_source_uv(
    asset_directory: Path, method: dict[str, Any], source_uv: Path,
) -> Path:
    """Copy only a selected UV, without rewriting inherited data or provenance."""
    direct = direct_source_uv(asset_directory, method)
    resolved = resolve_source_uv(asset_directory, method)
    if resolved is None or sha256(resolved) != sha256(source_uv):
        raise RuntimeError(f"selected source UV changed before materialization: {method['id']}")
    if not direct.is_file():
        direct.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_uv, direct)
    if sha256(direct) != sha256(source_uv):
        raise RuntimeError(f"materialized source UV SHA mismatch: {method['id']}")
    return direct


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
        default=repository / "data" / "external" / "partobjaverse_tiny" / "prepared",
    )
    parser.add_argument("--phase-steps", type=int, default=4)
    parser.add_argument("--render-weight", type=float, action="append", default=[])
    parser.add_argument("--maximum-sources", type=int, default=2)
    parser.add_argument(
        "--source-policy",
        choices=("quality-nearest", "density-diverse"),
        default="quality-nearest",
        help="Select quality-nearest sources or diversify intrinsic density/texel proposals.",
    )
    parser.add_argument(
        "--maximum-source-texel-ratio",
        type=float,
        default=1.25,
        help=(
            "Admit a near-incumbent source up to this texel multiple when "
            "phase compaction could still make its output smaller."
        ),
    )
    parser.add_argument("--maximum-charts", type=int, default=1024)
    parser.add_argument(
        "--retain-quality-feasible-intermediates", action="store_true",
        help=("Retain the best own-anchor-feasible phase state per source for later "
              "carving, even when it does not yet improve the incumbent texel count."),
    )
    parser.add_argument("--maximum-phase-charts", type=int, default=128)
    parser.add_argument("--sae-samples", type=int, default=200_000)
    parser.add_argument("--quality-render-size", type=int, default=512)
    parser.add_argument(
        "--outer-padding-px",
        type=float,
        default=None,
        help=(
            "Outer atlas border used during phase recropping. Defaults to "
            "gutter+1; the exact gutter is useful for fixed-budget anchors "
            "and remains independently validated."
        ),
    )
    parser.add_argument("--only-asset", action="append", default=[])
    parser.add_argument("--only-source-id", action="append", default=[])
    parser.add_argument(
        "--quality-target",
        choices=("own-fixed", "source"),
        default="own-fixed",
        help=(
            "Guard phase candidates against the frozen own-quality anchor or "
            "against each intrinsic Pareto source itself."
        ),
    )
    args = parser.parse_args()
    if args.retain_quality_feasible_intermediates and args.quality_target != "own-fixed":
        parser.error("retained intermediates require the frozen own-fixed quality target")
    if (
        args.phase_steps <= 0
        or args.maximum_sources <= 0
        or args.maximum_source_texel_ratio < 1.0
    ):
        parser.error("phase steps and source count must be positive")
    weights = args.render_weight or [0.0, 4.0, 16.0]
    if any(weight < 0.0 for weight in weights):
        parser.error("render weights cannot be negative")

    fixed_path = args.fixed.resolve()
    compact_path = args.compact.resolve()
    executable = args.executable.resolve()
    fixed = load_json(fixed_path)
    compact = load_json(compact_path)
    experiment = compact.get("experiment", {})
    if experiment.get("standalone_no_external_oracles") is not True:
        parser.error("compact result is not standalone")
    maximum_l2 = float(experiment.get("max_paper_l2", 1.55))
    maximum_linf = float(experiment.get("max_paper_linf", 3.0))
    gutter = int(experiment.get("gutter_px", 4))
    outer_padding = (
        float(gutter + 1)
        if args.outer_padding_px is None
        else float(args.outer_padding_px)
    )
    if outer_padding < gutter:
        parser.error("--outer-padding-px cannot be smaller than the gutter")
    fixed_assets = {asset["id"]: asset for asset in fixed.get("assets", [])}
    requested = set(args.only_asset)
    environment = dict(os.environ)
    python_root = str((repository / "python").resolve())
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in (python_root, environment.get("PYTHONPATH", "")) if value
    )

    for asset in compact.get("assets", []):
        asset_id = str(asset["id"])
        if requested and asset_id not in requested:
            continue
        fixed_asset = fixed_assets.get(asset_id)
        target = fixed_target(fixed_asset) if fixed_asset is not None else None
        if target is None:
            print(f"{asset_id}: skip chart-phase: no successful own fixed anchor", flush=True)
            continue
        protected = [
            method
            for method in asset.get("methods", [])
            if quality_passes(
                method,
                target,
                maximum_l2=maximum_l2,
                maximum_linf=maximum_linf,
            )
        ]
        if not protected and args.quality_target == "own-fixed":
            print(f"{asset_id}: skip chart-phase: no compact candidate passes the own-fixed guard", flush=True)
            continue
        stretch_feasible = [
            method
            for method in asset.get("methods", [])
            if successful(method)
            and float(method.get("l2_stretch", math.inf))
            <= maximum_l2 + SANDER_REPORTING_EQUALITY_TOLERANCE
            and float(method.get("linf_stretch", math.inf))
            <= maximum_linf + SANDER_REPORTING_EQUALITY_TOLERANCE
        ]
        if not stretch_feasible:
            print(f"{asset_id}: skip chart-phase: no stretch-feasible standalone candidates", flush=True)
            continue
        incumbent_pool = (
            protected
            if args.quality_target == "own-fixed"
            else [
                method
                for method in stretch_feasible
                if method.get("standalone_layout_refinement") is not True
            ]
        )
        if not incumbent_pool:
            print(f"{asset_id}: skip chart-phase: no eligible incumbent candidates", flush=True)
            continue
        incumbent_texels = min(
            int(method["texture_texels"]) for method in incumbent_pool
        )
        target_sae = float(target["sae_rgb255"])
        target_flip = float(target["flip_mean"])
        asset_directory = compact_path.parent / "assets" / asset_id
        sources: list[tuple[dict[str, Any], Path]] = []
        seen_uv: set[str] = set()
        eligible_by_metrics = missing_uv = duplicate_uv = 0
        for method in asset.get("methods", []):
            method_id = str(method.get("id", ""))
            sae_gap = float(method.get("sae_rgb255", math.inf)) - target_sae
            flip_gap = float(method.get("flip_mean", math.inf)) - target_flip
            if (
                successful(method)
                and (
                    method.get("standalone_layout_refinement") is not True
                    or method_id in set(args.only_source_id)
                )
                and int(method.get("texture_texels", incumbent_texels))
                <= math.ceil(incumbent_texels * args.maximum_source_texel_ratio)
                and int(method.get("stored_charts", args.maximum_charts + 1))
                <= args.maximum_charts
                and float(method.get("l2_stretch", math.inf))
                <= maximum_l2 + SANDER_REPORTING_EQUALITY_TOLERANCE
                and float(method.get("linf_stretch", math.inf))
                <= maximum_linf + SANDER_REPORTING_EQUALITY_TOLERANCE
                and sae_gap <= max(1.5, 0.08 * target_sae)
                and flip_gap <= max(5e-4, 0.15 * target_flip)
            ):
                eligible_by_metrics += 1
                uv = resolve_source_uv(asset_directory, method)
                if uv is None:
                    missing_uv += 1
                    continue
                uv_hash = sha256(uv)
                if uv_hash not in seen_uv:
                    seen_uv.add(uv_hash)
                    sources.append((method, uv))
                else:
                    duplicate_uv += 1
        if args.only_source_id:
            requested_sources = set(args.only_source_id)
            sources = [
                item
                for item in sources
                if str(item[0]["id"]) in requested_sources
            ]
        sources = select_phase_sources(
            sources,
            target_sae=target_sae,
            target_flip=target_flip,
            maximum_sources=args.maximum_sources,
            source_policy=args.source_policy,
        )
        if not sources:
            print(
                f"{asset_id}: skip chart-phase: no eligible UV sources "
                f"(metric-eligible={eligible_by_metrics}, missing direct/inherited UV={missing_uv}, "
                f"duplicate UV={duplicate_uv}, requested-source filter={bool(args.only_source_id)})",
                flush=True,
            )
            continue
        sources = [
            (method, materialize_selected_source_uv(asset_directory, method, uv))
            for method, uv in sources
        ]

        mesh = Path(asset["mesh"]).resolve()
        source_texture_value = asset.get("common_input", {}).get("source_texture")
        source_texture = Path(source_texture_value).resolve() if source_texture_value else None
        repeat_candidate = args.prepared_root.resolve() / f"{asset_id}_repeats.json"
        repeat_manifest = repeat_candidate if repeat_candidate.is_file() else None
        reference = prepare_surface_reference(
            mesh,
            repeat_manifest,
            args.sae_samples,
            args.quality_render_size,
            source_texture,
        )
        scratch = asset_directory / "_standalone_chart_phase_search"
        scratch.mkdir(parents=True, exist_ok=True)
        trace_path = scratch / f"phase_search_trace_{CHART_PHASE_SEMANTICS_VERSION}.json"
        search_trace: dict[str, Any] = {
            "schema_version": 1, "semantics_version": CHART_PHASE_SEMANTICS_VERSION,
            "asset": asset_id, "source_selection_policy": args.source_policy,
            "quality_target": args.quality_target, "own_fixed_anchor_id": target["id"],
            "external_baseline_inputs": [], "candidates": [],
        }

        def trace_candidate(record: dict[str, Any]) -> None:
            search_trace["candidates"].append(record)
            trace_path.write_text(json.dumps(search_trace, indent=2, allow_nan=False) + "\n", encoding="utf-8")

        best: tuple[int, float, float, str, Path, str] | None = None
        intermediate_by_source: dict[str, tuple[int, float, float, str, Path, str]] = {}
        source_search_seconds: dict[str, float] = {}
        search_started = time.perf_counter()

        print(
            f"{asset.get('label', asset_id)}: chart-phase sources ({args.source_policy}) "
            + ", ".join(
                f"{source['id']}[{topology_kind(source)}]"
                for source, _ in sources
            ),
            flush=True,
        )
        for source_index, (source, source_uv) in enumerate(sources, start=1):
            source_started = time.perf_counter()
            source_document = load_json(source_uv)
            entries = sorted(source_document["faces"], key=lambda face: int(face["face"]))
            uv_faces = np.asarray([entry["uv"] for entry in entries], dtype=np.float64)
            groups = _chart_face_groups(uv_faces)
            guard_sae = (
                float(source["sae_rgb255"])
                if args.quality_target == "source"
                else target_sae
            )
            guard_flip = (
                float(source["flip_mean"])
                if args.quality_target == "source"
                else target_flip
            )
            portfolio = chart_local_phase_portfolio_documents(
                source_document,
                reference,
                phase_steps=args.phase_steps,
                outer_padding=outer_padding,
                render_weights=tuple(weights),
            )
            for weight, optimized in portfolio.items():
                metadata = optimized["chart_local_phase_refinement"]
                metadata["source_selection_policy"] = args.source_policy
                chosen = [tuple(map(float, phase)) for phase in metadata["chart_phases_px"]]
                improvements = list(map(float, metadata["chart_local_objective_improvements"]))
                ranked = sorted(
                    range(len(groups)),
                    key=lambda chart: (-improvements[chart], chart),
                )
                phases = [(0.0, 0.0) for _ in groups]
                checkpoints: list[tuple[str, dict[str, Any]]] = []
                zero = apply_chart_phases_document(
                    source_document,
                    phases,
                    outer_padding=outer_padding,
                    chart_groups=groups,
                )
                trial_uv = scratch / "trial_uv.json"
                trial_validity = scratch / "trial_validity.json"
                optimized_valid = validate_document(
                    optimized,
                    uv_path=trial_uv,
                    validity_path=trial_validity,
                    executable=executable,
                    mesh=mesh,
                    gutter=gutter,
                    repository=repository,
                )
                if not optimized_valid:
                    trace_candidate(phase_trace_record(
                        phase_candidate_id(str(source["id"]), weight, "all",
                                           phase_steps=args.phase_steps,
                                           source_uv_sha256=(sha256(source_uv) if args.retain_quality_feasible_intermediates else None)),
                        str(source["id"]), int(optimized["atlas_width"]) * int(optimized["atlas_height"]),
                        status="validity_rejected", rejection_reasons=["packed_UV_validity"],
                    ))
                if optimized_valid:
                    checkpoints.append(("all", optimized))
                elif validate_document(
                    zero,
                    uv_path=trial_uv,
                    validity_path=trial_validity,
                    executable=executable,
                    mesh=mesh,
                    gutter=gutter,
                    repository=repository,
                ):
                    checkpoints.append(("k0", zero))
                    accepted = 0
                    checkpoint_counts = {16, 32, 64, args.maximum_phase_charts}
                    for chart in ranked[: args.maximum_phase_charts]:
                        if improvements[chart] <= 0.0 or chosen[chart] == (0.0, 0.0):
                            continue
                        trial_phases = list(phases)
                        trial_phases[chart] = chosen[chart]
                        trial = apply_chart_phases_document(
                            source_document,
                            trial_phases,
                            outer_padding=outer_padding,
                            chart_groups=groups,
                        )
                        if validate_document(
                            trial,
                            uv_path=trial_uv,
                            validity_path=trial_validity,
                            executable=executable,
                            mesh=mesh,
                            gutter=gutter,
                            repository=repository,
                        ):
                            phases = trial_phases
                            accepted += 1
                            if accepted in checkpoint_counts:
                                checkpoints.append((f"k{accepted}", trial))
                    final = apply_chart_phases_document(
                        source_document,
                        phases,
                        outer_padding=outer_padding,
                        chart_groups=groups,
                    )
                    checkpoints.append((f"k{accepted}_final", final))
                if not checkpoints:
                    trace_candidate(phase_trace_record(
                        phase_candidate_id(str(source["id"]), weight, "k0",
                                           phase_steps=args.phase_steps,
                                           source_uv_sha256=(sha256(source_uv) if args.retain_quality_feasible_intermediates else None)),
                        str(source["id"]), int(zero["atlas_width"]) * int(zero["atlas_height"]),
                        status="validity_rejected", rejection_reasons=["zero_phase_packed_UV_validity"],
                    ))

                for checkpoint, document in checkpoints:
                    texels = int(document["atlas_width"]) * int(document["atlas_height"])
                    candidate_id = phase_candidate_id(
                        str(source["id"]), weight, checkpoint,
                        phase_steps=args.phase_steps,
                        source_uv_sha256=(sha256(source_uv) if args.retain_quality_feasible_intermediates else None),
                    )
                    texel_limit = phase_texel_limit(
                        source_texels=int(source["texture_texels"]),
                        incumbent_texels=incumbent_texels,
                        maximum_source_texel_ratio=args.maximum_source_texel_ratio,
                        quality_target=args.quality_target,
                        retain_quality_feasible_intermediates=args.retain_quality_feasible_intermediates,
                    )
                    if texels > texel_limit:
                        trace_candidate(phase_trace_record(
                            candidate_id, str(source["id"]), texels,
                            status="size_rejected", rejection_reasons=["proposal_texel_limit"],
                        ))
                        continue
                    document.setdefault("chart_local_phase_refinement", {}).update({
                        "semantics_version": CHART_PHASE_SEMANTICS_VERSION,
                        "source_selection_policy": args.source_policy,
                        "retained_intermediate_search": args.retain_quality_feasible_intermediates,
                        "source_method_id": str(source["id"]),
                    })
                    candidate_uv = scratch / f"{candidate_id}.json"
                    candidate_uv.write_text(
                        json.dumps(document, indent=2) + "\n", encoding="utf-8"
                    )
                    probe = probe_surface_quality_metrics(
                        reference,
                        candidate_uv,
                        padding=2,
                        pixels_per_degree=67.0,
                        maximum_sae_rgb255=guard_sae + SAE_TOLERANCE,
                    )
                    sae = float(probe["sae_rgb255"])
                    flip = float(probe["flip_mean"])
                    rejections = []
                    if not math.isfinite(sae):
                        rejections.append("SAE_unavailable")
                    elif sae > guard_sae + SAE_TOLERANCE:
                        rejections.append("SAE_above_guard")
                    if not math.isfinite(flip):
                        rejections.append("FLIP_unavailable")
                    elif flip > guard_flip + FLIP_EQUIVALENCE_TOLERANCE:
                        rejections.append("FLIP_above_guard")
                    trace_candidate(phase_trace_record(
                        candidate_id, str(source["id"]), texels, sae=sae, flip=flip,
                        status="probe_rejected" if rejections else "probe_passed",
                        rejection_reasons=rejections,
                    ))
                    if rejections:
                        continue
                    record = (texels, sae, flip, candidate_id, candidate_uv, str(source["id"]))
                    is_intermediate = (
                        args.retain_quality_feasible_intermediates
                        and texels >= incumbent_texels
                    )
                    if is_intermediate:
                        previous = intermediate_by_source.get(str(source["id"]))
                        if previous is None or record[:4] < previous[:4]:
                            intermediate_by_source[str(source["id"])] = record
                    elif best is None or record[:4] < best[:4]:
                        best = record
            source_search_seconds[str(source["id"])] = time.perf_counter() - source_started
            print(
                f"  source {source_index}/{len(sources)} {source['id']}: "
                f"{time.perf_counter() - source_started:.2f}s",
                flush=True,
            )

        registrations = ([best] if best is not None else []) + list(intermediate_by_source.values())
        if not registrations:
            print(f"{asset.get('label', asset_id)}: no chart phase passed", flush=True)
            continue
        for texels, sae, flip, candidate_id, candidate_uv, source_id in registrations:
            is_intermediate = args.retain_quality_feasible_intermediates and texels >= incumbent_texels
            existing_uv = asset_directory / candidate_id / "uv.json"
            if (
                args.retain_quality_feasible_intermediates
                and any(method.get("id") == candidate_id for method in asset.get("methods", []))
                and existing_uv.is_file()
                and sha256(existing_uv) == sha256(candidate_uv)
            ):
                print(f"  {candidate_id}: identical certified candidate already retained", flush=True)
                continue
            print(
                f"{asset.get('label', asset_id)}: {incumbent_texels} -> {texels}, "
                f"SAE {sae:.6f}, FLIP {flip:.8f}"
                + (" (retained for later carving; primary unchanged)" if is_intermediate else ""),
                flush=True,
            )
            command = [
                sys.executable,
                str((repository / "python" / "tools" / "register_standalone_candidate.py").resolve()),
                "--fixed",
                str(fixed_path),
                "--compact",
                str(compact_path),
                "--asset",
                asset_id,
                "--source-method",
                source_id,
                "--candidate-id",
                candidate_id,
                "--candidate-label",
                "SharedAtlas standalone validity-aware chart phase",
                "--candidate-uv",
                str(candidate_uv.resolve()),
                "--generator",
                "standalone_validity_aware_chart_phase",
                "--executable",
                str(executable),
                "--prepared-root",
                str(args.prepared_root.resolve()),
                "--sae-samples",
                str(args.sae_samples),
                "--quality-render-size",
                str(args.quality_render_size),
                "--quality-target",
                args.quality_target,
            ]
            if args.retain_quality_feasible_intermediates:
                command += ["--preserve-fixed-anchor", "--search-seconds", str(source_search_seconds[source_id])]
                if is_intermediate:
                    command += ["--retain-only"]
            subprocess.run(command, cwd=repository, env=environment, check=True)
        print(f"  chart-phase search time {time.perf_counter() - search_started:.2f}s", flush=True)


if __name__ == "__main__":
    main()
