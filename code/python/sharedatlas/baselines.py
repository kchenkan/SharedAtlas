"""Controlled baseline and ablation definitions for M5."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .cli import evaluate
from .dataset import AssetSpec


@dataclass(frozen=True)
class MethodSpec:
    method_id: str
    label: str
    family: str
    requires_repeats: bool = False
    use_repeats_if_available: bool = False
    requires_partuv: bool = False
    options: dict[str, Any] = field(default_factory=dict)
    special: str | None = None


CONTROLLED_METHODS: dict[str, MethodSpec] = {
    "initial_charts_pack": MethodSpec(
        "initial_charts_pack", "InitialCharts + Pack", "controlled"
    ),
    "partuv_pack": MethodSpec(
        "partuv_pack", "PartUV + Pack", "controlled", requires_partuv=True
    ),
    "partuv_exact_share_pack": MethodSpec(
        "partuv_exact_share_pack",
        "PartUV + ExactShare + Pack",
        "controlled",
        use_repeats_if_available=True,
        requires_partuv=True,
    ),
    "greedy_merge_pack": MethodSpec(
        "greedy_merge_pack",
        "GreedyMerge + Pack",
        "controlled",
        options={"local_search": True, "disable_reuse_decisions": True},
    ),
    "exact_share_pack": MethodSpec(
        "exact_share_pack",
        "ExactShare + Pack",
        "controlled",
        use_repeats_if_available=True,
    ),
    "merge_then_share": MethodSpec(
        "merge_then_share",
        "Merge -> Share -> Pack",
        "sequential",
        use_repeats_if_available=True,
        special="merge_then_share",
    ),
    "share_then_synchronized_merge": MethodSpec(
        "share_then_synchronized_merge",
        "Share -> SynchronizedMerge -> Pack",
        "sequential",
        use_repeats_if_available=True,
        options={"pareto_beam": True, "disable_reuse_decisions": True},
    ),
    "synchronized_merge_share_no_feedback": MethodSpec(
        "synchronized_merge_share_no_feedback",
        "SynchronizedMerge + Share (No Packing Feedback)",
        "controlled",
        use_repeats_if_available=True,
        options={
            "pareto_beam": True,
            "disable_packing_feedback": True,
            "disable_final_local": True,
        },
    ),
    "sharedatlas_full": MethodSpec(
        "sharedatlas_full",
        "SharedAtlas Full",
        "ours",
        use_repeats_if_available=True,
        options={"pareto_beam": True},
    ),
}


ABLATION_METHODS: dict[str, MethodSpec] = {
    "ablation_no_reuse": MethodSpec(
        "ablation_no_reuse",
        "Ablation: No Reuse",
        "ablation",
        use_repeats_if_available=True,
        options={
            "pareto_beam": True,
            "start_unshared": True,
            "disable_reuse_decisions": True,
        },
    ),
    "ablation_no_merge": MethodSpec(
        "ablation_no_merge",
        "Ablation: No Synchronized Merge",
        "ablation",
        use_repeats_if_available=True,
        options={"pareto_beam": True, "disable_merge_decisions": True},
    ),
    "ablation_independent_merge": MethodSpec(
        "ablation_independent_merge",
        "Ablation: Independent Merge, No Reuse",
        "ablation",
        options={"local_search": True, "disable_reuse_decisions": True},
    ),
    "ablation_proxy_only": MethodSpec(
        "ablation_proxy_only",
        "Ablation: Proxy-Only Selection",
        "ablation",
        use_repeats_if_available=True,
        options={
            "pareto_beam": True,
            "disable_packing_feedback": True,
            "disable_final_local": True,
        },
    ),
    "ablation_no_pareto": MethodSpec(
        "ablation_no_pareto",
        "Ablation: No Pareto Pruning",
        "ablation",
        use_repeats_if_available=True,
        options={"pareto_beam": True, "disable_pareto_pruning": True},
    ),
    "ablation_greedy_search": MethodSpec(
        "ablation_greedy_search",
        "Ablation: Greedy Search",
        "ablation",
        use_repeats_if_available=True,
        options={"local_search": True},
    ),
    "ablation_fixed_zero_rotation": MethodSpec(
        "ablation_fixed_zero_rotation",
        "Ablation: Fixed Zero-Degree Rotation",
        "ablation",
        use_repeats_if_available=True,
        options={"pareto_beam": True, "disable_packing_rotation": True},
    ),
}


NATIVE_METHOD_COVERAGE = {
    "xatlas_end_to_end": "external executable/integration required",
    "partuv_native": "PartUV output or executable required",
    "texture_defragmentation": "external implementation required",
    "atlas_refinement_2019": "reproducible implementation or author output required",
}


def all_methods() -> dict[str, MethodSpec]:
    return {**CONTROLLED_METHODS, **ABLATION_METHODS}


def _asset_inputs(asset: AssetSpec, method: MethodSpec) -> tuple[Path, Path | None]:
    if method.requires_partuv:
        if asset.partuv_mesh is None:
            raise LookupError("PartUV mesh is not supplied for this asset")
        repeat = asset.partuv_repeat_manifest or asset.repeat_manifest
        return asset.partuv_mesh, repeat
    repeat = (
        asset.repeat_manifest
        if method.requires_repeats or method.use_repeats_if_available
        else None
    )
    return asset.mesh, repeat


def _rewrite_method(output: Path, report: dict[str, Any], label: str) -> dict[str, Any]:
    rewritten = dict(report)
    rewritten["method"] = label
    with output.open("w", encoding="utf-8") as stream:
        json.dump(rewritten, stream, indent=2)
        stream.write("\n")
    return rewritten


def run_controlled_method(
    method: MethodSpec,
    asset: AssetSpec,
    run_directory: Path,
    *,
    executable: Path,
    resolution: int,
    gutter: int,
    max_conformal: float,
    max_area_stretch: float,
    beam_width: int,
    oracle_interval: int,
    final_local_iterations: int,
    local_iterations: int,
    timeout_seconds: float | None,
) -> dict[str, Any]:
    mesh, repeat_manifest = _asset_inputs(asset, method)
    if method.requires_repeats and repeat_manifest is None:
        raise LookupError("Repeat manifest is not supplied for this asset")
    run_directory.mkdir(parents=True, exist_ok=True)
    output = run_directory / "metrics.json"
    common: dict[str, Any] = {
        "executable": executable,
        "resolution": resolution,
        "gutter": gutter,
        "repeat_manifest": repeat_manifest,
        "max_conformal": max_conformal,
        "max_area_stretch": max_area_stretch,
        "beam_width": beam_width,
        "oracle_interval": oracle_interval,
        "final_local_iterations": final_local_iterations,
        "max_search_iterations": local_iterations,
        "timeout_seconds": timeout_seconds,
    }

    if method.special == "merge_then_share":
        stage_directory = run_directory / "merge_stage"
        stage_directory.mkdir(parents=True, exist_ok=True)
        stage_output = stage_directory / "metrics.json"
        stage_log = stage_directory / "beam.json"
        evaluate(
            mesh,
            stage_output,
            **common,
            pareto_beam=True,
            start_unshared=True,
            disable_reuse_decisions=True,
            beam_log=stage_log,
        )
        with stage_log.open("r", encoding="utf-8") as stream:
            selected = json.load(stream)["final_state"]["merged_boundary_orbits"]
        fixed_options = dict(common)
        fixed_options["repeat_manifest"] = repeat_manifest
        if selected:
            report = evaluate(mesh, output, **fixed_options, merge_orbits=selected)
        else:
            report = evaluate(mesh, output, **fixed_options)
        return _rewrite_method(output, report, method.label)

    options = dict(method.options)
    if options.get("pareto_beam"):
        options["beam_log"] = run_directory / "beam.json"
    if options.get("local_search"):
        options["search_log"] = run_directory / "search.json"
    report = evaluate(mesh, output, **common, **options)
    return _rewrite_method(output, report, method.label)
