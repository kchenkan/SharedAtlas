"""Select and summarize baseline-free SharedAtlas Complex-10 outputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
from typing import Any


SAE_TOLERANCE = 1e-6
FLIP_TOLERANCE = 5e-7
FORBIDDEN_METHOD_IDS = {
    "chameleon_reference",
    "fastatlas_official_shader_port",
    "xatlas_official",
    "tabi_cpu_port",
    "tabi_inspired_proxy",
}
FORBIDDEN_ORACLE_ARGUMENTS = {
    "quality-ensemble",
    "xatlas",
    "xatlas-common",
    "chameleon-reference",
    "fastatlas-official-shader",
    "chameleon-locked-repack",
    "fastatlas-locked-repack",
    "tabi-cpu-port",
    "tabi-inspired-proxy",
}
TRUSTED_LAYOUT_REFINEMENT_GENERATORS = {
    "standalone_stored_texture_retile",
    "standalone_reconstruction_density",
    "standalone_content_adaptive_density",
    "standalone_validity_aware_chart_phase",
    "standalone_clearance_fine_phase_search",
    "standalone_microchart_shelf_repack",
    "standalone_integer_recrop",
    "standalone_exact_boundary_compaction",
}
METRICS = (
    "l2_stretch",
    "linf_stretch",
    "texture_texel_ratio",
    "texture_texels",
    "sae_rgb255",
    "flip_mean",
    "occupancy",
    "runtime_seconds",
    "peak_memory_mb",
)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_provenance(
    provenance_path: Path,
    *,
    asset_id: str,
    method_id: str,
    visited: set[Path] | None = None,
) -> list[str]:
    """Verify that a result ultimately descends from the integer oracle only."""

    errors: list[str] = []
    resolved = provenance_path.resolve()
    chain = set() if visited is None else set(visited)
    if resolved in chain:
        return [f"{asset_id}: {method_id} has cyclic provenance"]
    chain.add(resolved)
    provenance = load_json(resolved)
    # Inspect the actual stored RGB8 bytes before any early oracle/carving
    # return. A provenance label alone must not certify a replaced texture.
    candidate_uv = Path(str(provenance.get("candidate_uv", resolved.parent / "uv.json")))
    if candidate_uv.is_file():
        artifact = load_json(candidate_uv)
        stored = artifact.get("stored_texture")
        retiling = artifact.get("texture_retiling")
        if stored is not None or (isinstance(retiling, dict) and retiling.get("source_stored_texture") is not None):
            try:
                import numpy as np
                from sharedatlas.stored_texture import load_stored_texture
                if stored is not None and retiling is not None:
                    raise ValueError("top-level stored texture overrides retiling lineage")
                expected_uv_hash = provenance.get("candidate_uv_sha256")
                if expected_uv_hash and sha256(candidate_uv) != expected_uv_hash:
                    raise ValueError("candidate UV hash mismatch")
                if stored is not None:
                    entries = artifact["faces"]
                    load_stored_texture(stored, np.asarray([entry["uv"] for entry in entries]),
                                        artifact["atlas_width"], artifact["atlas_height"],
                                        [entry["face"] for entry in entries])
                    if provenance.get("stored_texture") is not None and provenance["stored_texture"] != stored:
                        raise ValueError("stored texture descriptor differs from provenance")
                else:
                    load_stored_texture(retiling["source_stored_texture"], np.asarray(retiling["source_uv_faces"]),
                                        retiling["source_atlas_width"], retiling["source_atlas_height"],
                                        retiling.get("source_face_ids"))
            except (OSError, ValueError, KeyError, TypeError) as error:
                errors.append(f"{asset_id}: {method_id} stored texture audit failed: {error}")
    if provenance.get("generator") == "standalone_reconstruction_density":
        if not candidate_uv.is_file() or not provenance.get("stored_texture"):
            errors.append(f"{asset_id}: {method_id} reconstruction has no bound output texture")
        source_uv_value = provenance.get("source_uv")
        source_uv_path = Path(str(source_uv_value)) if source_uv_value else None
        if source_uv_path is None or not source_uv_path.is_file() or sha256(source_uv_path) != provenance.get("source_uv_sha256"):
            errors.append(f"{asset_id}: {method_id} reconstruction source UV hash mismatch")
    external_inputs = provenance.get("external_baseline_inputs", [])
    if external_inputs:
        errors.append(f"{asset_id}: {method_id} has external baseline inputs")

    command = provenance.get("command", [])
    command_tokens = {str(token) for token in command}
    forbidden = sorted(command_tokens & FORBIDDEN_ORACLE_ARGUMENTS)
    if forbidden:
        errors.append(
            f"{asset_id}: {method_id} used forbidden oracle token(s) "
            + ", ".join(forbidden)
        )
    if provenance.get("generator") == "standalone_stored_texture_retile":
        try:
            from sharedatlas.stored_texture_retile import validate_retile_replay
            if not candidate_uv.is_file() or sha256(candidate_uv) != provenance.get("candidate_uv_sha256"):
                raise ValueError("replay candidate UV hash mismatch")
            parent_documents = {}
            for name in ("source", "layout_parent", "layout_source"):
                parent = Path(provenance[f"{name}_provenance"]).resolve()
                parent_uv = Path(provenance[f"{name}_uv"]).resolve()
                if (not parent.is_file() or sha256(parent) != provenance.get(f"{name}_provenance_sha256")
                        or not parent_uv.is_file() or sha256(parent_uv) != provenance.get(f"{name}_uv_sha256")
                        or parent_uv != parent.parent / "uv.json"):
                    raise ValueError(f"replay {name} provenance/UV binding mismatch")
                errors.extend(audit_provenance(parent, asset_id=asset_id,
                                               method_id=f"{method_id} {name}", visited=chain))
                parent_documents[name] = load_json(parent_uv)
            if not str(provenance.get("source_method_id", "")).startswith("sharedatlas_standalone_"):
                raise ValueError("replay source is not standalone")
            layout_provenance = load_json(Path(provenance["layout_parent_provenance"]))
            if layout_provenance.get("source_uv_sha256") != provenance["layout_source_uv_sha256"]:
                raise ValueError("replay layout ancestor does not match historical carving input")
            if parent_documents["layout_parent"]["texture_retiling"]["source_stored_texture"] != parent_documents["layout_source"].get("stored_texture"):
                raise ValueError("replay layout stored texture differs from its historical source")
            validate_retile_replay(load_json(candidate_uv), parent_documents["layout_parent"], parent_documents["source"])
            metadata = Path(provenance["candidate_metadata"])
            if sha256(metadata) != provenance.get("candidate_metadata_sha256"):
                raise ValueError("replay generator metadata hash mismatch")
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(f"{asset_id}: {method_id} replay audit failed: {error}")
        return errors
    if "--packing-oracle" in command:
        try:
            oracle = command[command.index("--packing-oracle") + 1]
        except IndexError:
            errors.append(f"{asset_id}: {method_id} has malformed packing oracle")
        else:
            if oracle != "integer":
                errors.append(
                    f"{asset_id}: {method_id} used packing oracle {oracle}"
                )
        return errors

    generator = str(provenance.get("generator", ""))
    if generator == "packing_aware_carving_candidates":
        if not str(provenance.get("source_method_id", "")).startswith(
            "sharedatlas_standalone_"
        ):
            errors.append(f"{asset_id}: carving source is not standalone")
        return errors
    if generator not in TRUSTED_LAYOUT_REFINEMENT_GENERATORS:
        errors.append(f"{asset_id}: {method_id} has no packing oracle")
        return errors

    if not str(provenance.get("source_method_id", "")).startswith(
        "sharedatlas_standalone_"
    ):
        errors.append(f"{asset_id}: {method_id} refinement source is not standalone")
    source_value = provenance.get("source_provenance")
    if not source_value:
        errors.append(f"{asset_id}: {method_id} has no source provenance")
        return errors
    source_path = Path(str(source_value))
    if not source_path.is_file():
        errors.append(f"{asset_id}: {method_id} source provenance is missing")
        return errors
    expected_hash = str(provenance.get("source_provenance_sha256", ""))
    if not expected_hash:
        errors.append(f"{asset_id}: {method_id} source provenance has no hash")
        return errors
    if sha256(source_path) != expected_hash:
        errors.append(f"{asset_id}: {method_id} source provenance hash mismatch")
        return errors
    errors.extend(
        audit_provenance(
            source_path,
            asset_id=asset_id,
            method_id=f"{method_id} source",
            visited=chain,
        )
    )
    return errors


def audit_standalone(document: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    experiment = document.get("experiment", {})
    if experiment.get("standalone_no_external_oracles") is not True:
        errors.append("experiment is not marked standalone")
    for asset in document.get("assets", []):
        for method in asset.get("methods", []):
            method_id = str(method.get("id", ""))
            if method_id in FORBIDDEN_METHOD_IDS:
                errors.append(f"{asset['id']}: external method row {method_id}")
            if method.get("standalone_no_external_oracle") is not True:
                errors.append(f"{asset['id']}: unmarked method row {method_id}")
                continue
            provenance_value = method.get("provenance")
            if not provenance_value or not Path(provenance_value).is_file():
                if method.get("status") == "ok":
                    errors.append(f"{asset['id']}: missing provenance for {method_id}")
                continue
            errors.extend(
                audit_provenance(
                    Path(provenance_value),
                    asset_id=str(asset["id"]),
                    method_id=method_id,
                )
            )
    return errors


def successful_methods(asset: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        method
        for method in asset.get("methods", [])
        if method.get("status") == "ok"
        and method.get("standalone_no_external_oracle") is True
        and all(metric in method and math.isfinite(float(method[metric])) for metric in METRICS)
    ]


def compact_score(method: dict[str, Any]) -> tuple[Any, ...]:
    return (
        int(method["texture_texels"]),
        float(method["linf_stretch"]),
        float(method["l2_stretch"]),
        float(method["sae_rgb255"]),
        float(method["flip_mean"]),
        -float(method["occupancy"]),
        str(method["id"]),
    )


def portfolio_cost(
    *method_sets: list[dict[str, Any]],
) -> tuple[float, float]:
    """Return conservative optimizer compute time and peak memory.

    A standalone result is selected from several generated atlases, so the
    selected candidate's own runtime is not the end-to-end optimizer cost.
    Duplicate materialized anchors share one provenance path and are counted
    once.
    """
    seen: set[str] = set()
    runtime = 0.0
    peak_memory = 0.0
    for methods in method_sets:
        for method in methods:
            if method.get("status") != "ok":
                continue
            provenance = str(method.get("provenance", ""))
            identity = provenance or f"{method.get('id')}:{id(method)}"
            if identity in seen:
                continue
            seen.add(identity)
            runtime += float(method.get("runtime_seconds", 0.0))
            peak_memory = max(peak_memory, float(method.get("peak_memory_mb", 0.0)))
    return runtime, peak_memory


def current_anchor_fallback(
    fixed_asset: dict[str, Any],
    compact_asset: dict[str, Any],
    anchor: dict[str, Any],
    compact_experiment: dict[str, Any],
) -> tuple[dict[str, Any] | None, list[str]]:
    """Reuse the current certified anchor without manufacturing a smaller atlas.

    A compact run may contain a materialized copy of an earlier fixed anchor.
    Reusing the current anchor is safe only for the same input and with its
    actual dimensions and validity certificate. Explicit output/density limits
    still apply; an undeclared source-density cap is not inferred from a
    fixed-budget result that intentionally allowed higher sampling density.
    Stretch and appearance bounds are checked by the normal selector below.
    """
    errors: list[str] = []
    fixed_input = fixed_asset.get("common_input", {})
    compact_input = compact_asset.get("common_input", {})
    identity = "physical_obj_sha256"
    if not fixed_input.get(identity) or not compact_input.get(identity):
        errors.append("input_identity_unverified")
    elif fixed_input[identity] != compact_input[identity]:
        errors.append("input_identity_mismatch")
    if not anchor.get("provenance"):
        errors.append("missing_anchor_provenance")

    dimensions: list[int] = []
    for key in ("atlas_width", "atlas_height", "texture_texels"):
        value = anchor.get(key)
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or float(value) <= 0
            or not float(value).is_integer()
        ):
            errors.append(f"invalid_{key}")
        else:
            dimensions.append(int(value))
    if len(dimensions) == 3:
        width, height, texels = dimensions
        if width * height != texels:
            errors.append("anchor_texels_do_not_match_actual_dimensions")
        maximum_dimension = compact_experiment.get("maximum_output_dimension")
        if maximum_dimension is not None and max(width, height) > int(maximum_dimension):
            errors.append("anchor_exceeds_maximum_output_dimension")
        maximum_texels = compact_experiment.get("maximum_output_texels")
        if maximum_texels is not None and texels > int(maximum_texels):
            errors.append("anchor_exceeds_maximum_output_texels")

    for key in (
        "flip_count",
        "degenerate_3d_count",
        "degenerate_uv_count",
        "geometric_self_overlap_pair_count",
        "inter_chart_overlap_pixels",
        "out_of_bounds_pixels",
    ):
        if anchor.get(key) != 0:
            errors.append(f"anchor_not_certified_{key}")
    gutter = compact_experiment.get("gutter_px")
    if gutter is not None:
        minimum_gutter = anchor.get("minimum_gutter_px")
        if (
            minimum_gutter is None
            or not math.isfinite(float(minimum_gutter))
            or float(minimum_gutter) + 1e-6 < float(gutter)
        ):
            errors.append("anchor_gutter_not_certified")

    # These optional fields are explicit protocol limits, not inferred bounds.
    density_caps: list[float] = []
    if compact_experiment.get("maximum_chart_texel_scale") is not None:
        density_caps.append(float(compact_experiment["maximum_chart_texel_scale"]))
    relative_cap = compact_experiment.get("maximum_texture_scale")
    if compact_experiment.get("allow_upsampling") is False:
        relative_cap = min(1.0, float(relative_cap)) if relative_cap is not None else 1.0
    if relative_cap is not None:
        resolution = compact_experiment.get("input_resolution")
        if resolution is None or float(resolution) <= 0:
            errors.append("source_density_units_unavailable")
        else:
            density_caps.append(float(relative_cap) * float(resolution))
    if density_caps:
        maximum_scale = anchor.get("maximum_chart_texel_scale")
        if maximum_scale is None or not math.isfinite(float(maximum_scale)):
            errors.append("anchor_density_not_certified")
        elif float(maximum_scale) > min(density_caps) + 1e-6:
            errors.append("anchor_exceeds_explicit_density_cap")

    if errors:
        return None, errors
    # Keep the recorded fixed canvas, sampled atlas and quality values intact.
    # In particular, cropped_* diagnostics are not substituted into this copy.
    return {**anchor, "standalone_current_anchor_fallback": True}, []


def selected_rows(
    fixed: dict[str, Any],
    compact: dict[str, Any],
    *,
    maximum_l2: float,
    maximum_linf: float,
) -> list[dict[str, Any]]:
    fixed_assets = {asset["id"]: asset for asset in fixed.get("assets", [])}
    rows: list[dict[str, Any]] = []
    for compact_asset in compact.get("assets", []):
        asset_id = compact_asset["id"]
        fixed_asset = fixed_assets.get(asset_id)
        if fixed_asset is None:
            continue
        anchors = successful_methods(fixed_asset)
        if not anchors:
            rows.append(
                {
                    "asset_id": asset_id,
                    "label": compact_asset.get("label", asset_id),
                    "status": "no_valid_anchor",
                }
            )
            continue
        fixed_anchor_id = fixed_asset.get("primary_sharedatlas_method_id")
        fixed_anchor = next(
            (method for method in anchors if method["id"] == fixed_anchor_id),
            min(anchors, key=lambda method: float(method["linf_stretch"])),
        )
        compact_methods = successful_methods(compact_asset)
        search_runtime, search_peak_memory = portfolio_cost(
            fixed_asset.get("methods", []), compact_asset.get("methods", [])
        )
        fallback, fallback_errors = current_anchor_fallback(
            fixed_asset, compact_asset, fixed_anchor, compact.get("experiment", {})
        )
        if fallback is not None:
            # Prefer the current anchor's metrics over a stale materialization
            # of the same artifact. An older, different anchor remains a normal
            # candidate and must pass the unchanged current quality bounds.
            compact_methods = [
                method
                for method in compact_methods
                if method.get("provenance") != fallback["provenance"]
            ]
            compact_methods.append(fallback)
        # This target is produced by SharedAtlas itself under the frozen
        # 1024x1024 budget.  It replaces the former full-density endpoint as
        # the SAE/FLIP guard and does not read any external packer result.
        quality_anchor = fixed_anchor
        candidates = [
            method
            for method in compact_methods
            if float(method["l2_stretch"]) <= maximum_l2 + 5e-5
            and float(method["linf_stretch"]) <= maximum_linf + 5e-5
        ]
        stretch_selected = min(candidates, key=compact_score) if candidates else None
        protected = [
            method
            for method in candidates
            if float(method["sae_rgb255"])
            <= float(quality_anchor["sae_rgb255"]) + SAE_TOLERANCE
            and float(method["flip_mean"])
            <= float(quality_anchor["flip_mean"]) + FLIP_TOLERANCE
        ]
        if not protected:
            rows.append(
                {
                    "asset_id": asset_id,
                    "label": compact_asset.get("label", asset_id),
                    "status": "no_quality_feasible_candidate",
                    "fixed_anchor_method_id": fixed_anchor["id"],
                    "candidate_count": len(candidates),
                    "current_anchor_fallback_rejection_reasons": fallback_errors,
                }
            )
            continue
        selected = min(protected, key=compact_score)
        source = (
            "quality_bounded_reduction"
            if int(selected["texture_texels"])
            < int(fixed_anchor["texture_texels"])
            else "quality_bounded_nonreduction"
        )
        row: dict[str, Any] = {
            "asset_id": asset_id,
            "label": compact_asset.get("label", asset_id),
            "status": "ok",
            "selected_source": source,
            "selected_method_id": selected["id"],
            "selected_result_origin": (
                "current_fixed_anchor"
                if selected.get("standalone_current_anchor_fallback") is True
                else "compact_candidate"
            ),
            "selected_provenance": selected.get("provenance"),
            "selected_atlas": selected.get("atlas"),
            "anchor_method_id": quality_anchor["id"],
            "quality_target": "own_fixed_1024_result",
            "fixed_anchor_method_id": fixed_anchor["id"],
            "fixed_anchor_hard_feasible": (
                float(fixed_anchor["l2_stretch"]) <= maximum_l2 + 5e-5
                and float(fixed_anchor["linf_stretch"]) <= maximum_linf + 5e-5
            ),
            "candidate_count": len(candidates),
            "protected_candidate_count": len(protected),
            "current_anchor_fallback_available": fallback is not None,
            "current_anchor_fallback_rejection_reasons": fallback_errors,
            "fixed_anchor_maximum_chart_texel_scale": fixed_anchor.get(
                "maximum_chart_texel_scale"
            ),
            "fixed_anchor_nominal_density_ratio": (
                float(fixed_anchor["maximum_chart_texel_scale"])
                / float(compact["experiment"]["input_resolution"])
                if fixed_anchor.get("maximum_chart_texel_scale") is not None
                and float(compact.get("experiment", {}).get("input_resolution", 0)) > 0
                else None
            ),
            "stretch_only_method_id": (
                stretch_selected["id"] if stretch_selected is not None else None
            ),
            "stretch_only_texels": (
                int(stretch_selected["texture_texels"])
                if stretch_selected is not None
                else None
            ),
            "source_obj_sha256": compact_asset.get("common_input", {}).get(
                "source_obj_sha256"
            ),
            "physical_obj_sha256": compact_asset.get("common_input", {}).get(
                "physical_obj_sha256"
            ),
        }
        for metric in METRICS:
            row[metric] = selected[metric]
            row[f"anchor_{metric}"] = quality_anchor[metric]
            row[f"fixed_anchor_{metric}"] = fixed_anchor[metric]
            row[f"stretch_only_{metric}"] = (
                stretch_selected[metric] if stretch_selected is not None else None
            )
        row["selected_candidate_runtime_seconds"] = row["runtime_seconds"]
        row["selected_candidate_peak_memory_mb"] = row["peak_memory_mb"]
        row["runtime_seconds"] = search_runtime
        row["peak_memory_mb"] = search_peak_memory
        row["physical_charts"] = selected.get("physical_charts")
        row["stored_charts"] = selected.get("stored_charts")
        row["texel_reduction_vs_fixed_anchor"] = 1.0 - (
            float(selected["texture_texels"])
            / float(fixed_anchor["texture_texels"])
        )
        rows.append(row)
    return rows


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [row for row in rows if row.get("status") == "ok"]
    result: dict[str, Any] = {
        "n": len(valid),
        "attempted_n": len(rows),
        "no_feasible_output_n": len(rows) - len(valid),
        "current_anchor_fallback_assets": sum(
            row.get("selected_result_origin") == "current_fixed_anchor"
            for row in valid
        ),
        "compact_candidate_assets": sum(
            row["selected_source"] == "quality_bounded_reduction"
            for row in valid
        ),
        "source_density_anchor_assets": sum(
            row["selected_source"] == "quality_bounded_nonreduction"
            for row in valid
        ),
    }
    for metric in METRICS:
        result[metric] = fmean(float(row[metric]) for row in valid) if valid else None
    result["summed_texels"] = sum(int(row["texture_texels"]) for row in valid)
    result["summed_fixed_anchor_texels"] = sum(
        int(row["fixed_anchor_texture_texels"]) for row in valid
    )
    result["texel_reduction_vs_fixed_anchor"] = (
        1.0 - result["summed_texels"] / result["summed_fixed_anchor_texels"]
        if result["summed_fixed_anchor_texels"]
        else None
    )
    # A reduction claim is most directly interpretable when the frozen input
    # atlas already satisfies the declared stretch limits.  Report this
    # principled subset separately; do not remove infeasible-anchor cases from
    # the primary all-valid aggregate.
    anchor_feasible = [
        row for row in valid if row.get("fixed_anchor_hard_feasible") is True
    ]
    result["anchor_feasible_n"] = len(anchor_feasible)
    for metric in METRICS:
        result[f"anchor_feasible_{metric}"] = (
            fmean(float(row[metric]) for row in anchor_feasible)
            if anchor_feasible
            else None
        )
    result["anchor_feasible_summed_texels"] = sum(
        int(row["texture_texels"]) for row in anchor_feasible
    )
    anchor_feasible_fixed_texels = sum(
        int(row["fixed_anchor_texture_texels"]) for row in anchor_feasible
    )
    result["anchor_feasible_texel_reduction_vs_fixed_anchor"] = (
        1.0
        - result["anchor_feasible_summed_texels"]
        / anchor_feasible_fixed_texels
        if anchor_feasible_fixed_texels
        else None
    )
    stretch_valid = [
        row for row in valid if row.get("stretch_only_texture_texels") is not None
    ]
    result["stretch_only_n"] = len(stretch_valid)
    for metric in METRICS:
        result[f"stretch_only_{metric}"] = (
            fmean(float(row[f"stretch_only_{metric}"]) for row in stretch_valid)
            if stretch_valid
            else None
        )
    result["stretch_only_summed_texels"] = sum(
        int(row["stretch_only_texture_texels"]) for row in stretch_valid
    )
    stretch_fixed_texels = sum(
        int(row["fixed_anchor_texture_texels"]) for row in stretch_valid
    )
    result["stretch_only_texel_reduction_vs_fixed_anchor"] = (
        1.0 - result["stretch_only_summed_texels"] / stretch_fixed_texels
        if stretch_fixed_texels
        else None
    )
    return result


def comparison_with_frozen_prior(
    rows: list[dict[str, Any]], prior_path: Path | None
) -> dict[str, Any] | None:
    if prior_path is None or not prior_path.is_file():
        return None
    prior = load_json(prior_path)
    prior_by_asset: dict[str, dict[str, Any]] = {}
    prior_input_by_asset: dict[str, dict[str, Any]] = {}
    for asset in prior.get("assets", []):
        primary = asset.get("primary_sharedatlas_method_id")
        method = next(
            (
                row
                for row in asset.get("methods", [])
                if row.get("id") == primary and row.get("status") == "ok"
            ),
            None,
        )
        if method is not None:
            prior_by_asset[asset["id"]] = method
            prior_input_by_asset[asset["id"]] = asset.get("common_input", {})
    paired = [
        row
        for row in rows
        if row.get("status") == "ok" and row["asset_id"] in prior_by_asset
    ]
    standalone_texels = sum(int(row["texture_texels"]) for row in paired)
    prior_texels = sum(
        int(prior_by_asset[row["asset_id"]]["texture_texels"]) for row in paired
    )
    return {
        "note": (
            "Post-hoc diagnostic only. The frozen prior was loaded after "
            "standalone selection and did not influence any candidate."
        ),
        "n": len(paired),
        "standalone_summed_texels": standalone_texels,
        "prior_summed_texels": prior_texels,
        "standalone_relative_to_prior": (
            standalone_texels / prior_texels if prior_texels else None
        ),
        "texel_wins": sum(
            int(row["texture_texels"])
            < int(prior_by_asset[row["asset_id"]]["texture_texels"])
            for row in paired
        ),
        "texel_ties": sum(
            int(row["texture_texels"])
            == int(prior_by_asset[row["asset_id"]]["texture_texels"])
            for row in paired
        ),
        "texel_losses": sum(
            int(row["texture_texels"])
            > int(prior_by_asset[row["asset_id"]]["texture_texels"])
            for row in paired
        ),
        "source_obj_hash_matches": sum(
            bool(row.get("source_obj_sha256"))
            and row.get("source_obj_sha256")
            == prior_input_by_asset[row["asset_id"]].get("source_obj_sha256")
            for row in paired
        ),
        "physical_obj_hash_matches": sum(
            bool(row.get("physical_obj_sha256"))
            and row.get("physical_obj_sha256")
            == prior_input_by_asset[row["asset_id"]].get("physical_obj_sha256")
            for row in paired
        ),
    }


def write_report(
    output: Path,
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    comparison: dict[str, Any] | None,
    audit_errors: list[str],
    dataset_label: str,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "standalone_results.json").write_text(
        json.dumps(
            {
                "audit_passed": not audit_errors,
                "audit_errors": audit_errors,
                "summary": summary,
                "posthoc_prior_comparison": comparison,
                "assets": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    fields = sorted({key for row in rows for key in row})
    with (output / "standalone_assets.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    def value(key: str, digits: int = 4) -> str:
        item = summary.get(key)
        return "N/A" if item is None else f"{float(item):.{digits}f}"

    def texel_change_sentence(reduction: float) -> str:
        if reduction >= 0.0:
            return f"a **{100.0 * reduction:.2f}% reduction**"
        return f"a **{-100.0 * reduction:.2f}% increase**"

    invalid_rows = [row for row in rows if row.get("status") != "ok"]
    infeasible_anchor_rows = [
        row
        for row in rows
        if row.get("status") == "ok"
        and row.get("fixed_anchor_hard_feasible") is False
    ]
    diagnostics: list[str] = []
    if invalid_rows:
        diagnostics.append(
            "Assets without a feasible output (excluded from metric means): "
            + ", ".join(
                f"{row['label']} ({row['status']})" for row in invalid_rows
            )
            + "."
        )
    for row in infeasible_anchor_rows:
        chart_count = row.get("stored_charts") or row.get("physical_charts")
        chart_note = (
            f", {int(chart_count):,} stored charts" if chart_count is not None else ""
        )
        diagnostics.append(
            f"{row['label']} has an infeasible fixed anchor{chart_note}; satisfying "
            f"the stretch bounds requires {100.0 * float(row['texture_texel_ratio']):.2f}% "
            "of the declared input texture allocation. It remains in the all-valid result."
        )

    protected_row = (
        f"| {dataset_label} | SharedAtlas standalone, own-anchor-quality protected | "
        f"{summary['n']} | {value('l2_stretch')} | {value('linf_stretch')} | "
        f"{100.0 * float(summary['texture_texel_ratio']):.2f}% | "
        f"{float(summary['texture_texels']):.0f} | {value('sae_rgb255')} | "
        f"{value('flip_mean', 6)} | {100.0 * float(summary['occupancy']):.2f}% | "
        f"{value('runtime_seconds', 2)} | {value('peak_memory_mb', 2)} |"
    )
    feasible_anchor_row = (
        f"| {dataset_label} | SharedAtlas standalone, feasible-anchor subset | "
        f"{summary['anchor_feasible_n']} | "
        f"{value('anchor_feasible_l2_stretch')} | "
        f"{value('anchor_feasible_linf_stretch')} | "
        f"{100.0 * float(summary['anchor_feasible_texture_texel_ratio']):.2f}% | "
        f"{float(summary['anchor_feasible_texture_texels']):.0f} | "
        f"{value('anchor_feasible_sae_rgb255')} | "
        f"{value('anchor_feasible_flip_mean', 6)} | "
        f"{100.0 * float(summary['anchor_feasible_occupancy']):.2f}% | "
        f"{value('anchor_feasible_runtime_seconds', 2)} | "
        f"{value('anchor_feasible_peak_memory_mb', 2)} |"
    )
    stretch_row = (
        f"| {dataset_label} | SharedAtlas standalone, stretch-bounded diagnostic | "
        f"{summary['stretch_only_n']} | {value('stretch_only_l2_stretch')} | "
        f"{value('stretch_only_linf_stretch')} | "
        f"{100.0 * float(summary['stretch_only_texture_texel_ratio']):.2f}% | "
        f"{float(summary['stretch_only_texture_texels']):.0f} | "
        f"{value('stretch_only_sae_rgb255')} | "
        f"{value('stretch_only_flip_mean', 6)} | "
        f"{100.0 * float(summary['stretch_only_occupancy']):.2f}% | "
        f"{value('stretch_only_runtime_seconds', 2)} | "
        f"{value('stretch_only_peak_memory_mb', 2)} |"
    )
    lines = [
        f"# {dataset_label} standalone SharedAtlas result",
        "",
        "No Chameleon, FastAtlas, xatlas, or TABI packing result was executed or read during candidate generation or selection.",
        "",
        f"Standalone provenance audit: **{'PASS' if not audit_errors else 'FAIL'}**.",
        "",
        "| Dataset | Method | n | L2 | Linf | Texel ratio | Mean texels | SAE | FLIP | Occupancy | Runtime | Peak MB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        protected_row,
        feasible_anchor_row,
        stretch_row,
        "",
        "Relative to the standalone declared fixed-budget anchors, summed texels show "
        + texel_change_sentence(float(summary["texel_reduction_vs_fixed_anchor"]))
        + ".",
        f"On the {summary['anchor_feasible_n']} assets whose frozen fixed-budget atlas already meets the stretch limits, summed texels show "
        + texel_change_sentence(
            float(summary["anchor_feasible_texel_reduction_vs_fixed_anchor"])
        )
        + ".",
        f"The stretch-only diagnostic reduces summed texels by **{100.0 * float(summary['stretch_only_texel_reduction_vs_fixed_anchor']):.2f}%** before SAE/FLIP protection.",
        f"Assets with a quality-bounded result smaller than their frozen fixed-budget allocation: **{summary['compact_candidate_assets']}/{summary['n']}**; non-reductions: **{summary['source_density_anchor_assets']}**.",
        *diagnostics,
        "",
        "The selection first enforces L2 <= 1.55 and Linf <= 3.0, then requires SAE and FLIP to be no worse than SharedAtlas's own frozen fixed-budget result up to reporting tolerance. It minimizes output texels among the surviving real atlases.",
        "Runtime is the sum of the standalone candidate-generation compute times (deduplicated by provenance); peak memory is the maximum across that portfolio. Metric rendering time is not included.",
    ]
    if comparison is not None:
        if comparison["standalone_relative_to_prior"] is None:
            comparison_sentence = (
                "No valid frozen prior operating point was available on the "
                "standalone-selected asset subset."
            )
        else:
            texel_difference = (
                int(comparison["prior_summed_texels"])
                - int(comparison["standalone_summed_texels"])
            )
            difference_word = "fewer" if texel_difference >= 0 else "more"
            comparison_sentence = (
                f"On {comparison['n']} paired assets, standalone/prior summed texels = "
                f"{comparison['standalone_summed_texels']:,}/{comparison['prior_summed_texels']:,} "
                f"({100.0 * comparison['standalone_relative_to_prior']:.2f}%): "
                f"{abs(texel_difference):,} {difference_word} texels, with "
                f"{comparison['texel_wins']}/{comparison['texel_ties']}/{comparison['texel_losses']} "
                "texel wins/ties/losses."
            )
        lines.extend(
            [
                "",
                "## Post-hoc comparison with the previous conditioned run",
                "",
                comparison["note"],
                "",
                comparison_sentence,
                f"Source OBJ hashes match for {comparison['source_obj_hash_matches']}/{comparison['n']} paired assets; frozen UVAtlas physical-input hashes match for {comparison['physical_obj_hash_matches']}/{comparison['n']}. Therefore this is a development target comparison, not a controlled same-input baseline claim.",
            ]
        )
    if audit_errors:
        lines.extend(["", "## Audit errors", ""])
        lines.extend(f"- {error}" for error in audit_errors)
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-l2", type=float, default=1.55)
    parser.add_argument("--max-linf", type=float, default=3.0)
    parser.add_argument("--prior", type=Path)
    args = parser.parse_args()

    fixed = load_json(args.fixed.resolve())
    compact = load_json(args.compact.resolve())
    errors = audit_standalone(fixed) + audit_standalone(compact)
    rows = selected_rows(
        fixed,
        compact,
        maximum_l2=args.max_l2,
        maximum_linf=args.max_linf,
    )
    summary = aggregate(rows)
    comparison = comparison_with_frozen_prior(rows, args.prior)
    dataset_label = str(
        fixed.get("experiment", {}).get(
            "dataset_name",
            fixed.get("experiment", {}).get("dataset_id", "Dataset"),
        )
    ).replace("|", "/")
    write_report(
        args.output.resolve(),
        rows,
        summary,
        comparison,
        errors,
        dataset_label,
    )
    if errors:
        raise RuntimeError("standalone provenance audit failed")


if __name__ == "__main__":
    main()
