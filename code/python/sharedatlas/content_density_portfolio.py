"""Joint chart-density allocation using verified standalone local-error caches."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

from sharedatlas.content_adaptive_density import ChartDensityOption, choice_signature, initial_assignments


VERSION = "content-density-v3"
CACHE_VERSION = "content-density-v2"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_local_cache(
    directory: Path, *, asset_id: str, source_uv_sha256: str, mesh_sha256: str,
    source_texture_sha256: str | None, evaluation: dict[str, Any], quality_bounds: dict[str, float],
    implementation_paths: dict[str, Path],
) -> tuple[dict[str, Any], list[list[int]], list[list[ChartDensityOption]], dict[str, str]]:
    """Accept only completed v2 caches matching input, protocol, and code.

    The historical v2 manifest did not hash local_options.json. Its bytes are
    therefore pinned as a new immutable v3 input, not retroactively certified.
    The original v2 files are never rewritten.
    """
    paths = {name: directory / filename for name, filename in (
        ("configuration", "configuration.json"), ("manifest", "search_manifest.json"),
        ("local_options", "local_options.json"),
    )}
    documents = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in paths.items()}
    config, manifest, local = documents["configuration"], documents["manifest"], documents["local_options"]
    hashes = {name: file_sha256(path) for name, path in paths.items()}
    if config.get("version") != CACHE_VERSION or manifest.get("completed") is not True:
        raise ValueError("local cache must be a completed content-density-v2 search")
    if manifest.get("configuration_sha256") != hashes["configuration"]:
        raise ValueError("local cache configuration hash mismatch")
    if config.get("external_baseline_inputs") or config.get("asset") != asset_id:
        raise ValueError("local cache asset/provenance mismatch")
    if config.get("source_uv_sha256") != source_uv_sha256:
        raise ValueError("local cache source UV hash mismatch")
    inputs = config.get("input_hashes", {})
    if inputs.get("mesh") != mesh_sha256 or inputs.get("source_texture") != source_texture_sha256:
        raise ValueError("local cache mesh/source texture hash mismatch")
    if config.get("evaluation") != evaluation:
        raise ValueError("local cache evaluation configuration mismatch")
    if config.get("quality_bounds") != quality_bounds:
        raise ValueError("local cache frozen own-anchor quality bounds mismatch")
    for name, path in implementation_paths.items():
        if config.get("implementation_hashes", {}).get(name) != file_sha256(path):
            raise ValueError(f"local cache implementation hash mismatch: {name}")
    groups = local.get("chart_groups", [])
    flat = [face for group in groups for face in group]
    if not groups or sorted(flat) != list(range(len(flat))):
        raise ValueError("cached chart groups must partition contiguous face IDs")
    option_rows = local.get("options", [])
    if len(option_rows) != len(groups):
        raise ValueError("local cache options do not match chart groups")
    options = [[ChartDensityOption(**item) for item in row] for row in option_rows]
    phase_steps = int(config.get("phase_steps", 0))
    declared_scales = config.get("relative_scales", [])
    if phase_steps <= 0:
        raise ValueError("invalid cached phase grid")
    for chart_options in options:
        if not chart_options:
            raise ValueError("cached chart has no density options")
        samples = {(item.surface_samples, item.render_samples) for item in chart_options}
        if len(samples) != 1:
            raise ValueError("cached option sample counts differ within a chart")
        for item in chart_options:
            if (item.factor not in declared_scales or not math.isfinite(item.factor) or not 0 < item.factor <= 1
                    or item.surface_samples < 0 or item.render_samples < 0 or item.footprint_texels <= 0
                    or not math.isfinite(item.surface_squared_error) or item.surface_squared_error < 0
                    or not math.isfinite(item.render_squared_error) or item.render_squared_error < 0):
                raise ValueError("invalid cached density/error option")
            for phase in (item.phase_x, item.phase_y):
                if not math.isfinite(phase) or not 0 <= phase < 1 or abs(phase * phase_steps - round(phase * phase_steps)) > 1e-10:
                    raise ValueError("cached phase is outside its declared grid")
    if sum(row[0].surface_samples for row in options) != int(evaluation["sae_samples"]):
        raise ValueError("cached surface sample count differs from the SAE protocol")
    initial_assignments(options)  # Requires an unchanged own-anchor option in every chart.
    return config, groups, options, hashes


def allocation_token(choices: list[ChartDensityOption]) -> str:
    return hashlib.sha256(json.dumps(choice_signature(choices)).encode()).hexdigest()[:16]


def lagrangian_portfolio(
    options: list[list[ChartDensityOption]], *, maximum_sae_rgb255: float,
    lambdas: Iterable[float], mus: Iterable[float],
) -> tuple[list[tuple[dict[str, Any], list[ChartDensityOption]]], list[dict[str, Any]]]:
    """Enumerate joint allocations; SAE is a prediction, FLIP is never inferred.

    Every chart independently chooses an option for a normalized rate/error
    objective. The resulting joint states can exchange surface-error budget
    among charts, unlike independent per-chart non-regression constraints.
    """
    lambda_values, mu_values = list(lambdas), list(mus)
    if not lambda_values or not mu_values or any(not math.isfinite(x) or x < 0 for x in [*lambda_values, *mu_values]):
        raise ValueError("Lagrangian weights must be finite, nonnegative, and nonempty")
    if not math.isfinite(maximum_sae_rgb255) or maximum_sae_rgb255 < 0:
        raise ValueError("SAE bound must be finite and nonnegative")
    original = dict(initial_assignments(options))["all1_original_phase"]
    sample_count = sum(item.surface_samples for item in original)
    if sample_count <= 0:
        raise ValueError("joint allocation requires surface samples")
    own_area = sum(item.footprint_texels for item in original)
    surface_budget = sample_count * (maximum_sae_rgb255 / 255.0)**2
    surface_normalizer = max(surface_budget, 1e-30)
    own_render_error = sum(item.render_squared_error for item in original)
    render_normalizer = max(own_render_error, 1e-30)
    unique = {}
    audit = []
    for lam in lambda_values:
        for mu in mu_values:
            chosen = [min(chart, key=lambda item: (
                item.footprint_texels / own_area
                + lam * item.surface_squared_error / surface_normalizer
                + mu * item.render_squared_error / render_normalizer,
                item.surface_squared_error, item.render_squared_error,
                item.footprint_texels, -item.factor, item.phase_x, item.phase_y,
            )) for chart in options]
            sse = sum(item.surface_squared_error for item in chosen)
            footprint = sum(item.footprint_texels for item in chosen)
            render_error = sum(item.render_squared_error for item in chosen)
            token = allocation_token(chosen)
            prediction_passes = sse <= surface_budget + 1e-15
            record = {
                "allocation_token": token, "lambda": lam, "mu": mu,
                "predicted_padded_footprint": footprint,
                "predicted_surface_squared_error": sse,
                "predicted_sae_rgb255": 255 * math.sqrt(sse / sample_count),
                "render_squared_error_for_ranking_only": render_error,
                "predicted_sae_passes": prediction_passes,
                "chart_factors": [item.factor for item in chosen],
                "chart_phases_px": [[item.phase_x, item.phase_y] for item in chosen],
                "normalizers": {"own_anchor_padded_footprint": own_area,
                                "own_anchor_surface_squared_error_budget": surface_budget,
                                "own_anchor_render_squared_error": own_render_error},
                "status": "duplicate_allocation" if token in unique else (
                    "eligible_for_full_certification" if prediction_passes else "predicted_SAE_rejected"),
            }
            audit.append(record)
            if token not in unique:
                unique[token] = (record, chosen)
    eligible = [(record, choices) for record, choices in unique.values() if record["predicted_sae_passes"]]
    eligible.sort(key=lambda pair: (
        pair[0]["predicted_padded_footprint"], pair[0]["predicted_surface_squared_error"],
        pair[0]["render_squared_error_for_ranking_only"], pair[0]["allocation_token"],
    ))
    return eligible, audit
