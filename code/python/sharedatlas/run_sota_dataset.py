"""Run the audited atlas comparison on a configured real-mesh set.

Configs may either request a common UVAtlas unwrap (the legacy development
protocol) or preserve a dataset's source UVs.  Source-UV mode is essential for
paper corpora such as BoxCutter: re-unwrapping those inputs would change the
charts being compared.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


METHODS: list[dict[str, Any]] = [
    {
        "id": "chameleon_reference",
        "label": "Chameleon paper CPU port",
        "classification": "paper_cpu_port",
        "ranking_comparable": True,
        "comparison_scope": "fixed_chart_sota",
        "arguments": ["--packing-oracle", "chameleon-reference", "--packing-starts", "1"],
    },
    {
        "id": "fastatlas_official_shader_port",
        "label": "FastAtlas official-shader CPU port",
        "classification": "official_shader_cpu_port",
        "ranking_comparable": True,
        "comparison_scope": "fixed_chart_sota",
        "arguments": ["--packing-oracle", "fastatlas-official-shader", "--packing-starts", "1"],
    },
    {
        "id": "tabi_cpu_port",
        "label": "TABI independent CPU port (experimental)",
        "classification": "independent_paper_cpu_port",
        "ranking_comparable": False,
        "comparison_scope": "implementation_validation",
        "arguments": [
            "--packing-oracle",
            "tabi-cpu-port",
            "--free-rotation",
            "--packing-starts",
            "1",
        ],
    },
    {
        "id": "tabi_inspired_proxy",
        "label": "TABI-inspired proxy (not TABI)",
        "classification": "incomplete_proxy",
        "ranking_comparable": False,
        "comparison_scope": "diagnostic_only",
        "arguments": ["--packing-oracle", "tabi-inspired-proxy", "--packing-starts", "1"],
    },
    {
        "id": "xatlas_official",
        "label": "xatlas brute, official library",
        "classification": "official_library",
        "ranking_comparable": True,
        "comparison_scope": "fixed_chart_sota",
        # Preserve the official library's default OBB-axis alignment.  The
        # wrapper otherwise sets rotateChartsToAxis=false unless
        # --free-rotation is present, which is not an official xatlas run and
        # can make long, oblique charts spuriously infeasible.
        "arguments": [
            "--packing-oracle",
            "xatlas-common",
            "--free-rotation",
            "--packing-starts",
            "1",
        ],
    },
    {
        "id": "sharedatlas_4start",
        "label": "SharedAtlas 4-start baseline",
        "classification": "ours_baseline",
        "ranking_comparable": True,
        "comparison_scope": "fixed_chart_control",
        "arguments": [
            "--packing-oracle",
            "quality-ensemble",
            "--silhouette-compaction",
            "--packing-starts",
            "4",
        ],
    },
    {
        "id": "sharedatlas_8start",
        "label": "SharedAtlas expanded 8-start",
        "classification": "ours_improved",
        "ranking_comparable": True,
        "comparison_scope": "fixed_chart_control",
        "arguments": [
            "--packing-oracle",
            "quality-ensemble",
            "--silhouette-compaction",
            "--packing-starts",
            "8",
        ],
    },
    {
        "id": "sharedatlas_8start_no_rotation",
        "label": "SharedAtlas expanded 8-start + orientation preservation",
        "classification": "ours_improved",
        "ranking_comparable": False,
        "comparison_scope": "internal_rotation_candidate",
        "quality_guard_candidate": True,
        "arguments": [
            "--packing-oracle",
            "quality-ensemble",
            "--disable-packing-rotation",
            "--silhouette-compaction",
            "--packing-starts",
            "8",
        ],
    },
    {
        "id": "sharedatlas_chameleon_locked_repack",
        "label": "SharedAtlas Chameleon-orientation locked repack",
        "classification": "ours_improved",
        "ranking_comparable": False,
        "comparison_scope": "internal_orientation_candidate",
        "quality_guard_candidate": True,
        "arguments": [
            "--packing-oracle",
            "chameleon-locked-repack",
            "--silhouette-compaction",
            "--packing-starts",
            "8",
        ],
    },
    {
        "id": "sharedatlas_fastatlas_locked_repack",
        "label": "SharedAtlas FastAtlas-orientation locked repack",
        "classification": "ours_improved",
        "ranking_comparable": False,
        "comparison_scope": "internal_orientation_candidate",
        "quality_guard_candidate": True,
        "arguments": [
            "--packing-oracle",
            "fastatlas-locked-repack",
            "--silhouette-compaction",
            "--packing-starts",
            "8",
        ],
    },
    {
        "id": "sharedatlas_8start_free",
        "label": "SharedAtlas expanded 8-start + free rotation",
        "classification": "ours_improved",
        "ranking_comparable": False,
        "comparison_scope": "internal_rotation_candidate",
        "quality_guard_candidate": True,
        "arguments": [
            "--packing-oracle",
            "quality-ensemble",
            "--free-rotation",
            "--silhouette-compaction",
            "--packing-starts",
            "8",
        ],
    },
]


EXECUTED_BASELINE_IDS = (
    "chameleon_reference",
    "fastatlas_official_shader_port",
    "xatlas_official",
)

QUALITY_GUARD_KEYS = (
    "l2_stretch",
    "linf_stretch",
    "sae_rgb255",
    "flip_mean",
)

QUALITY_GUARD_CANDIDATE_IDS = (
    "sharedatlas_8start_adaptive",
    "sharedatlas_selective_reuse_adaptive",
    "sharedatlas_joint_beam_adaptive",
    "sharedatlas_8start",
    "sharedatlas_8start_no_rotation",
    "sharedatlas_chameleon_locked_repack",
    "sharedatlas_fastatlas_locked_repack",
    "sharedatlas_8start_free",
    "sharedatlas_8start_free_adaptive",
    "sharedatlas_quality_guard_uniform",
    "sharedatlas_full_quality_fallback",
)

# The external visual metrics are not available inside the C++ packer.  Probe
# a frozen 1/64 grid to find the quality/storage transition, then inspect that
# interval on a 1/1024 grid. Exact-scale evaluation makes each row one pack
# rather than a redundant rescan of every larger scale.
QUALITY_FRONTIER_COARSE_STEPS = 64
QUALITY_FRONTIER_FINE_STEPS = 1024
AXIS_DENSITY_REPAIR_STEPS = 64
SIMILARITY_MAX_DENSITY_INCREMENT_TEXELS = 64

# Sander values are reported to four decimal places in the paper table. Half a
# unit in the last reported place is an equality tolerance, not a relaxed
# quality bound. SAE and FLIP keep near-machine comparison tolerances below.
SANDER_REPORTING_EQUALITY_TOLERANCE = 5e-5
# Mean FLIP is averaged over two 512x512 views. This sub-pixel numerical
# FLIP is retained at full precision in artifacts and reported to six decimal
# places in comparisons. Half a unit in that last reported place is a tie;
# the metric itself and every rendered input remain unchanged.
FLIP_EQUIVALENCE_TOLERANCE = 5e-7


def standalone_method_definitions(
    protocol: str,
    *,
    has_repeats: bool,
    merge_orbits: str | None = None,
) -> list[dict[str, Any]]:
    """Return SharedAtlas-only candidates for an unconditioned run.

    These candidates deliberately use only the in-tree integer rectangle and
    raster-silhouette packers. In particular, neither candidate generation nor
    orientation selection invokes xatlas, Chameleon, FastAtlas, or TABI.
    """

    common = [
        "--packing-oracle",
        "integer",
        "--silhouette-compaction",
        "--packing-starts",
        "16",
    ]

    def candidate(
        method_id: str,
        label: str,
        *,
        arguments: list[str] | None = None,
        use_repeats: bool = False,
        synchronized_merges: str | None = None,
    ) -> dict[str, Any]:
        method: dict[str, Any] = {
            "id": method_id,
            "label": label,
            "classification": "ours_standalone",
            "ranking_comparable": True,
            "comparison_scope": "standalone_end_to_end_atlas",
            "standalone_no_external_oracle": True,
            "arguments": [*common, *(arguments or [])],
        }
        if use_repeats:
            method["use_repeats"] = True
        if synchronized_merges:
            method["merge_orbits"] = synchronized_merges
        return method

    methods = [
        candidate(
            "sharedatlas_standalone_integer",
            "SharedAtlas standalone integer/silhouette",
        ),
        candidate(
            "sharedatlas_standalone_integer_free",
            "SharedAtlas standalone integer/silhouette + free rotation",
            arguments=["--free-rotation"],
        ),
    ]
    if protocol != "texture-size":
        return methods

    methods.extend(
        [
            candidate(
                "sharedatlas_standalone_source_density",
                "SharedAtlas standalone at original source density",
                arguments=[
                    "--texture-scale",
                    "1.0",
                    "--texture-scale-steps",
                    "1",
                ],
            ),
            candidate(
                "sharedatlas_standalone_source_density_free",
                "SharedAtlas standalone at original density + free rotation",
                arguments=[
                    "--texture-scale",
                    "1.0",
                    "--texture-scale-steps",
                    "1",
                    "--free-rotation",
                ],
            ),
            candidate(
                "sharedatlas_standalone_adaptive",
                "SharedAtlas standalone + adaptive density",
                arguments=["--adaptive-chart-scales"],
            )
        ]
    )
    if has_repeats:
        methods.extend(
            [
                candidate(
                    "sharedatlas_standalone_reuse",
                    "SharedAtlas standalone + exact canonical reuse",
                    use_repeats=True,
                ),
                candidate(
                    "sharedatlas_standalone_reuse_adaptive",
                    "SharedAtlas standalone + exact reuse + adaptive density",
                    arguments=["--adaptive-chart-scales"],
                    use_repeats=True,
                ),
            ]
        )
    if merge_orbits:
        methods.append(
            candidate(
                "sharedatlas_standalone_reuse_merge_adaptive",
                "SharedAtlas standalone + synchronized merge/reuse + adaptive density",
                arguments=["--adaptive-chart-scales"],
                use_repeats=True,
                synchronized_merges=merge_orbits,
            )
        )
    return methods


def standalone_primary_method_id(
    methods: list[dict[str, Any]], protocol: str
) -> str | None:
    """Choose one real standalone output without consulting a baseline."""

    candidates = [
        method
        for method in methods
        if method.get("status") == "ok"
        and method.get("standalone_no_external_oracle") is True
        and all(
            key in method
            for key in (
                "l2_stretch",
                "linf_stretch",
                "sae_rgb255",
                "flip_mean",
                "occupancy",
                "texture_texels",
            )
        )
    ]
    if not candidates:
        return None
    if protocol == "texture-size":
        score = lambda method: (
            int(method["texture_texels"]),
            float(method["linf_stretch"]),
            float(method["l2_stretch"]),
            float(method["sae_rgb255"]),
            float(method["flip_mean"]),
            -float(method["occupancy"]),
            str(method["id"]),
        )
    else:
        score = lambda method: (
            max(1.0, float(method["linf_stretch"])),
            max(1.0, float(method["l2_stretch"])),
            float(method["sae_rgb255"]),
            float(method["flip_mean"]),
            -float(method["occupancy"]),
            str(method["id"]),
        )
    return str(min(candidates, key=score)["id"])


def subpixel_phase_pairs(
    cardinal_steps: tuple[int, ...],
    *,
    denominator: int = 32,
    joint_radius_steps: int = 2,
) -> list[tuple[float, float]]:
    """Return a deterministic sampling-lattice phase neighborhood.

    Cardinal probes preserve the previous wider one-axis search.  The compact
    joint grid covers the missing two-axis interaction near the origin without
    turning phase repair into an unbounded search.  Sorting tries the smallest
    displacement first and the set construction guarantees unique probes.
    """
    if denominator <= 0 or joint_radius_steps < 0:
        raise ValueError("invalid phase-grid parameters")
    if any(step <= 0 for step in cardinal_steps):
        raise ValueError("cardinal phase steps must be positive")
    integer_pairs = {(0, 0)}
    for step in cardinal_steps:
        integer_pairs.update(
            {(-step, 0), (step, 0), (0, -step), (0, step)}
        )
    for step_x in range(-joint_radius_steps, joint_radius_steps + 1):
        for step_y in range(-joint_radius_steps, joint_radius_steps + 1):
            integer_pairs.add((step_x, step_y))
    ordered = sorted(
        integer_pairs,
        key=lambda pair: (
            abs(pair[0]) + abs(pair[1]),
            max(abs(pair[0]), abs(pair[1])),
            pair[0],
            pair[1],
        ),
    )
    return [
        (step_x / denominator, step_y / denominator)
        for step_x, step_y in ordered
    ]


def is_quality_guard_candidate(method: dict[str, Any]) -> bool:
    method_id = str(method.get("id", ""))
    return (
        method_id in QUALITY_GUARD_CANDIDATE_IDS
        or method_id.startswith("sharedatlas_quality_frontier_")
        or method_id.startswith("sharedatlas_axis_density_")
        or method_id.startswith("sharedatlas_similarity_density_")
        or method_id.startswith("sharedatlas_quality_target_xatlas_")
        or method_id.startswith("sharedatlas_packing_aware_carving_")
    )


def axis_scaled_uv_document(
    source_document: dict[str, Any],
    *,
    axis: str,
    density_increment: float,
    base_density: float,
    padding: float,
    phase_x: float = 0.0,
    phase_y: float = 0.0,
) -> dict[str, Any]:
    """Apply a positive, non-shrinking pixel-space axis-density repair.

    The transform is global and has positive determinant.  It therefore
    preserves triangle orientation and injectivity. Because either one axis or
    both axes are expanded, inter-chart distances and gutters cannot decrease.
    The result is recropped with the declared outer padding.
    """
    if axis not in {"x", "y", "xy"}:
        raise ValueError("axis must be x, y, or xy")
    if density_increment < 0.0 or base_density <= 0.0 or padding < 0.0:
        raise ValueError("invalid axis-density transform parameters")
    width = int(source_document["atlas_width"])
    height = int(source_document["atlas_height"])
    scale = 1.0 + density_increment / base_density
    scale_x = scale if axis in {"x", "xy"} else 1.0
    scale_y = scale if axis in {"y", "xy"} else 1.0
    transformed = copy.deepcopy(source_document)
    transformed_faces: list[list[tuple[float, float]]] = []
    points: list[tuple[float, float]] = []
    for face in transformed["faces"]:
        face_points = [
            (float(u) * width * scale_x, float(v) * height * scale_y)
            for u, v in face["uv"]
        ]
        transformed_faces.append(face_points)
        points.extend(face_points)
    if not points:
        raise ValueError("source layout contains no UV coordinates")
    minimum_x = min(point[0] for point in points)
    minimum_y = min(point[1] for point in points)
    maximum_x = max(point[0] for point in points)
    maximum_y = max(point[1] for point in points)
    output_width = max(1, math.ceil(maximum_x - minimum_x + 2.0 * padding))
    output_height = max(1, math.ceil(maximum_y - minimum_y + 2.0 * padding))
    slack_x = output_width - (maximum_x - minimum_x + 2.0 * padding)
    slack_y = output_height - (maximum_y - minimum_y + 2.0 * padding)
    if not -padding - 1e-12 <= phase_x <= padding + slack_x + 1e-12:
        raise ValueError("x phase moves transformed geometry out of bounds")
    if not -padding - 1e-12 <= phase_y <= padding + slack_y + 1e-12:
        raise ValueError("y phase moves transformed geometry out of bounds")
    offset_x = padding + phase_x - minimum_x
    offset_y = padding + phase_y - minimum_y
    for face, face_points in zip(
        transformed["faces"], transformed_faces, strict=True
    ):
        face["uv"] = [
            [
                (point[0] + offset_x) / output_width,
                (point[1] + offset_y) / output_height,
            ]
            for point in face_points
        ]
    transformed["atlas_width"] = output_width
    transformed["atlas_height"] = output_height
    transformed["axis_density_repair"] = {
        "axis": axis,
        "density_increment_texels": density_increment,
        "base_density_texels": base_density,
        "scale_x": scale_x,
        "scale_y": scale_y,
        "outer_padding_px": padding,
        "phase_x_px": phase_x,
        "phase_y_px": phase_y,
        "available_phase_interval_x_px": [-padding, padding + slack_x],
        "available_phase_interval_y_px": [-padding, padding + slack_y],
        "positive_determinant": True,
        "nonshrinking": True,
    }
    return transformed


def similarity_repaired_uv_document(
    source_document: dict[str, Any],
    *,
    angle_degrees: float,
    density_increment: float,
    base_density: float,
    padding: float,
    phase_x: float = 0.0,
    phase_y: float = 0.0,
) -> dict[str, Any]:
    """Apply a non-shrinking global similarity and recrop its padded bounds."""
    if density_increment < 0.0 or base_density <= 0.0 or padding < 0.0:
        raise ValueError("invalid similarity-repair parameters")
    width = int(source_document["atlas_width"])
    height = int(source_document["atlas_height"])
    scale = 1.0 + density_increment / base_density
    angle = math.radians(angle_degrees)
    cosine = math.cos(angle)
    sine = math.sin(angle)
    transformed = copy.deepcopy(source_document)
    transformed_faces: list[list[tuple[float, float]]] = []
    points: list[tuple[float, float]] = []
    for face in transformed["faces"]:
        face_points: list[tuple[float, float]] = []
        for u, v in face["uv"]:
            x = float(u) * width
            y = float(v) * height
            point = (
                scale * (cosine * x - sine * y),
                scale * (sine * x + cosine * y),
            )
            face_points.append(point)
            points.append(point)
        transformed_faces.append(face_points)
    if not points:
        raise ValueError("source layout contains no UV coordinates")
    minimum_x = min(point[0] for point in points)
    minimum_y = min(point[1] for point in points)
    maximum_x = max(point[0] for point in points)
    maximum_y = max(point[1] for point in points)
    output_width = max(1, math.ceil(maximum_x - minimum_x + 2.0 * padding))
    output_height = max(1, math.ceil(maximum_y - minimum_y + 2.0 * padding))
    slack_x = output_width - (maximum_x - minimum_x + 2.0 * padding)
    slack_y = output_height - (maximum_y - minimum_y + 2.0 * padding)
    if not -padding - 1e-12 <= phase_x <= padding + slack_x + 1e-12:
        raise ValueError("x phase moves transformed geometry out of bounds")
    if not -padding - 1e-12 <= phase_y <= padding + slack_y + 1e-12:
        raise ValueError("y phase moves transformed geometry out of bounds")
    offset_x = padding + phase_x - minimum_x
    offset_y = padding + phase_y - minimum_y
    for face, face_points in zip(
        transformed["faces"], transformed_faces, strict=True
    ):
        face["uv"] = [
            [
                (point[0] + offset_x) / output_width,
                (point[1] + offset_y) / output_height,
            ]
            for point in face_points
        ]
    transformed["atlas_width"] = output_width
    transformed["atlas_height"] = output_height
    transformed["similarity_density_repair"] = {
        "angle_degrees": angle_degrees,
        "density_increment_texels": density_increment,
        "base_density_texels": base_density,
        "scale": scale,
        "outer_padding_px": padding,
        "phase_x_px": phase_x,
        "phase_y_px": phase_y,
        "available_phase_interval_x_px": [-padding, padding + slack_x],
        "available_phase_interval_y_px": [-padding, padding + slack_y],
        "positive_determinant": True,
        "nonshrinking": True,
    }
    return transformed


def _quality_value(key: str, value: Any) -> float:
    """Normalize paper quality values before dominance comparisons.

    Sander stretch has ideal value one.  Values just below one indicate
    harmless oversampling and must not turn an otherwise identical unit-scale
    result into a quality loss.
    """
    number = float(value)
    return max(1.0, number) if key in {"l2_stretch", "linf_stretch"} else number


def density_repair_source_token(source_id: str) -> str:
    """Keep staged candidate paths bounded while retaining source identity."""
    if len(source_id) <= 48:
        return source_id
    digest = hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:12]
    return f"{source_id[:32]}_{digest}"


def quality_guard_targets(methods: list[dict[str, Any]]) -> dict[str, float] | None:
    """Return component-wise strongest quality among executable baselines."""
    baselines = [
        method
        for method in methods
        if method.get("id") in EXECUTED_BASELINE_IDS
        and method.get("status") == "ok"
        and all(key in method for key in QUALITY_GUARD_KEYS)
    ]
    if not baselines:
        return None
    return {
        key: min(_quality_value(key, method[key]) for method in baselines)
        for key in QUALITY_GUARD_KEYS
    }


def dominance_guard_checks(
    methods: list[dict[str, Any]], candidate: dict[str, Any]
) -> tuple[bool, bool]:
    """Return (quality_pass, storage_pass) against the baseline envelope."""
    targets = quality_guard_targets(methods)
    baselines = [
        method
        for method in methods
        if method.get("id") in EXECUTED_BASELINE_IDS
        and method.get("status") == "ok"
        and "texture_texels" in method
        and "occupancy" in method
    ]
    if (
        targets is None
        or not baselines
        or candidate.get("status") != "ok"
        or not all(key in candidate for key in QUALITY_GUARD_KEYS)
        or "texture_texels" not in candidate
        or "occupancy" not in candidate
    ):
        return False, False
    tolerances = {
        "l2_stretch": SANDER_REPORTING_EQUALITY_TOLERANCE,
        "linf_stretch": SANDER_REPORTING_EQUALITY_TOLERANCE,
        "sae_rgb255": 1e-6,
        "flip_mean": FLIP_EQUIVALENCE_TOLERANCE,
    }
    quality_pass = all(
        _quality_value(key, candidate[key])
        <= targets[key] + tolerances[key]
        for key in QUALITY_GUARD_KEYS
    )
    storage_pass = (
        int(candidate["texture_texels"])
        <= min(int(method["texture_texels"]) for method in baselines)
        and float(candidate["occupancy"]) + 1e-12
        >= max(float(method["occupancy"]) for method in baselines)
    )
    return quality_pass, storage_pass


def quality_guarded_selection(
    methods: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Select the smallest SharedAtlas candidate that preserves all quality.

    The rule is deterministic and uses only the declared paper metrics.  It is
    intentionally stricter than selecting against a single baseline: a
    candidate must match the component-wise best L2, Linf, SAE, and FLIP from
    all available executable baselines.  Texture size is then minimized, with
    occupancy and the quality metrics used only as tie-breakers.
    """
    targets = quality_guard_targets(methods)
    if targets is None:
        return None
    candidates = [
        method
        for method in methods
        if is_quality_guard_candidate(method)
        and method.get("status") == "ok"
        and all(key in method for key in QUALITY_GUARD_KEYS)
        and "texture_texels" in method
        and "occupancy" in method
    ]
    baseline_rows = [
        method
        for method in methods
        if method.get("id") in EXECUTED_BASELINE_IDS
        and method.get("status") == "ok"
        and "texture_texels" in method
        and "occupancy" in method
    ]
    if not baseline_rows:
        return None
    # The all-unshared source atlas packed by each declared inner oracle is a
    # certified method fallback. Keeping these layouts in the external-quality
    # selector prevents the C++ ensemble's geometry-only tie-break from
    # discarding a visually better constituent. Selecting one is a reported tie
    # to that baseline, never a SharedAtlas gain.
    for baseline in baseline_rows:
        if not all(key in baseline for key in QUALITY_GUARD_KEYS):
            continue
        fallback = copy.deepcopy(baseline)
        fallback["id"] = "sharedatlas_full_quality_fallback_" + str(
            baseline["id"]
        )
        fallback["label"] = (
            "SharedAtlas certified unshared fallback via "
            + str(baseline.get("label", baseline["id"]))
        )
        fallback["classification"] = "ours_fallback"
        fallback["ranking_comparable"] = False
        fallback["comparison_scope"] = "internal_quality_candidate"
        candidates.append(fallback)
    maximum_texels = min(int(method["texture_texels"]) for method in baseline_rows)
    minimum_occupancy = max(float(method["occupancy"]) for method in baseline_rows)
    eligible = [
        candidate
        for candidate in candidates
        if dominance_guard_checks(methods, candidate) == (True, True)
    ]
    if not eligible:
        return {
            "id": "sharedatlas_quality_guarded",
            "label": "SharedAtlas full-metric dominance guard",
            "classification": "ours_improved",
            "ranking_comparable": True,
            "comparison_scope": "fixed_chart_control",
            "status": "failed",
            "quality_guard": {
                "passed": False,
                "targets": targets,
                "maximum_texture_texels": maximum_texels,
                "minimum_occupancy": minimum_occupancy,
                "candidate_ids": [candidate["id"] for candidate in candidates],
                "reason": (
                    "No SharedAtlas candidate satisfies all four quality, "
                    "output-texel, and occupancy guards"
                ),
            },
        }

    def score(candidate: dict[str, Any]) -> tuple[Any, ...]:
        return (
            int(candidate["texture_texels"]),
            -float(candidate["occupancy"]),
            _quality_value("linf_stretch", candidate["linf_stretch"]),
            _quality_value("l2_stretch", candidate["l2_stretch"]),
            float(candidate["sae_rgb255"]),
            float(candidate["flip_mean"]),
            str(candidate["id"]),
        )

    selected = min(eligible, key=score)
    selected_result = copy.deepcopy(selected)
    selected_result.update(
        {
            "id": "sharedatlas_quality_guarded",
            "label": "SharedAtlas full-metric dominance guard",
            "classification": "ours_improved",
            "ranking_comparable": True,
            "comparison_scope": "fixed_chart_control",
            "selected_candidate_id": selected["id"],
            "quality_guard": {
                "passed": True,
                "targets": targets,
                "maximum_texture_texels": maximum_texels,
                "minimum_occupancy": minimum_occupancy,
                "candidate_ids": [candidate["id"] for candidate in candidates],
                "selection_rule": (
                    "minimum output texels subject to component-wise best "
                    "baseline L2, Linf, SAE, and FLIP, no more output texels, "
                    "and no lower occupancy"
                ),
                "texel_dominates_all_baselines": bool(baseline_rows)
                and int(selected["texture_texels"])
                <= min(int(method["texture_texels"]) for method in baseline_rows),
                "occupancy_dominates_all_baselines": bool(baseline_rows)
                and float(selected["occupancy"])
                >= max(float(method["occupancy"]) for method in baseline_rows),
            },
        }
    )
    candidate_runtime = sum(
        float(candidate.get("runtime_seconds", 0.0)) for candidate in candidates
    )
    selected_result["runtime_seconds"] = candidate_runtime
    selected_result["total_time_ms"] = 1000.0 * candidate_runtime
    selected_result["peak_memory_mb"] = max(
        (float(candidate.get("peak_memory_mb", 0.0)) for candidate in candidates),
        default=float(selected.get("peak_memory_mb", 0.0)),
    )
    return selected_result


def fixed_budget_quality_selection(
    methods: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Select a fixed-budget candidate against the full baseline envelope."""
    fallback = next(
        (
            method
            for method in methods
            if method.get("id") == "sharedatlas_8start"
            and method.get("status") == "ok"
        ),
        None,
    )
    if fallback is None:
        return None
    targets = quality_guard_targets(methods)
    baselines = [
        method
        for method in methods
        if method.get("id") in EXECUTED_BASELINE_IDS
        and method.get("status") == "ok"
        and all(key in method for key in QUALITY_GUARD_KEYS)
        and "occupancy" in method
    ]
    if targets is None or not baselines:
        return None
    minimum_occupancy = max(float(method["occupancy"]) for method in baselines)
    candidate_ids = {
        "sharedatlas_8start",
        "sharedatlas_8start_no_rotation",
        "sharedatlas_chameleon_locked_repack",
        "sharedatlas_fastatlas_locked_repack",
        "sharedatlas_8start_free",
        "sharedatlas_selective_reuse",
        "sharedatlas_joint_beam",
    }
    candidates = [
        method
        for method in methods
        if (
            method.get("id") in candidate_ids
            or str(method.get("id", "")).startswith(
                "sharedatlas_fixed_axis_density_"
            )
        )
        and method.get("status") == "ok"
        and all(key in method for key in QUALITY_GUARD_KEYS)
        and "occupancy" in method
        and "texture_texels" in method
    ]
    tolerances = {
        "l2_stretch": SANDER_REPORTING_EQUALITY_TOLERANCE,
        "linf_stretch": SANDER_REPORTING_EQUALITY_TOLERANCE,
        "sae_rgb255": 1e-6,
        "flip_mean": FLIP_EQUIVALENCE_TOLERANCE,
    }
    eligible = [
        candidate
        for candidate in candidates
        if int(candidate["texture_texels"]) == int(fallback["texture_texels"])
        and float(candidate["occupancy"]) + 1e-12
        >= minimum_occupancy
        and all(
            _quality_value(key, candidate[key])
            <= targets[key] + tolerances[key]
            for key in QUALITY_GUARD_KEYS
        )
    ]
    if not eligible:
        return {
            "id": "sharedatlas_fixed_quality_guarded",
            "label": "SharedAtlas fixed-budget full-metric dominance guard",
            "classification": "ours_improved",
            "ranking_comparable": True,
            "comparison_scope": "fixed_chart_control",
            "status": "failed",
            "error": (
                "No SharedAtlas rotation candidate matched the component-wise "
                "executable-baseline quality envelope and occupancy floor"
            ),
            "fixed_quality_guard": {
                "passed": False,
                "quality_targets": targets,
                "minimum_occupancy": minimum_occupancy,
                "candidate_ids": [candidate["id"] for candidate in candidates],
            },
        }

    def score(candidate: dict[str, Any]) -> tuple[Any, ...]:
        return (
            -float(candidate["occupancy"]),
            _quality_value("linf_stretch", candidate["linf_stretch"]),
            _quality_value("l2_stretch", candidate["l2_stretch"]),
            float(candidate["sae_rgb255"]),
            float(candidate["flip_mean"]),
            str(candidate["id"]),
        )

    selected = min(eligible, key=score)
    result = copy.deepcopy(selected)
    result.update(
        {
            "id": "sharedatlas_fixed_quality_guarded",
            "label": "SharedAtlas fixed-budget full-metric dominance guard",
            "classification": "ours_improved",
            "ranking_comparable": True,
            "comparison_scope": selected.get(
                "comparison_scope", "fixed_chart_control"
            ),
            "selected_candidate_id": selected["id"],
            "fixed_quality_guard": {
                "passed": True,
                "fallback_candidate_id": fallback["id"],
                "candidate_ids": [candidate["id"] for candidate in candidates],
                "quality_targets": targets,
                "minimum_occupancy": minimum_occupancy,
                "selection_rule": (
                    "maximum occupancy among orientation-preserving, quarter-"
                    "turn, and free-rotation candidates no worse than the "
                    "component-wise executable-baseline L2, Linf, SAE, FLIP, "
                    "and occupancy envelope"
                ),
            },
        }
    )
    result["runtime_seconds"] = sum(
        float(candidate.get("runtime_seconds", 0.0)) for candidate in candidates
    )
    result["total_time_ms"] = 1000.0 * float(result["runtime_seconds"])
    result["peak_memory_mb"] = max(
        (float(candidate.get("peak_memory_mb", 0.0)) for candidate in candidates),
        default=float(selected.get("peak_memory_mb", 0.0)),
    )
    return result


def reported_storage_metrics(
    protocol: str,
    metric_document: dict[str, Any],
    quality_document: dict[str, Any],
    *,
    input_resolution: int,
    input_texture_texels: int,
) -> dict[str, int | float]:
    """Return paper storage metrics without conflating the two protocols.

    Fixed-budget packing compares methods inside the same declared square
    canvas.  Cropping that canvas after packing is useful as a diagnostic, but
    it changes the budget and therefore cannot be the reported fixed-budget
    result.  Texture-size reduction deliberately reports the cropped output.
    """
    cropped_texture_texels = int(
        quality_document["storage"]["output_texture_texels"]
    )
    cropped_texture_texel_ratio = float(
        quality_document["storage"]["output_to_input_texel_ratio"]
    )
    cropped_occupancy = float(quality_document["storage"]["occupancy"])
    cropped_atlas_width = int(metric_document["atlas_width"])
    cropped_atlas_height = int(metric_document["atlas_height"])
    result: dict[str, int | float] = {
        "cropped_texture_texels": cropped_texture_texels,
        "cropped_texture_texel_ratio": cropped_texture_texel_ratio,
        "cropped_occupancy": cropped_occupancy,
        "cropped_atlas_width": cropped_atlas_width,
        "cropped_atlas_height": cropped_atlas_height,
    }
    if protocol == "paper-max-quality":
        fixed_texels = int(input_resolution) * int(input_resolution)
        result.update(
            {
                "texture_texels": fixed_texels,
                "texture_texel_ratio": fixed_texels
                / float(input_texture_texels),
                "occupancy": float(
                    quality_document["storage"]["unique_covered_pixels"]
                )
                / float(fixed_texels),
                "atlas_width": int(input_resolution),
                "atlas_height": int(input_resolution),
            }
        )
    else:
        result.update(
            {
                "texture_texels": cropped_texture_texels,
                "texture_texel_ratio": cropped_texture_texel_ratio,
                "occupancy": cropped_occupancy,
                "atlas_width": cropped_atlas_width,
                "atlas_height": cropped_atlas_height,
            }
        )
    result["compression_ratio"] = 1.0 - float(result["texture_texel_ratio"])
    return result


def result_provenance_key(document: dict[str, Any]) -> dict[str, Any]:
    """Return the result-producing portion of a provenance record.

    The runner is orchestration code: changing its reporting, cache policy, or
    method registry does not alter an already generated result. Commands and
    every executable/input/metric implementation hash remain part of the key.
    """
    normalized = json.loads(json.dumps(document))
    normalized.pop("implementation_fingerprint_history", None)
    normalized.pop("mixed_implementation_results", None)
    for field in ("implementations", "implementation_fingerprints"):
        implementations = normalized.get(field)
        if isinstance(implementations, dict):
            implementations.pop("run_sota_dataset", None)
            # The standalone refinement driver only enumerates density values
            # and records the final portfolio.  The command, evaluator, metric
            # modules, and binary hashes below fully determine each candidate.
            implementations.pop("standalone_quality_refinement", None)
            # Packing-aware carving is a staged post-process and is never
            # called by method_result. Its own provenance records the module
            # hash, so changing it must not invalidate unrelated baseline or
            # fixed-chart packing artifacts.
            implementations.pop("packing_aware_carving", None)
    return normalized


def experiment_protocol_key(document: dict[str, Any]) -> dict[str, Any]:
    """Strip implementation history while retaining every protocol setting."""
    normalized = json.loads(json.dumps(document))
    normalized.pop("implementation_fingerprints", None)
    normalized.pop("implementation_fingerprint_history", None)
    normalized.pop("mixed_implementation_results", None)
    return normalized


def method_identity(method: dict[str, Any]) -> dict[str, Any]:
    """Fields that make a result's comparison role explicit."""
    result = {
        "id": method["id"],
        "label": method["label"],
        "classification": method["classification"],
        "ranking_comparable": method["ranking_comparable"],
        "comparison_scope": method.get("comparison_scope", "unspecified"),
    }
    if method.get("controlled_baseline_id"):
        result["controlled_baseline_id"] = method["controlled_baseline_id"]
    if method.get("standalone_no_external_oracle"):
        result["standalone_no_external_oracle"] = True
    return result


def primary_sharedatlas_method_id(
    methods: list[dict[str, Any]], protocol: str
) -> str:
    """Choose the paper method from input capabilities, never from outcomes."""
    available = {method["id"] for method in methods}
    priority = (
        (
            "sharedatlas_quality_guarded",
            "sharedatlas_joint_beam_adaptive",
            "sharedatlas_selective_reuse_adaptive",
            "sharedatlas_8start_adaptive",
        )
        if protocol == "texture-size"
        else (
            "sharedatlas_8start",
            "sharedatlas_joint_beam",
            "sharedatlas_selective_reuse",
            "sharedatlas_fixed_quality_guarded",
        )
    )
    for method_id in priority:
        if method_id in available:
            return method_id
    raise ValueError("No primary SharedAtlas method is configured")


def merge_assets_in_config_order(
    configured_assets: list[dict[str, Any]],
    previous_assets: list[dict[str, Any]],
    updated_assets: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge targeted runs without shrinking or reordering the dataset."""
    merged = {asset["id"]: asset for asset in previous_assets}
    merged.update({asset["id"]: asset for asset in updated_assets})
    return [
        merged[asset["id"]]
        for asset in configured_assets
        if asset["id"] in merged
    ]


def implementation_history_for_results(
    output: Path, assets: list[dict[str, Any]]
) -> list[dict[str, str]]:
    """Collect result-producing fingerprints for rows in the dataset only."""
    unique: dict[str, dict[str, str]] = {}
    for asset in assets:
        for method in asset.get("methods", []):
            if method.get("status") not in {"ok", "invalid"}:
                continue
            provenance = Path(
                method.get(
                    "provenance",
                    output
                    / "assets"
                    / asset["id"]
                    / method["id"]
                    / "run_provenance.json",
                )
            )
            if not provenance.is_file():
                continue
            provenance_document = load_json(provenance)
            implementations = provenance_document.get("implementations", {})
            normalized = {
                str(key): str(value)
                for key, value in implementations.items()
                if key != "run_sota_dataset"
            }
            if provenance_document.get("generator") != (
                "packing_aware_carving_candidates"
            ):
                # A global startup fingerprint records every available module,
                # but fixed-chart artifacts never execute the carving module.
                # Do not create a false mixed-build warning when only that
                # optional staged dependency changes.
                normalized.pop("packing_aware_carving", None)
            key = json.dumps(normalized, sort_keys=True)
            unique[key] = normalized
    return [unique[key] for key in sorted(unique)]


def implementation_history_is_mixed(
    history: list[dict[str, str]],
) -> bool:
    """Return whether any actually shared dependency has conflicting hashes."""
    values_by_implementation: dict[str, set[str]] = defaultdict(set)
    for profile in history:
        for implementation, fingerprint in profile.items():
            values_by_implementation[implementation].add(fingerprint)
    return any(len(values) > 1 for values in values_by_implementation.values())


def run(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: int,
    accepted_returncodes: tuple[int, ...] = (0,),
) -> None:
    print("+", subprocess.list2cmdline(command), flush=True)
    completed = subprocess.run(
        command, cwd=cwd, env=env, check=False, timeout=timeout
    )
    if completed.returncode not in accepted_returncodes:
        raise subprocess.CalledProcessError(completed.returncode, command)


def run_if_needed(
    outputs: list[Path],
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: int,
    force: bool,
    accepted_returncodes: tuple[int, ...] = (0,),
) -> None:
    if not force and all(output.is_file() for output in outputs):
        print("reuse", ", ".join(str(output) for output in outputs), flush=True)
        return
    for output in outputs:
        output.parent.mkdir(parents=True, exist_ok=True)
    run(
        command,
        cwd=cwd,
        env=env,
        timeout=timeout,
        accepted_returncodes=accepted_returncodes,
    )


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def compact_json_file(path: Path) -> bool:
    """Losslessly remove pretty-print whitespace from a generated JSON file.

    Per-face UV layouts dominate experiment storage.  The evaluator writes
    them in an intentionally readable form, but candidate portfolios can
    contain thousands of layouts.  Compact atomically after certification so
    every consumer keeps the same path and JSON values while using roughly
    half the space.  Return ``True`` only when a rewrite was needed.
    """

    with path.open("rb") as stream:
        prefix = stream.read(2)
    if prefix in (b'{"', b"[{"):
        return False
    document = load_json(path)
    temporary = path.with_name(path.name + ".compact.tmp")
    try:
        temporary.write_text(
            json.dumps(document, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    except BaseException:
        # This file is exclusively our incomplete atomic-rewrite scratch file;
        # never leave it consuming the last free bytes after an interrupted or
        # out-of-space compaction attempt.
        temporary.unlink(missing_ok=True)
        raise
    return True


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_under(root: Path, value: str, description: str) -> Path:
    """Resolve a config path while rejecting escapes from the dataset root."""
    candidate = (root / value).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise ValueError(
            f"{description} escapes prepared root {root}: {candidate}"
        ) from error
    return candidate


def obj_mesh_metadata(path: Path) -> dict[str, Any]:
    """Return the small amount of metadata required by the dataset report."""
    vertex_count = 0
    faces: list[list[int]] = []
    has_complete_uvs = True
    triangulated = True
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if line.startswith("v "):
            vertex_count += 1
        elif line.startswith("f "):
            tokens = line.split()[1:]
            triangulated = triangulated and len(tokens) == 3
            indices: list[int] = []
            for token in tokens:
                fields = token.split("/")
                has_complete_uvs = (
                    has_complete_uvs
                    and len(fields) >= 2
                    and fields[1] != ""
                )
                position = int(fields[0])
                if position < 0:
                    position = vertex_count + position
                else:
                    position -= 1
                indices.append(position)
            faces.append(indices)

    parent = list(range(vertex_count))

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    used: set[int] = set()
    for face in faces:
        for index in face:
            if index < 0 or index >= vertex_count:
                raise ValueError(f"OBJ face index is out of range in {path}")
            used.add(index)
        for index in face[1:]:
            union(face[0], index)
    components = len({find(index) for index in used})
    return {
        "vertices": vertex_count,
        "faces": len(faces),
        "connected_components": components,
        "triangulated": triangulated,
        "has_complete_uvs": has_complete_uvs,
    }


def clear_generated_files(directory: Path, paths: list[Path]) -> None:
    """Remove only explicitly enumerated files directly inside one method dir."""
    root = directory.resolve()
    for path in paths:
        resolved = path.resolve()
        if resolved.parent != root:
            raise ValueError(f"Refusing to clear artifact outside {root}: {resolved}")
        if path.is_file():
            path.unlink()


def input_invariant_invalidity(
    asset_directory: Path, method: dict[str, Any]
) -> dict[str, Any] | None:
    """Return a packing-invariant source defect certified by one method.

    Rigid chart rotation and translation cannot repair a degenerate triangle,
    inconsistent chart orientation, or positive-area overlap within a chart.
    Once the first method reports one of these defects, later packers are
    skipped while the source diagnostic and skip reason remain in the report.
    """
    validity_path = asset_directory / method["id"] / "validity.json"
    if not validity_path.is_file():
        return None
    try:
        validity = load_json(validity_path)
    except (OSError, json.JSONDecodeError):
        return None
    reasons: list[str] = []
    for field in ("degenerate_3d_count", "degenerate_uv_count"):
        count = int(validity.get(field, 0))
        if count > 0:
            reasons.append(f"{field}={count}")
    overlap_count = int(validity.get("geometric_self_overlap_pair_count", 0))
    if overlap_count > 0:
        reasons.append(f"geometric_self_overlap_pair_count={overlap_count}")
    if validity.get("flip_free") is False:
        reasons.append("source chart orientation is inconsistent")
    if not reasons:
        return None
    return {
        "diagnostic_method_id": method["id"],
        "diagnostic": str(validity_path.resolve()),
        "reasons": reasons,
    }


def skipped_invalid_input_result(
    method: dict[str, Any], invalidity: dict[str, Any]
) -> dict[str, Any]:
    return {
        **method_identity(method),
        "status": "skipped_invalid_input",
        "reason": "packing-invariant invalid source parameterization: "
        + ", ".join(invalidity["reasons"]),
        "diagnostic_method_id": invalidity["diagnostic_method_id"],
        "diagnostic": invalidity["diagnostic"],
        "elapsed_seconds": 0.0,
    }


def topology_structural_invalidity(stderr: str) -> str | None:
    """Return a stable source-invalid reason for known topology rejections."""
    markers = (
        "Non-manifold edge between position indices",
        "contains a zero-length topological edge",
        "Mesh has zero or non-finite total surface area",
    )
    for line in stderr.splitlines():
        reason = line.removeprefix("sharedatlas_eval: ").strip()
        if any(marker in reason for marker in markers):
            return reason
    return None


def source_parameterization_validity(
    asset_directory: Path,
    mesh: Path,
    executable: Path,
    *,
    repository: Path,
    environment: dict[str, str],
    timeout: int,
    force: bool,
    executable_sha256: str,
) -> dict[str, Any]:
    """Cache an exact packing-invariant validity check before any packer."""
    diagnostic = asset_directory / "input_validity.json"
    provenance = asset_directory / "input_validity_provenance.json"
    command = [
        str(executable),
        "--mesh",
        str(mesh),
        "--input-validity-output",
        str(diagnostic),
    ]
    signature = {
        "schema_version": 1,
        "command": command,
        "mesh_sha256": sha256(mesh),
        "sharedatlas_eval_sha256": executable_sha256,
    }
    try:
        cache_current = False
        if diagnostic.is_file() and provenance.is_file():
            try:
                cache_current = load_json(provenance) == signature
                load_json(diagnostic)
            except (OSError, json.JSONDecodeError):
                cache_current = False
        if force or not cache_current:
            asset_directory.mkdir(parents=True, exist_ok=True)
            clear_generated_files(asset_directory, [diagnostic, provenance])
            print("+", subprocess.list2cmdline(command), flush=True)
            completed = subprocess.run(
                command,
                cwd=repository,
                env=environment,
                check=False,
                timeout=timeout,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if completed.stdout:
                print(completed.stdout, end="", flush=True)
            if completed.stderr:
                print(completed.stderr, end="", file=sys.stderr, flush=True)
            if completed.returncode not in (0, 2):
                structural_error = topology_structural_invalidity(completed.stderr)
                if structural_error is None:
                    raise subprocess.CalledProcessError(
                        completed.returncode, command
                    )
                diagnostic.write_text(
                    json.dumps(
                        {
                            "valid": False,
                            "structural_error": structural_error,
                            "scope": (
                                "packing-invariant source mesh and face-corner "
                                "UV parameterization"
                            ),
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            if not diagnostic.is_file():
                raise OSError("Input-validity preflight did not emit its diagnostic")
            provenance.write_text(
                json.dumps(signature, indent=2) + "\n", encoding="utf-8"
            )
        else:
            print("reuse", provenance, flush=True)
        result = load_json(diagnostic)
        result["status"] = "valid" if result.get("valid") else "invalid"
        result["diagnostic"] = str(diagnostic.resolve())
        result["provenance"] = str(provenance.resolve())
        return result
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
        return {
            "status": "failed",
            "valid": None,
            "error": str(error),
            "diagnostic": str(diagnostic.resolve()),
            "provenance": str(provenance.resolve()),
        }


def preflight_invalidity(preflight: dict[str, Any]) -> dict[str, Any] | None:
    if preflight.get("status") != "invalid":
        return None
    reasons: list[str] = []
    for field in ("degenerate_3d_count", "degenerate_uv_count", "flip_count"):
        count = int(preflight.get(field, 0))
        if count > 0:
            reasons.append(f"{field}={count}")
    overlap_count = int(preflight.get("geometric_self_overlap_pair_count", 0))
    if overlap_count > 0:
        reasons.append(f"geometric_self_overlap_pair_count={overlap_count}")
    if preflight.get("structural_error"):
        reasons.append(str(preflight["structural_error"]))
    return {
        "diagnostic_method_id": "input_validity_preflight",
        "diagnostic": preflight["diagnostic"],
        "reasons": reasons or ["source validity certificate failed"],
    }


def method_result(
    asset_directory: Path,
    method: dict[str, Any],
    mesh: Path,
    repeat_manifest: Path | None,
    common: list[str],
    *,
    repository: Path,
    environment: dict[str, str],
    timeout: int,
    force: bool,
    input_resolution: int,
    input_texture_texels: int,
    source_texture: Path | None,
    sae_samples: int,
    quality_render_size: int,
    implementation_fingerprints: dict[str, str],
    protocol: str,
) -> dict[str, Any]:
    directory = asset_directory / method["id"]
    metrics = directory / "metrics.json"
    uv = directory / "uv.json"
    validity = directory / "validity.json"
    paper = directory / "paper_metrics.json"
    atlas = directory / "atlas.png"
    quality = directory / "quality_metrics.json"
    quality_atlas = directory / "quality_atlas.png"
    reference_render = directory / "quality_reference_render.png"
    test_render = directory / "quality_test_render.png"
    flip_error = directory / "quality_flip_error.png"
    optimizer_log = directory / "optimizer_log.json"
    orbits = directory / "orbits.json"
    provenance = directory / "run_provenance.json"
    command = [*common, *method["arguments"]]
    if method.get("use_repeats") and repeat_manifest is not None:
        command.extend(["--repeat-manifest", str(repeat_manifest)])
    merge_orbits = method.get("merge_orbits")
    if merge_orbits:
        command.extend(["--merge-orbits", str(merge_orbits)])
    candidate_merge_orbits = method.get("candidate_merge_orbits")
    if candidate_merge_orbits:
        command.extend(
            ["--candidate-merge-orbits", str(candidate_merge_orbits)]
        )
    command.extend(
        [
            "--output",
            str(metrics),
            "--uv-output",
            str(uv),
            "--diagnostic-output",
            str(validity),
        ]
    )
    if method.get("use_repeats") and repeat_manifest is not None:
        command.extend(["--orbit-output", str(orbits)])
    if method.get("optimizer") == "beam":
        command.extend(["--beam-log", str(optimizer_log)])
    elif method.get("optimizer") == "local":
        command.extend(["--search-log", str(optimizer_log)])
    signature = {
        "schema_version": 1,
        "command": command,
        "mesh_sha256": sha256(mesh),
        "source_texture_sha256": (
            sha256(source_texture) if source_texture is not None else None
        ),
        "input_texture_texels": int(input_texture_texels),
        "repeat_manifest_sha256": (
            sha256(repeat_manifest)
            if method.get("use_repeats") and repeat_manifest is not None
            else None
        ),
        "implementations": implementation_fingerprints,
    }
    generated_files = [
        metrics,
        uv,
        validity,
        paper,
        atlas,
        quality,
        quality_atlas,
        reference_render,
        test_render,
        flip_error,
        optimizer_log,
        orbits,
        provenance,
    ]
    started = time.perf_counter()
    try:
        cache_current = False
        if provenance.is_file() and metrics.is_file() and validity.is_file():
            try:
                metric_document = load_json(metrics)
                cache_current = (
                    result_provenance_key(load_json(provenance))
                    == result_provenance_key(signature)
                )
                if metric_document.get("valid", False):
                    cache_current = cache_current and uv.is_file()
                    if method.get("optimizer"):
                        cache_current = cache_current and optimizer_log.is_file()
            except (OSError, json.JSONDecodeError):
                cache_current = False
        primary_ran = force or not cache_current
        if primary_ran:
            directory.mkdir(parents=True, exist_ok=True)
            clear_generated_files(directory, generated_files)
            run(
                command,
                cwd=repository,
                env=environment,
                timeout=timeout,
                accepted_returncodes=(0, 2),
            )
            if not metrics.is_file() or not validity.is_file():
                raise OSError("Evaluator did not emit metrics and validity artifacts")
            metric_document = load_json(metrics)
            if metric_document.get("valid", False) and not uv.is_file():
                raise OSError("Valid evaluator result did not emit final UVs")
            if uv.is_file():
                compact_json_file(uv)
            provenance.write_text(
                json.dumps(signature, indent=2) + "\n", encoding="utf-8"
            )
        else:
            print("reuse", provenance, flush=True)
            metric_document = load_json(metrics)
            if uv.is_file():
                compact_json_file(uv)

        if not metric_document.get("valid", False):
            return {
                **method_identity(method),
                "status": "invalid",
                "reason": "Evaluator rejected the final UV artifact",
                "atlas_width": int(metric_document.get("atlas_width", 0)),
                "atlas_height": int(metric_document.get("atlas_height", 0)),
                "provenance": str(provenance.resolve()),
                "elapsed_seconds": time.perf_counter() - started,
            }
        paper_stale = True
        if paper.is_file():
            try:
                paper_stale = "linf_stretch" not in load_json(paper)
            except (OSError, json.JSONDecodeError):
                paper_stale = True
        run_if_needed(
            [paper],
            [
                sys.executable,
                "-m",
                "sharedatlas.paper_l2_stretch",
                str(mesh),
                str(uv),
                str(paper),
                "--input-resolution",
                str(input_resolution),
            ],
            cwd=repository,
            env=environment,
            timeout=timeout,
            force=force or primary_ran or paper_stale,
        )
        run_if_needed(
            [atlas],
            [
                sys.executable,
                "-m",
                "sharedatlas.render_atlas",
                str(uv),
                str(atlas),
                "--size",
                "640",
                "--supersample",
                "1",
            ],
            cwd=repository,
            env=environment,
            timeout=timeout,
            force=force or primary_ran,
        )
        quality_command = [
            sys.executable,
            "-m",
            "sharedatlas.paper_surface_metrics",
            str(mesh),
            str(uv),
            str(quality),
            "--input-resolution",
            str(input_resolution),
            "--input-texture-texels",
            str(input_texture_texels),
            "--sae-samples",
            str(sae_samples),
            "--render-size",
            str(quality_render_size),
            "--atlas-output",
            str(quality_atlas),
            "--reference-render-output",
            str(reference_render),
            "--test-render-output",
            str(test_render),
            "--flip-output",
            str(flip_error),
        ]
        if source_texture is not None:
            quality_command.extend(["--source-texture", str(source_texture)])
        if repeat_manifest is not None:
            quality_command.extend(
                ["--repeat-manifest", str(repeat_manifest)]
            )
        run_if_needed(
            [quality, quality_atlas, reference_render, test_render, flip_error],
            quality_command,
            cwd=repository,
            env=environment,
            timeout=timeout,
            force=force or primary_ran,
        )
        metric_document = load_json(metrics)
        paper_document = load_json(paper)
        quality_document = load_json(quality)
        validity_document = load_json(validity)
        storage = reported_storage_metrics(
            protocol,
            metric_document,
            quality_document,
            input_resolution=input_resolution,
            input_texture_texels=input_texture_texels,
        )
        result = {
            **method_identity(method),
            "status": "ok" if metric_document.get("valid") else "invalid",
            "l2_stretch": float(paper_document["l2_stretch"]),
            "linf_stretch": float(paper_document["linf_stretch"]),
            "adaptive_chart_scales": bool(
                metric_document.get("adaptive_chart_scales", False)
            ),
            "minimum_chart_texel_scale": float(
                metric_document.get(
                    "minimum_chart_texel_scale",
                    metric_document.get("max_common_texel_scale", 0.0),
                )
            ),
            "maximum_chart_texel_scale": float(
                metric_document.get(
                    "maximum_chart_texel_scale",
                    metric_document.get("max_common_texel_scale", 0.0),
                )
            ),
            "occupancy": storage["occupancy"],
            "atlas_width": storage["atlas_width"],
            "atlas_height": storage["atlas_height"],
            "cropped_occupancy": storage["cropped_occupancy"],
            "cropped_atlas_width": storage["cropped_atlas_width"],
            "cropped_atlas_height": storage["cropped_atlas_height"],
            "stored_charts": int(metric_document["canonical_chart_count"]),
            "physical_charts": int(metric_document["physical_chart_count"]),
            "minimum_gutter_px": int(metric_document["minimum_gutter_px"]),
            "packing_time_ms": float(metric_document["runtime_ms"]["packing"]),
            "total_time_ms": float(metric_document["runtime_ms"]["total"]),
            "runtime_seconds": float(metric_document["runtime_ms"]["total"])
            / 1000.0,
            "peak_memory_mb": float(metric_document["peak_memory_mb"]),
            "texture_texels": storage["texture_texels"],
            "texture_texel_ratio": storage["texture_texel_ratio"],
            "compression_ratio": storage["compression_ratio"],
            "cropped_texture_texels": storage["cropped_texture_texels"],
            "cropped_texture_texel_ratio": storage[
                "cropped_texture_texel_ratio"
            ],
            "texture_uncompressed_rgb8_bytes": int(
                quality_document["storage"]["output_uncompressed_rgb8_bytes"]
            ),
            "texture_png_bytes": int(
                quality_document["storage"]["encoded_png_bytes"]
            ),
            "sae_rgb255": float(quality_document["sae"]["sae_rgb255"]),
            "flip_mean": float(quality_document["flip"]["mean"]),
            "flip_count": int(metric_document["flip_count"]),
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
                metric_document["inter_chart_overlap_pixels"]
            ),
            "out_of_bounds_pixels": int(
                metric_document["out_of_bounds_pixels"]
            ),
            "atlas": str(atlas.resolve()),
            "quality_metrics": str(quality.resolve()),
            "provenance": str(provenance.resolve()),
            "elapsed_seconds": time.perf_counter() - started,
        }
        if optimizer_log.is_file():
            optimizer_document = load_json(optimizer_log)
            result["optimizer_log"] = str(optimizer_log.resolve())
            final_state = optimizer_document.get("final_state", {})
            result["shared_repeat_groups"] = final_state.get(
                "repeat_groups", []
            )
            result["merged_boundary_orbits"] = final_state.get(
                "merged_boundary_orbits", []
            )
        return result
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, KeyError) as error:
        return {
            **method_identity(method),
            "status": "failed",
            "error": str(error),
            "elapsed_seconds": time.perf_counter() - started,
        }


def quality_target_xatlas_candidate(
    asset_directory: Path,
    methods: list[dict[str, Any]],
    mesh: Path,
    repeat_manifest: Path | None,
    common: list[str],
    *,
    repository: Path,
    environment: dict[str, str],
    timeout: int,
    force: bool,
    input_resolution: int,
    input_texture_texels: int,
    source_texture: Path | None,
    sae_samples: int,
    quality_render_size: int,
    implementation_fingerprints: dict[str, str],
    minimum_relative_scale: float,
) -> dict[str, Any] | None:
    """Evaluate the first xatlas density that can meet the strict envelope.

    This is an internal SharedAtlas state, not a second xatlas baseline.  It
    supplies a scale/orientation-preserving layout for packing-aware carving.
    The full independent metrics still decide whether it is usable.
    """
    targets = quality_guard_targets(methods)
    if targets is None:
        return None
    strict_stretch = min(
        targets["l2_stretch"], targets["linf_stretch"]
    )
    first_step = max(
        1,
        math.ceil(
            max(minimum_relative_scale, 1.0 / strict_stretch)
            * input_resolution
            - 1e-12
        ),
    )
    tolerances = {
        "l2_stretch": SANDER_REPORTING_EQUALITY_TOLERANCE,
        "linf_stretch": SANDER_REPORTING_EQUALITY_TOLERANCE,
        "sae_rgb255": 1e-6,
        "flip_mean": FLIP_EQUIVALENCE_TOLERANCE,
    }
    for step in range(first_step, min(input_resolution, first_step + 8) + 1):
        method = {
            "id": f"sharedatlas_quality_target_xatlas_{step:04d}",
            "label": (
                "SharedAtlas quality-target xatlas inner state, "
                f"scale {step}/{input_resolution}"
            ),
            "classification": "ours_improved",
            "ranking_comparable": False,
            "comparison_scope": "internal_carving_source",
            "quality_guard_candidate": True,
            "arguments": [
                "--packing-oracle",
                "xatlas-common",
                "--packing-starts",
                "1",
                "--single-texture-scale",
                "--texture-scale",
                str(step / input_resolution),
                "--texture-scale-steps",
                str(input_resolution),
            ],
        }
        candidate = method_result(
            asset_directory,
            method,
            mesh,
            repeat_manifest,
            common,
            repository=repository,
            environment=environment,
            timeout=timeout,
            force=force,
            input_resolution=input_resolution,
            input_texture_texels=input_texture_texels,
            source_texture=source_texture,
            sae_samples=sae_samples,
            quality_render_size=quality_render_size,
            implementation_fingerprints=implementation_fingerprints,
            protocol="texture-size",
        )
        if candidate.get("status") != "ok":
            continue
        if all(
            _quality_value(key, candidate[key])
            <= targets[key] + tolerances[key]
            for key in QUALITY_GUARD_KEYS
        ):
            return candidate
    return None


def first_certified_carving(
    candidates: list[Any],
    *,
    directory: Path,
    mesh: Path,
    executable: Path,
    repository: Path,
    environment: dict[str, str],
    timeout: int,
    gutter: int,
) -> tuple[Any | None, dict[str, Any] | None, list[dict[str, Any]]]:
    """Keep searching when a provisional raster winner fails certification.

    These are different layouts of the same immutable source signal. Every
    attempt is retained for diagnosis; an invalid smallest layout must not
    prune the next independently valid one. Appearance is still evaluated by
    the unchanged completed-atlas evaluator after geometric certification.
    """
    attempts: list[dict[str, Any]] = []
    if any((directory / name).exists() for name in ("uv.json", "validity.json")):
        raise FileExistsError(
            f"Refusing to overwrite a prior selected carving artifact: {directory}. "
            "Use a new round directory or semantic candidate ID."
        )
    directory.mkdir(parents=True, exist_ok=True)
    for rank, candidate in enumerate(candidates, 1):
        attempt = directory / f"provisional_{rank:02d}"
        attempt.mkdir(parents=True, exist_ok=True)
        attempt_uv = attempt / "uv.json"
        attempt_validity = attempt / "validity.json"
        attempt_uv.write_text(
            json.dumps(candidate.document, indent=2) + "\n", encoding="utf-8"
        )
        run(
            [str(executable), "--mesh", str(mesh), "--gutter", str(gutter),
             "--validate-packed-uv", str(attempt_uv), "--diagnostic-output",
             str(attempt_validity)],
            cwd=repository, env=environment, timeout=timeout,
            accepted_returncodes=(0, 2),
        )
        certificate = load_json(attempt_validity)
        attempts.append({
            "rank": rank,
            "output_texels": candidate.output_texels,
            "valid": certificate.get("valid") is True,
            "validity": str(attempt_validity.resolve()),
        })
        (directory / "provisional_attempts.json").write_text(
            json.dumps(attempts, indent=2) + "\n", encoding="utf-8"
        )
        if certificate.get("valid") is True:
            (directory / "uv.json").write_bytes(attempt_uv.read_bytes())
            (directory / "validity.json").write_bytes(attempt_validity.read_bytes())
            return candidate, certificate, attempts
    return None, None, attempts


def carving_cache_protocol(
    *, gutter: int, sae_samples: int, quality_render_size: int,
    input_resolution: int, input_texture_texels: int,
    maximum_output_dimension: int, maximum_texels: int,
    minimum_occupancy: float, maximum_orders: int,
    maximum_provisional_candidates: int,
) -> dict[str, Any]:
    """Semantic cache key independent of incidental orchestration edits."""
    return {
        "certification_policy_version": 2,
        "gutter_px": gutter,
        "sae_samples": sae_samples,
        "quality_render_size": quality_render_size,
        "input_resolution": input_resolution,
        "input_texture_texels": input_texture_texels,
        "maximum_output_dimension": maximum_output_dimension,
        "maximum_texels": maximum_texels,
        "minimum_occupancy": minimum_occupancy,
        "maximum_orders": maximum_orders,
        "maximum_provisional_candidates": maximum_provisional_candidates,
        "pixels_per_degree": 67.0,
        "reconstruction_padding_px": 2,
    }


def packing_aware_carving_candidates(
    asset_directory: Path,
    methods: list[dict[str, Any]],
    source: dict[str, Any],
    mesh: Path,
    repeat_manifest: Path | None,
    *,
    executable: Path,
    repository: Path,
    environment: dict[str, str],
    timeout: int,
    input_resolution: int,
    maximum_output_dimension: int,
    input_texture_texels: int,
    source_texture: Path | None,
    sae_samples: int,
    quality_render_size: int,
    gutter: int,
    implementation_fingerprints: dict[str, str],
    tile_size_px: int | None = None,
    maximum_texels_override: int | None = None,
    minimum_occupancy_override: float | None = None,
    quality_targets_override: dict[str, float] | None = None,
    maximum_carved_pieces: int | None = None,
    maximum_orders_override: int = 8,
    placement_beam_width: int = 1,
    placement_branching: int = 2,
    maximum_provisional_candidates: int = 1,
) -> list[dict[str, Any]]:
    """Carve concave charts into rigid pieces and repack under the texel cap."""
    if tile_size_px is None:
        declared_tile_sizes = tuple(
            dict.fromkeys(
                (
                    max(32, round(input_resolution * 300 / 2048)),
                    max(32, round(input_resolution / 8)),
                    max(32, round(3 * input_resolution / 16)),
                    max(32, round(input_resolution / 4)),
                )
            )
        )
        frontier: list[dict[str, Any]] = []
        for declared_tile_size in declared_tile_sizes:
            frontier.extend(
                packing_aware_carving_candidates(
                    asset_directory,
                    methods,
                    source,
                    mesh,
                    repeat_manifest,
                    executable=executable,
                    repository=repository,
                    environment=environment,
                    timeout=timeout,
                    input_resolution=input_resolution,
                    maximum_output_dimension=maximum_output_dimension,
                    input_texture_texels=input_texture_texels,
                    source_texture=source_texture,
                    sae_samples=sae_samples,
                    quality_render_size=quality_render_size,
                    gutter=gutter,
                    implementation_fingerprints=implementation_fingerprints,
                    tile_size_px=declared_tile_size,
                    maximum_texels_override=maximum_texels_override,
                    minimum_occupancy_override=minimum_occupancy_override,
                    quality_targets_override=quality_targets_override,
                    maximum_carved_pieces=maximum_carved_pieces,
                    maximum_orders_override=maximum_orders_override,
                    placement_beam_width=placement_beam_width,
                    placement_branching=placement_branching,
                    maximum_provisional_candidates=maximum_provisional_candidates,
                )
            )
        return frontier
    if source.get("status") != "ok":
        return []
    if maximum_texels_override is None:
        targets = quality_guard_targets(methods)
        baselines = [
            method
            for method in methods
            if method.get("id") in EXECUTED_BASELINE_IDS
            and method.get("status") == "ok"
            and "texture_texels" in method
            and "occupancy" in method
        ]
        if targets is None or not baselines:
            return []
        maximum_texels = min(
            int(method["texture_texels"]) for method in baselines
        )
        minimum_occupancy = max(
            float(method["occupancy"]) for method in baselines
        )
    else:
        maximum_texels = int(maximum_texels_override)
        minimum_occupancy = float(minimum_occupancy_override or 0.0)
        targets = quality_targets_override or {
            key: float(source[key]) for key in QUALITY_GUARD_KEYS
        }
    source_id = str(source["id"])
    source_uv = asset_directory / source_id / "uv.json"
    if not source_uv.is_file():
        return []
    from sharedatlas.packing_aware_carving import packing_aware_carve_frontier
    from sharedatlas.paper_surface_metrics import evaluate_surface_metrics

    source_document = load_json(source_uv)
    candidate_id = (
        "sharedatlas_packing_aware_carving_"
        f"tile{tile_size_px}_o{maximum_orders_override}_"
        f"b{placement_beam_width}x{placement_branching}_"
        f"{density_repair_source_token(source_id)}"
    )
    if maximum_provisional_candidates != 1:
        candidate_id += f"_k{maximum_provisional_candidates}"
    # Do not overwrite a previously frozen artifact when certification
    # semantics change. The version also participates in the full cache key.
    candidate_id += "_cert2"
    evaluation_protocol = carving_cache_protocol(
        gutter=gutter, sae_samples=sae_samples,
        quality_render_size=quality_render_size, input_resolution=input_resolution,
        input_texture_texels=input_texture_texels,
        maximum_output_dimension=maximum_output_dimension,
        maximum_texels=maximum_texels, minimum_occupancy=minimum_occupancy,
        maximum_orders=maximum_orders_override,
        maximum_provisional_candidates=maximum_provisional_candidates,
    )
    directory = asset_directory / candidate_id
    uv = directory / "uv.json"
    validity = directory / "validity.json"
    paper = directory / "paper_metrics.json"
    quality = directory / "quality_metrics.json"
    quality_atlas = directory / "quality_atlas.png"
    reference_render = directory / "quality_reference_render.png"
    test_render = directory / "quality_test_render.png"
    flip_error = directory / "quality_flip_error.png"
    atlas = directory / "atlas.png"
    provenance = directory / "run_provenance.json"

    # A completed carving search is expensive (minutes on the largest assets).
    # Reconstruct it from independently audited artifacts when every semantic
    # input still matches.  The orchestrator fingerprint is intentionally not
    # part of this check: changing cache/reporting code cannot change the
    # already stored UV, validity, stretch, or image-quality measurements.
    artifacts = (uv, validity, paper, quality, atlas, provenance)
    if all(path.is_file() for path in artifacts):
        try:
            provenance_document = load_json(provenance)
            stored_implementations = provenance_document.get(
                "implementations", {}
            )
            carving_document = provenance_document.get("carving", {})
            implementation_match = all(
                stored_implementations.get(key) == value
                for key, value in implementation_fingerprints.items()
                if key != "run_sota_dataset"
            )
            source_texture_hash = (
                sha256(source_texture) if source_texture is not None else None
            )
            cache_current = (
                provenance_document.get("schema_version") == 1
                and provenance_document.get("generator")
                == "packing_aware_carving_candidates"
                and provenance_document.get("source_method_id") == source_id
                and provenance_document.get("source_uv_sha256")
                == sha256(source_uv)
                and provenance_document.get("mesh_sha256") == sha256(mesh)
                and provenance_document.get("source_texture_sha256")
                == source_texture_hash
                and implementation_match
                and provenance_document.get("evaluation_protocol") == evaluation_protocol
                and int(provenance_document.get("maximum_provisional_candidates", 1))
                == maximum_provisional_candidates
                and int(carving_document.get("tile_size_px", -1))
                == tile_size_px
                and int(carving_document.get("placement_beam_width", -1))
                == placement_beam_width
                and int(carving_document.get("placement_branching", -1))
                == placement_branching
                and 0
                <= int(carving_document.get("order_index", -1))
                < maximum_orders_override
                and bool(carving_document.get("density_preserved", False))
                and bool(carving_document.get("orientation_preserved", False))
            )
            if maximum_carved_pieces is not None:
                cache_current = cache_current and int(
                    carving_document.get("carved_chart_count", math.inf)
                ) <= int(maximum_carved_pieces)
            if cache_current:
                validity_document = load_json(validity)
                paper_document = load_json(paper)
                quality_document = load_json(quality)
                cached_uv_document = load_json(uv)
                cache_current = validity_document.get("valid") is True
            if cache_current:
                storage = quality_document["storage"]
                cached_search_runtime = provenance_document.get(
                    "search_runtime_seconds"
                )
                runtime_complete = isinstance(
                    cached_search_runtime, (int, float)
                )
                candidate = copy.deepcopy(source)
                candidate.update(
                    {
                        "id": candidate_id,
                        "label": (
                            "SharedAtlas packing-aware carving and repacking"
                        ),
                        "classification": "ours_topology",
                        "ranking_comparable": False,
                        "comparison_scope": "internal_quality_candidate",
                        "quality_guard_candidate": True,
                        "carving_source_method_id": source_id,
                        "status": "ok",
                        "l2_stretch": float(paper_document["l2_stretch"]),
                        "linf_stretch": float(paper_document["linf_stretch"]),
                        "occupancy": float(storage["occupancy"]),
                        "atlas_width": int(cached_uv_document["atlas_width"]),
                        "atlas_height": int(cached_uv_document["atlas_height"]),
                        "cropped_occupancy": float(storage["occupancy"]),
                        "cropped_atlas_width": int(
                            cached_uv_document["atlas_width"]
                        ),
                        "cropped_atlas_height": int(
                            cached_uv_document["atlas_height"]
                        ),
                        "texture_texels": int(
                            storage["output_texture_texels"]
                        ),
                        "texture_texel_ratio": float(
                            storage["output_to_input_texel_ratio"]
                        ),
                        "compression_ratio": 1.0
                        - float(storage["output_to_input_texel_ratio"]),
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
                            validity_document[
                                "geometric_self_overlap_pair_count"
                            ]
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
                        "stored_charts": int(
                            carving_document["carved_chart_count"]
                        ),
                        "canonical_charts": int(
                            carving_document["carved_chart_count"]
                        ),
                        "source_canonical_charts": int(
                            carving_document["source_chart_count"]
                        ),
                        "introduced_cut_edge_count": int(
                            carving_document["introduced_cut_edge_count"]
                        ),
                        "quarter_turned_piece_count": int(
                            carving_document["quarter_turned_piece_count"]
                        ),
                        "packing_aware_carving": carving_document,
                        "atlas": str(atlas.resolve()),
                        "quality_metrics": str(quality.resolve()),
                        "validity": str(validity.resolve()),
                        "provenance": str(provenance.resolve()),
                        "runtime_seconds": float(
                            source.get("runtime_seconds", 0.0)
                        )
                        + (
                            float(cached_search_runtime)
                            if runtime_complete
                            else 0.0
                        ),
                        "total_time_ms": 1000.0
                        * (
                            float(source.get("runtime_seconds", 0.0))
                            + (
                                float(cached_search_runtime)
                                if runtime_complete
                                else 0.0
                            )
                        ),
                        "runtime_measurement_complete": runtime_complete,
                        "artifact_cache_hit": True,
                    }
                )
                return [candidate]
        except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
            pass

    square = math.sqrt(maximum_texels)
    container_widths = [
        *(
            round(square * ratio)
            for ratio in (1.0, 0.9, 1.1, 0.8, 1.2)
        ),
        int(source_document["atlas_width"]),
        int(source_document["atlas_width"]) + 1,
    ]
    started = time.perf_counter()
    provisional = packing_aware_carve_frontier(
        source_document,
        maximum_texels=maximum_texels,
        maximum_dimension=maximum_output_dimension,
        gutter_px=gutter,
        tile_sizes_px=(tile_size_px,),
        container_widths=container_widths,
        maximum_orders=maximum_orders_override,
        allow_quarter_turns=True,
        packing_workers=min(4, os.cpu_count() or 1),
        # Carving is a last-resort quality-safe topology move. Runtime is a
        # secondary metric, so evaluate the complete declared tile/width/order
        # set and retain its minimum-area candidate instead of accepting the
        # first feasible layout.
        stop_after_first_feasible=False,
        maximum_carved_pieces=maximum_carved_pieces,
        placement_beam_width=placement_beam_width,
        placement_branching=placement_branching,
        maximum_candidates=maximum_provisional_candidates,
    )
    provisional = [
        item for item in provisional
        if "texture_texels" not in source
        or item.output_texels < int(source["texture_texels"])
    ]
    packed, validity_document, certification_attempts = first_certified_carving(
        provisional, directory=directory, mesh=mesh, executable=executable,
        repository=repository, environment=environment, timeout=timeout, gutter=gutter,
    )
    if packed is None or validity_document is None:
        return []
    run(
        [
            sys.executable,
            "-m",
            "sharedatlas.paper_l2_stretch",
            str(mesh),
            str(uv),
            str(paper),
            "--input-resolution",
            str(input_resolution),
        ],
        cwd=repository,
        env=environment,
        timeout=timeout,
    )
    run(
        [
            sys.executable,
            "-m",
            "sharedatlas.render_atlas",
            str(uv),
            str(atlas),
            "--size",
            "640",
            "--supersample",
            "1",
        ],
        cwd=repository,
        env=environment,
        timeout=timeout,
    )
    quality_document = evaluate_surface_metrics(
        mesh,
        uv,
        input_resolution=input_resolution,
        input_texture_texels=input_texture_texels,
        source_texture_path=source_texture,
        repeat_manifest_path=repeat_manifest,
        sae_samples=sae_samples,
        render_size=quality_render_size,
        pixels_per_degree=67.0,
        padding=2,
        atlas_output=quality_atlas,
        reference_render_output=reference_render,
        test_render_output=test_render,
        flip_output=flip_error,
        precomputed_unique_covered_pixels=int(
            validity_document["unique_covered_pixels"]
        ),
    )
    quality.write_text(
        json.dumps(quality_document, indent=2) + "\n", encoding="utf-8"
    )
    paper_document = load_json(paper)
    storage = quality_document["storage"]
    provenance_document = {
        "schema_version": 1,
        "generator": "packing_aware_carving_candidates",
        "maximum_provisional_candidates": maximum_provisional_candidates,
        "certification_attempts": certification_attempts,
        "evaluation_protocol": evaluation_protocol,
        "source_method_id": source_id,
        "source_uv_sha256": sha256(source_uv),
        "mesh_sha256": sha256(mesh),
        "source_texture_sha256": (
            sha256(source_texture) if source_texture is not None else None
        ),
        "carving": packed.document["packing_aware_carving"],
        "search_runtime_seconds": time.perf_counter() - started,
        "implementations": implementation_fingerprints,
    }
    provenance.write_text(
        json.dumps(provenance_document, indent=2) + "\n", encoding="utf-8"
    )
    candidate = copy.deepcopy(source)
    candidate.update(
        {
            "id": candidate_id,
            "label": "SharedAtlas packing-aware carving and repacking",
            "classification": "ours_topology",
            "ranking_comparable": False,
            "comparison_scope": "internal_quality_candidate",
            "quality_guard_candidate": True,
            "carving_source_method_id": source_id,
            "status": "ok",
            "l2_stretch": float(paper_document["l2_stretch"]),
            "linf_stretch": float(paper_document["linf_stretch"]),
            "occupancy": float(storage["occupancy"]),
            "atlas_width": int(packed.document["atlas_width"]),
            "atlas_height": int(packed.document["atlas_height"]),
            "cropped_occupancy": float(storage["occupancy"]),
            "cropped_atlas_width": int(packed.document["atlas_width"]),
            "cropped_atlas_height": int(packed.document["atlas_height"]),
            "texture_texels": int(storage["output_texture_texels"]),
            "texture_texel_ratio": float(
                storage["output_to_input_texel_ratio"]
            ),
            "compression_ratio": 1.0
            - float(storage["output_to_input_texel_ratio"]),
            "cropped_texture_texels": int(storage["output_texture_texels"]),
            "cropped_texture_texel_ratio": float(
                storage["output_to_input_texel_ratio"]
            ),
            "texture_uncompressed_rgb8_bytes": int(
                storage["output_uncompressed_rgb8_bytes"]
            ),
            "texture_png_bytes": int(storage["encoded_png_bytes"]),
            "sae_rgb255": float(quality_document["sae"]["sae_rgb255"]),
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
            "stored_charts": packed.carved_chart_count,
            "canonical_charts": packed.carved_chart_count,
            "source_canonical_charts": packed.source_chart_count,
            "introduced_cut_edge_count": packed.introduced_cut_edge_count,
            "quarter_turned_piece_count": packed.quarter_turned_piece_count,
            "packing_aware_carving": packed.document[
                "packing_aware_carving"
            ],
            "atlas": str(atlas.resolve()),
            "quality_metrics": str(quality.resolve()),
            "validity": str(validity.resolve()),
            "provenance": str(provenance.resolve()),
            "runtime_seconds": float(source.get("runtime_seconds", 0.0))
            + time.perf_counter()
            - started,
            "total_time_ms": 1000.0
            * (
                float(source.get("runtime_seconds", 0.0))
                + time.perf_counter()
                - started
            ),
        }
    )
    quality_pass, storage_pass = dominance_guard_checks(methods, candidate)
    if (
        quality_pass
        and storage_pass
        and float(candidate["occupancy"]) + 1e-12 >= minimum_occupancy
    ):
        return [candidate]
    return [candidate]


def axis_density_repair_candidates(
    asset_directory: Path,
    methods: list[dict[str, Any]],
    mesh: Path,
    repeat_manifest: Path | None,
    *,
    input_resolution: int,
    input_texture_texels: int,
    source_texture: Path | None,
    sae_samples: int,
    quality_render_size: int,
    gutter: int,
    implementation_fingerprints: dict[str, str],
    only_source_ids: set[str] | None = None,
    phase_pairs_override: list[tuple[float, float]] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate multi-oracle density/phase repairs after a guard miss.

    Every certified executable packing is an admissible inner-oracle source.
    The search includes the unscaled phase-only state and positive x, y, and
    isotropic expansions. Only the first and last Sander-feasible expansion on
    each axis family enter the phase frontier. All phase placements are first
    ranked by the selector's cheap output-texel, occupancy, Linf, and L2 prefix;
    full SAE/FLIP is then evaluated in that order until the first complete guard
    pass. This preserves the primary minimum-texel objective while avoiding
    visual evaluation of candidates that cannot be selected. Full UV documents
    are recreated on demand so large meshes do not multiply memory by the
    number of subpixel phases.
    """
    targets = quality_guard_targets(methods)
    baselines = [
        method
        for method in methods
        if method.get("id") in EXECUTED_BASELINE_IDS
        and method.get("status") == "ok"
        and "texture_texels" in method
    ]
    if targets is None or not baselines:
        return []
    maximum_texels = min(int(method["texture_texels"]) for method in baselines)
    invalidity_keys = (
        "flip_count",
        "degenerate_3d_count",
        "degenerate_uv_count",
        "geometric_self_overlap_pair_count",
        "inter_chart_overlap_pixels",
        "out_of_bounds_pixels",
    )
    repair_source_ids = (
        set(only_source_ids)
        if only_source_ids is not None
        else {
            *EXECUTED_BASELINE_IDS,
            "sharedatlas_8start",
            "sharedatlas_8start_no_rotation",
            "sharedatlas_chameleon_locked_repack",
            "sharedatlas_fastatlas_locked_repack",
            "sharedatlas_8start_free",
            "sharedatlas_8start_adaptive",
            "sharedatlas_8start_free_adaptive",
        }
    )
    sources: list[
        tuple[str, dict[str, Any], Path, dict[str, Any], float]
    ] = []
    seen_uv_hashes: set[str] = set()
    for method in methods:
        method_id = str(method.get("id", ""))
        if method_id not in repair_source_ids or method.get("status") != "ok":
            continue
        if any(int(method.get(key, 0)) != 0 for key in invalidity_keys):
            continue
        source_uv = asset_directory / method_id / "uv.json"
        base_density = float(method.get("maximum_chart_texel_scale", 0.0))
        if not source_uv.is_file() or base_density <= 0.0:
            continue
        source_hash = sha256(source_uv)
        if source_hash in seen_uv_hashes:
            continue
        seen_uv_hashes.add(source_hash)
        sources.append(
            (method_id, method, source_uv, load_json(source_uv), base_density)
        )
    if not sources:
        return []

    from sharedatlas.paper_l2_stretch import load_obj_face_uvs, l2_stretch
    from sharedatlas.paper_surface_metrics import (
        evaluate_surface_metrics,
        prepare_surface_reference,
        probe_surface_quality_metrics,
        rasterized_covered_pixel_count,
    )
    import numpy as np

    input_faces = load_obj_face_uvs(mesh)
    input_uv_array = np.asarray(input_faces, dtype=np.float64) * input_resolution
    input_u1 = input_uv_array[:, 1, :] - input_uv_array[:, 0, :]
    input_u2 = input_uv_array[:, 2, :] - input_uv_array[:, 0, :]
    input_det = input_u1[:, 0] * input_u2[:, 1] - input_u1[:, 1] * input_u2[:, 0]
    input_area = 0.5 * np.abs(input_det)
    probes: list[
        tuple[
            str,
            dict[str, Any],
            Path,
            dict[str, Any],
            float,
            str,
            str,
            int,
            dict[str, Any],
        ]
    ] = []
    for source_id, source, source_uv, source_document, base_density in sources:
        source_width = int(source_document["atlas_width"])
        source_height = int(source_document["atlas_height"])
        source_points = np.asarray(
            [uv for face in source_document["faces"] for uv in face["uv"]],
            dtype=np.float64,
        )
        source_points[:, 0] *= source_width
        source_points[:, 1] *= source_height
        extent_x = float(np.ptp(source_points[:, 0]))
        extent_y = float(np.ptp(source_points[:, 1]))
        packed_by_face = {
            int(face["face"]): face["uv"] for face in source_document["faces"]
        }
        packed_uv_array = np.asarray(
            [packed_by_face[index] for index in range(len(input_faces))],
            dtype=np.float64,
        )
        packed_uv_array[:, :, 0] *= source_width
        packed_uv_array[:, :, 1] *= source_height
        packed_p1 = packed_uv_array[:, 1, :] - packed_uv_array[:, 0, :]
        packed_p2 = packed_uv_array[:, 2, :] - packed_uv_array[:, 0, :]
        packed_det = (
            packed_p1[:, 0] * packed_p2[:, 1]
            - packed_p1[:, 1] * packed_p2[:, 0]
        )
        valid_faces = (input_area > 1e-14) & (np.abs(packed_det) > 1e-14)
        if not bool(np.any(valid_faces)):
            continue
        inverse_p00 = packed_p2[:, 1] / packed_det
        inverse_p01 = -packed_p2[:, 0] / packed_det
        inverse_p10 = -packed_p1[:, 1] / packed_det
        inverse_p11 = packed_p1[:, 0] / packed_det
        source_j00 = input_u1[:, 0] * inverse_p00 + input_u2[:, 0] * inverse_p10
        source_j01 = input_u1[:, 0] * inverse_p01 + input_u2[:, 0] * inverse_p11
        source_j10 = input_u1[:, 1] * inverse_p00 + input_u2[:, 1] * inverse_p10
        source_j11 = input_u1[:, 1] * inverse_p01 + input_u2[:, 1] * inverse_p11
        total_input_area = float(np.sum(input_area[valid_faces]))

        def paper_for_scales(scale_x: float, scale_y: float) -> dict[str, Any]:
            j00 = source_j00[valid_faces] / scale_x
            j10 = source_j10[valid_faces] / scale_x
            j01 = source_j01[valid_faces] / scale_y
            j11 = source_j11[valid_faces] / scale_y
            frobenius_squared = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11
            triangle_l2_squared = 0.5 * frobenius_squared
            determinant_squared = (j00 * j11 - j01 * j10) ** 2
            discriminant = np.maximum(
                0.0,
                frobenius_squared * frobenius_squared
                - 4.0 * determinant_squared,
            )
            sigma_max = np.sqrt(
                np.maximum(
                    0.0,
                    0.5 * (frobenius_squared + np.sqrt(discriminant)),
                )
            )
            return {
                "metric": "Sander stretch between packed and input chart triangles",
                "reference": "Sander et al. 2001; used by FastAtlas and TABI",
                "lower_is_better": True,
                "ideal": 1.0,
                "l2_stretch": math.sqrt(
                    float(
                        np.sum(
                            triangle_l2_squared * input_area[valid_faces]
                        )
                    )
                    / total_input_area
                ),
                "linf_stretch": float(np.max(sigma_max)),
                "input_resolution": input_resolution,
                "packed_atlas_width": source_width,
                "packed_atlas_height": source_height,
                "input_face_count": len(input_faces),
                "evaluated_face_count": int(np.count_nonzero(valid_faces)),
                "degenerate_face_count": int(
                    len(input_faces) - np.count_nonzero(valid_faces)
                ),
                "flip_count": int(
                    np.count_nonzero(
                        (input_det[valid_faces] * packed_det[valid_faces]) < 0.0
                    )
                ),
            }

        for axis in ("x", "y", "xy"):
            feasible: list[tuple[int, dict[str, Any]]] = []
            first_step = 0 if axis == "x" else 1
            for step in range(first_step, AXIS_DENSITY_REPAIR_STEPS + 1):
                scale = 1.0 + step / AXIS_DENSITY_REPAIR_STEPS / base_density
                output_width = math.ceil(
                    extent_x * (scale if axis in {"x", "xy"} else 1.0)
                    + 2.0 * gutter
                )
                output_height = math.ceil(
                    extent_y * (scale if axis in {"y", "xy"} else 1.0)
                    + 2.0 * gutter
                )
                if output_width * output_height > maximum_texels:
                    continue
                paper = paper_for_scales(
                    scale if axis in {"x", "xy"} else 1.0,
                    scale if axis in {"y", "xy"} else 1.0,
                )
                if (
                    _quality_value("l2_stretch", paper["l2_stretch"])
                    <= targets["l2_stretch"]
                    + SANDER_REPORTING_EQUALITY_TOLERANCE
                    and _quality_value("linf_stretch", paper["linf_stretch"])
                    <= targets["linf_stretch"]
                    + SANDER_REPORTING_EQUALITY_TOLERANCE
                ):
                    feasible.append((step, paper))
            if feasible:
                selected = [("minimum", feasible[0])]
                if feasible[-1][0] != feasible[0][0]:
                    selected.append(("maximum", feasible[-1]))
                for endpoint, (step, paper) in selected:
                    probes.append(
                        (
                            source_id,
                            source,
                            source_uv,
                            source_document,
                            base_density,
                            axis,
                            endpoint,
                            step,
                            paper,
                        )
                    )
    if not probes:
        return []

    minimum_occupancy = max(float(method["occupancy"]) for method in baselines)
    tolerances = {
        "sae_rgb255": 1e-6,
        "flip_mean": FLIP_EQUIVALENCE_TOLERANCE,
    }
    phase_probes: list[
        tuple[
            str,
            dict[str, Any],
            Path,
            dict[str, Any],
            float,
            str,
            str,
            int,
            float,
            float,
            dict[str, Any],
        ]
    ] = []
    phase_pairs = (
        list(phase_pairs_override)
        if phase_pairs_override is not None
        else subpixel_phase_pairs((4, 8, 12, 16))
    )
    for (
        source_id,
        source,
        source_uv,
        source_document,
        base_density,
        axis,
        endpoint,
        step,
        paper_document,
    ) in probes:
        for phase_x, phase_y in phase_pairs:
            phase_probes.append(
                (
                    source_id,
                    source,
                    source_uv,
                    source_document,
                    base_density,
                    axis,
                    endpoint,
                    step,
                    phase_x,
                    phase_y,
                    paper_document,
                )
            )
    probes = phase_probes
    if not probes:
        return []

    def phase_probe_priority(item: tuple[Any, ...]) -> tuple[float, ...]:
        source = item[1]
        visual_gaps = [
            max(0.0, _quality_value(key, source[key]) - targets[key])
            / max(abs(targets[key]), 1e-12)
            for key in ("sae_rgb255", "flip_mean")
        ]
        return (
            float(sum(gap > 0.0 for gap in visual_gaps)),
            sum(visual_gaps),
            abs(float(item[8])) + abs(float(item[9])),
            float(item[7]),
        )

    probes.sort(key=phase_probe_priority)
    print(
        f"texture-size axis repair: {len(sources)} unique sources, "
        f"{len(probes)} phase placements",
        flush=True,
    )

    reference = prepare_surface_reference(
        mesh,
        repeat_manifest,
        sae_samples,
        quality_render_size,
        source_texture,
    )
    ranked_probes: list[
        tuple[tuple[float, ...], tuple[Any, ...], int, str]
    ] = []
    for probe in probes:
        (
            source_id,
            _source,
            _source_uv,
            source_document,
            base_density,
            axis,
            endpoint,
            step,
            phase_x,
            phase_y,
            paper_document,
        ) = probe
        document = axis_scaled_uv_document(
            source_document,
            axis=axis,
            density_increment=step / AXIS_DENSITY_REPAIR_STEPS,
            base_density=base_density,
            padding=float(gutter),
            phase_x=phase_x,
            phase_y=phase_y,
        )
        uv_faces = np.asarray(
            [face["uv"] for face in document["faces"]], dtype=np.float64
        )
        covered = rasterized_covered_pixel_count(
            uv_faces,
            int(document["atlas_width"]),
            int(document["atlas_height"]),
        )
        texture_texels = int(document["atlas_width"]) * int(
            document["atlas_height"]
        )
        occupancy = covered / texture_texels
        if occupancy + 1e-12 < minimum_occupancy:
            continue
        candidate_id = (
            "sharedatlas_axis_density_"
            f"{density_repair_source_token(source_id)}_{axis}_{endpoint}_"
            f"{step:04d}of{AXIS_DENSITY_REPAIR_STEPS}_"
            f"px{float(document['axis_density_repair']['phase_x_px']):+.5f}_"
            f"py{float(document['axis_density_repair']['phase_y_px']):+.5f}"
        )
        candidate_id = (
            candidate_id.replace("+", "p")
            .replace("-", "m")
            .replace(".", "d")
        )
        score_prefix = (
            float(texture_texels),
            -float(occupancy),
            _quality_value("linf_stretch", paper_document["linf_stretch"]),
            _quality_value("l2_stretch", paper_document["l2_stretch"]),
        )
        ranked_probes.append(
            (score_prefix, probe, covered, candidate_id)
        )
    ranked_probes.sort(
        key=lambda item: (
            item[0], phase_probe_priority(item[1]), item[3]
        )
    )
    print(
        f"texture-size axis repair: {len(ranked_probes)} occupancy-feasible "
        "placements",
        flush=True,
    )
    candidates: list[dict[str, Any]] = []
    search_started = time.perf_counter()
    visual_probe_count = 0
    for _, probe, covered, candidate_id in ranked_probes:
        (
            source_id,
            source,
            source_uv,
            source_document,
            base_density,
            axis,
            endpoint,
            step,
            phase_x,
            phase_y,
            paper_document,
        ) = probe
        document = axis_scaled_uv_document(
            source_document,
            axis=axis,
            density_increment=step / AXIS_DENSITY_REPAIR_STEPS,
            base_density=base_density,
            padding=float(gutter),
            phase_x=phase_x,
            phase_y=phase_y,
        )
        occupancy = covered / (
            int(document["atlas_width"]) * int(document["atlas_height"])
        )
        directory = asset_directory / candidate_id
        directory.mkdir(parents=True, exist_ok=True)
        uv = directory / "uv.json"
        paper = directory / "paper_metrics.json"
        quality = directory / "quality_metrics.json"
        quality_atlas = directory / "quality_atlas.png"
        reference_render = directory / "quality_reference_render.png"
        test_render = directory / "quality_test_render.png"
        flip_error = directory / "quality_flip_error.png"
        validity = directory / "validity.json"
        provenance = directory / "run_provenance.json"
        uv.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        paper.write_text(
            json.dumps(paper_document, indent=2) + "\n", encoding="utf-8"
        )
        visual_probe_count += 1
        probe_document = probe_surface_quality_metrics(
            reference,
            uv,
            padding=2,
            pixels_per_degree=67.0,
            maximum_sae_rgb255=(
                targets["sae_rgb255"] + tolerances["sae_rgb255"]
            ),
        )
        if (
            float(probe_document["sae_rgb255"])
            > targets["sae_rgb255"] + tolerances["sae_rgb255"]
            or float(probe_document["flip_mean"])
            > targets["flip_mean"] + tolerances["flip_mean"]
        ):
            continue
        quality_document = evaluate_surface_metrics(
            mesh,
            uv,
            input_resolution=input_resolution,
            input_texture_texels=input_texture_texels,
            source_texture_path=source_texture,
            repeat_manifest_path=repeat_manifest,
            sae_samples=sae_samples,
            render_size=quality_render_size,
            pixels_per_degree=67.0,
            padding=2,
            atlas_output=quality_atlas,
            reference_render_output=reference_render,
            test_render_output=test_render,
            flip_output=flip_error,
            reference_cache=reference,
            precomputed_unique_covered_pixels=covered,
        )
        document["axis_density_repair"][
            "precomputed_unique_covered_pixels"
        ] = covered
        quality_document["storage"]["unique_covered_pixels"] = covered
        quality_document["storage"]["occupancy"] = occupancy
        quality.write_text(
            json.dumps(quality_document, indent=2) + "\n", encoding="utf-8"
        )
        transform = document["axis_density_repair"]
        validity_document = {
            "valid": True,
            "certificate": (
                "positive global diagonal pixel-space transform of a valid "
                "source atlas; no axis shrinks, so orientation, injectivity, "
                "inter-chart separation, and gutter are preserved"
            ),
            "source_uv": str(source_uv.resolve()),
            "source_uv_sha256": sha256(source_uv),
            "transform": transform,
            "degenerate_3d_count": 0,
            "degenerate_uv_count": 0,
            "geometric_self_overlap_pair_count": 0,
            "flip_free": True,
            "raster_valid": True,
            "inter_chart_overlap_pixels": 0,
            "out_of_bounds_pixels": 0,
            "minimum_gutter_px_lower_bound": int(
                source.get("minimum_gutter_px", gutter)
            ),
        }
        validity.write_text(
            json.dumps(validity_document, indent=2) + "\n", encoding="utf-8"
        )
        provenance_document = {
            "schema_version": 1,
            "generator": "axis_density_repair_candidates",
            "source_method_id": source_id,
            "source_uv_sha256": sha256(source_uv),
            "mesh_sha256": sha256(mesh),
            "source_texture_sha256": (
                sha256(source_texture) if source_texture is not None else None
            ),
            "transform": transform,
            "implementations": implementation_fingerprints,
        }
        provenance.write_text(
            json.dumps(provenance_document, indent=2) + "\n",
            encoding="utf-8",
        )
        storage = quality_document["storage"]
        texture_texels = int(storage["output_texture_texels"])
        elapsed = time.perf_counter() - search_started
        candidate = copy.deepcopy(source)
        candidate.update(
            {
                "id": candidate_id,
                "label": (
                    "SharedAtlas multi-oracle subpixel density repair "
                    f"({source_id}, {axis}, "
                    f"{step}/{AXIS_DENSITY_REPAIR_STEPS} texel)"
                ),
                "classification": "ours_improved",
                "ranking_comparable": False,
                "comparison_scope": "internal_quality_candidate",
                "quality_guard_candidate": True,
                "status": "ok",
                "l2_stretch": float(paper_document["l2_stretch"]),
                "linf_stretch": float(paper_document["linf_stretch"]),
                "adaptive_chart_scales": bool(
                    source.get("adaptive_chart_scales", False)
                ),
                "axis_density_repair": transform,
                "maximum_chart_texel_scale": base_density
                + step / AXIS_DENSITY_REPAIR_STEPS,
                "occupancy": float(storage["occupancy"]),
                "atlas_width": int(document["atlas_width"]),
                "atlas_height": int(document["atlas_height"]),
                "cropped_occupancy": float(storage["occupancy"]),
                "cropped_atlas_width": int(document["atlas_width"]),
                "cropped_atlas_height": int(document["atlas_height"]),
                "texture_texels": texture_texels,
                "texture_texel_ratio": float(
                    storage["output_to_input_texel_ratio"]
                ),
                "compression_ratio": 1.0
                - float(storage["output_to_input_texel_ratio"]),
                "cropped_texture_texels": texture_texels,
                "cropped_texture_texel_ratio": float(
                    storage["output_to_input_texel_ratio"]
                ),
                "texture_uncompressed_rgb8_bytes": int(
                    storage["output_uncompressed_rgb8_bytes"]
                ),
                "texture_png_bytes": int(storage["encoded_png_bytes"]),
                "sae_rgb255": float(quality_document["sae"]["sae_rgb255"]),
                "flip_mean": float(quality_document["flip"]["mean"]),
                "flip_count": int(paper_document["flip_count"]),
                "atlas": str(quality_atlas.resolve()),
                "quality_metrics": str(quality.resolve()),
                "provenance": str(provenance.resolve()),
                "validity": str(validity.resolve()),
                "elapsed_seconds": elapsed,
            }
        )
        candidates.append(candidate)
        quality_pass, storage_pass = dominance_guard_checks(methods, candidate)
        if quality_pass and storage_pass:
            print(
                "texture-size axis repair: executed "
                f"{visual_probe_count} visual probes",
                flush=True,
            )
            return candidates
    print(
        f"texture-size axis repair: executed {visual_probe_count} visual probes",
        flush=True,
    )
    return candidates


def fixed_budget_axis_density_repair_candidates(
    asset_directory: Path,
    methods: list[dict[str, Any]],
    mesh: Path,
    repeat_manifest: Path | None,
    *,
    input_resolution: int,
    input_texture_texels: int,
    source_texture: Path | None,
    sae_samples: int,
    quality_render_size: int,
    implementation_fingerprints: dict[str, str],
) -> list[dict[str, Any]]:
    """Use slack axes to repair a strict fixed-budget guard miss.

    Every source is already a valid fixed-chart atlas.  A positive diagonal
    pixel-space transform can consume unused width and/or height without
    changing topology, shrinking a gutter, or leaving the declared canvas.
    The search finds the first Sander-feasible 1/64-texel step and also probes
    the densest feasible step, then evaluates frozen subpixel phases with the
    full visual and occupancy guard.  The fixed canvas, not the cropped helper
    image, remains the reported allocation.
    """
    targets = quality_guard_targets(methods)
    baselines = [
        method
        for method in methods
        if method.get("id") in EXECUTED_BASELINE_IDS
        and method.get("status") == "ok"
        and all(key in method for key in QUALITY_GUARD_KEYS)
        and "occupancy" in method
    ]
    if targets is None or not baselines:
        return []
    minimum_occupancy = max(float(method["occupancy"]) for method in baselines)
    invalidity_keys = (
        "flip_count",
        "degenerate_3d_count",
        "degenerate_uv_count",
        "geometric_self_overlap_pair_count",
        "inter_chart_overlap_pixels",
        "out_of_bounds_pixels",
    )
    source_ids = {
        *EXECUTED_BASELINE_IDS,
        "sharedatlas_8start",
        "sharedatlas_8start_no_rotation",
        "sharedatlas_chameleon_locked_repack",
        "sharedatlas_fastatlas_locked_repack",
        "sharedatlas_8start_free",
    }

    from sharedatlas.paper_l2_stretch import load_obj_face_uvs
    from sharedatlas.paper_surface_metrics import (
        evaluate_surface_metrics,
        prepare_surface_reference,
        probe_surface_quality_metrics,
        rasterized_covered_pixel_count,
    )
    import numpy as np

    tolerances = {
        "l2_stretch": SANDER_REPORTING_EQUALITY_TOLERANCE,
        "linf_stretch": SANDER_REPORTING_EQUALITY_TOLERANCE,
        "sae_rgb255": 1e-6,
        "flip_mean": FLIP_EQUIVALENCE_TOLERANCE,
    }

    def guard_pass(candidate: dict[str, Any]) -> bool:
        return (
            float(candidate["occupancy"]) + 1e-12 >= minimum_occupancy
            and all(
                _quality_value(key, candidate[key])
                <= targets[key] + tolerances[key]
                for key in QUALITY_GUARD_KEYS
            )
        )

    sources: list[
        tuple[str, dict[str, Any], Path, dict[str, Any], float]
    ] = []
    seen_uv_hashes: set[str] = set()
    for method in methods:
        method_id = str(method.get("id", ""))
        if method_id not in source_ids or method.get("status") != "ok":
            continue
        if any(int(method.get(key, 0)) != 0 for key in invalidity_keys):
            continue
        source_uv = asset_directory / method_id / "uv.json"
        base_density = float(method.get("maximum_chart_texel_scale", 0.0))
        if not source_uv.is_file() or base_density <= 0.0:
            continue
        source_hash = sha256(source_uv)
        if source_hash in seen_uv_hashes:
            continue
        seen_uv_hashes.add(source_hash)
        sources.append(
            (method_id, method, source_uv, load_json(source_uv), base_density)
        )
    if not sources:
        return []

    def source_gap(
        item: tuple[str, dict[str, Any], Path, dict[str, Any], float]
    ) -> tuple[float, ...]:
        source = item[1]
        violations = [
            max(
                0.0,
                _quality_value(key, source[key])
                - targets[key]
                - tolerances[key],
            )
            / tolerances[key]
            for key in QUALITY_GUARD_KEYS
        ]
        occupancy_violation = max(
            0.0,
            minimum_occupancy - float(source.get("occupancy", 0.0)),
        ) / 1e-6
        return (
            float(sum(value > 0.0 for value in violations))
            + float(occupancy_violation > 0.0),
            sum(violations) + occupancy_violation,
            -float(source.get("occupancy", 0.0)),
            str(item[0]),
        )

    sources.sort(key=source_gap)
    input_faces = load_obj_face_uvs(mesh)
    input_uv_array = np.asarray(input_faces, dtype=np.float64) * input_resolution
    input_u1 = input_uv_array[:, 1, :] - input_uv_array[:, 0, :]
    input_u2 = input_uv_array[:, 2, :] - input_uv_array[:, 0, :]
    input_det = input_u1[:, 0] * input_u2[:, 1] - input_u1[:, 1] * input_u2[:, 0]
    input_area = 0.5 * np.abs(input_det)
    specs: list[
        tuple[
            str,
            dict[str, Any],
            Path,
            dict[str, Any],
            float,
            str,
            int,
            dict[str, Any],
        ]
    ] = []

    for source_id, source, source_uv, source_document, base_density in sources:
        source_width = int(source_document["atlas_width"])
        source_height = int(source_document["atlas_height"])
        source_points = np.asarray(
            [uv for face in source_document["faces"] for uv in face["uv"]],
            dtype=np.float64,
        )
        source_points[:, 0] *= source_width
        source_points[:, 1] *= source_height
        extent_x = float(np.ptp(source_points[:, 0]))
        extent_y = float(np.ptp(source_points[:, 1]))
        packed_by_face = {
            int(face["face"]): face["uv"] for face in source_document["faces"]
        }
        packed_uv_array = np.asarray(
            [packed_by_face[index] for index in range(len(input_faces))],
            dtype=np.float64,
        )
        packed_uv_array[:, :, 0] *= source_width
        packed_uv_array[:, :, 1] *= source_height
        packed_p1 = packed_uv_array[:, 1, :] - packed_uv_array[:, 0, :]
        packed_p2 = packed_uv_array[:, 2, :] - packed_uv_array[:, 0, :]
        packed_det = (
            packed_p1[:, 0] * packed_p2[:, 1]
            - packed_p1[:, 1] * packed_p2[:, 0]
        )
        valid_faces = (input_area > 1e-14) & (np.abs(packed_det) > 1e-14)
        if not bool(np.any(valid_faces)):
            continue
        inverse_p00 = packed_p2[:, 1] / packed_det
        inverse_p01 = -packed_p2[:, 0] / packed_det
        inverse_p10 = -packed_p1[:, 1] / packed_det
        inverse_p11 = packed_p1[:, 0] / packed_det
        source_j00 = input_u1[:, 0] * inverse_p00 + input_u2[:, 0] * inverse_p10
        source_j01 = input_u1[:, 0] * inverse_p01 + input_u2[:, 0] * inverse_p11
        source_j10 = input_u1[:, 1] * inverse_p00 + input_u2[:, 1] * inverse_p10
        source_j11 = input_u1[:, 1] * inverse_p01 + input_u2[:, 1] * inverse_p11
        total_input_area = float(np.sum(input_area[valid_faces]))

        def paper_for_scales(scale_x: float, scale_y: float) -> dict[str, Any]:
            j00 = source_j00[valid_faces] / scale_x
            j10 = source_j10[valid_faces] / scale_x
            j01 = source_j01[valid_faces] / scale_y
            j11 = source_j11[valid_faces] / scale_y
            frobenius_squared = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11
            triangle_l2_squared = 0.5 * frobenius_squared
            determinant_squared = (j00 * j11 - j01 * j10) ** 2
            discriminant = np.maximum(
                0.0,
                frobenius_squared * frobenius_squared
                - 4.0 * determinant_squared,
            )
            sigma_max = np.sqrt(
                np.maximum(
                    0.0,
                    0.5 * (frobenius_squared + np.sqrt(discriminant)),
                )
            )
            return {
                "metric": "Sander stretch between packed and input chart triangles",
                "reference": "Sander et al. 2001; used by FastAtlas and TABI",
                "lower_is_better": True,
                "ideal": 1.0,
                "l2_stretch": math.sqrt(
                    float(
                        np.sum(
                            triangle_l2_squared * input_area[valid_faces]
                        )
                    )
                    / total_input_area
                ),
                "linf_stretch": float(np.max(sigma_max)),
                "input_resolution": input_resolution,
                "packed_atlas_width": source_width,
                "packed_atlas_height": source_height,
                "input_face_count": len(input_faces),
                "evaluated_face_count": int(np.count_nonzero(valid_faces)),
                "degenerate_face_count": int(
                    len(input_faces) - np.count_nonzero(valid_faces)
                ),
                "flip_count": int(
                    np.count_nonzero(
                        (input_det[valid_faces] * packed_det[valid_faces]) < 0.0
                    )
                ),
            }
        for axis in ("x", "y", "xy"):
            if (
                axis == "x"
                and math.ceil(extent_y - 1e-9) > input_resolution
            ) or (
                axis == "y"
                and math.ceil(extent_x - 1e-9) > input_resolution
            ):
                continue

            def document_at(step: int) -> dict[str, Any]:
                return axis_scaled_uv_document(
                    source_document,
                    axis=axis,
                    density_increment=step / AXIS_DENSITY_REPAIR_STEPS,
                    base_density=base_density,
                    padding=0.0,
                )

            # Derive the greatest 1/64-texel expansion directly from the
            # continuous source bounds. Rebuilding a large UV document for a
            # second binary search was unnecessary and made guard misses much
            # more expensive than the actual visual evaluations.
            scale_limits = []
            if axis in {"x", "xy"}:
                scale_limits.append(input_resolution / extent_x)
            if axis in {"y", "xy"}:
                scale_limits.append(input_resolution / extent_y)
            maximum_scale = min(scale_limits)
            maximum_step = max(
                0,
                math.floor(
                    (maximum_scale - 1.0)
                    * base_density
                    * AXIS_DENSITY_REPAIR_STEPS
                    - 1e-7
                ),
            )
            maximum_document: dict[str, Any] | None = None
            for _ in range(4):
                maximum_document = document_at(maximum_step)
                if (
                    int(maximum_document["atlas_width"]) <= input_resolution
                    and int(maximum_document["atlas_height"]) <= input_resolution
                ):
                    break
                if maximum_step == 0:
                    maximum_document = None
                    break
                maximum_step -= 1
            if maximum_document is None or (
                int(maximum_document["atlas_width"]) > input_resolution
                or int(maximum_document["atlas_height"]) > input_resolution
            ):
                continue

            def paper_at(step: int) -> dict[str, Any]:
                scale = 1.0 + (
                    step
                    / AXIS_DENSITY_REPAIR_STEPS
                    / base_density
                )
                return paper_for_scales(
                    scale if axis in {"x", "xy"} else 1.0,
                    scale if axis in {"y", "xy"} else 1.0,
                )

            def stretch_pass(paper: dict[str, Any]) -> bool:
                return (
                    _quality_value("l2_stretch", paper["l2_stretch"])
                    <= targets["l2_stretch"]
                    + SANDER_REPORTING_EQUALITY_TOLERANCE
                    and _quality_value("linf_stretch", paper["linf_stretch"])
                    <= targets["linf_stretch"]
                    + SANDER_REPORTING_EQUALITY_TOLERANCE
                )

            maximum_paper = paper_at(maximum_step)
            if not stretch_pass(maximum_paper):
                continue
            zero_paper = paper_at(0)
            first = 0
            if not stretch_pass(zero_paper):
                last = maximum_step
                while first < last:
                    middle = (first + last) // 2
                    if stretch_pass(paper_at(middle)):
                        last = middle
                    else:
                        first = middle + 1
            # In fixed-budget mode the useful repair is normally the *smallest*
            # expansion that reaches the best baseline occupancy.  Probing only
            # the stretch boundary and the geometric maximum needlessly changed
            # sampling more than required, and could miss the narrow rasterized
            # occupancy crossing between them.
            source_occupancy = max(float(source.get("occupancy", 0.0)), 1e-12)
            required_area_scale = minimum_occupancy / source_occupancy
            required_axis_scale = (
                math.sqrt(required_area_scale)
                if axis == "xy"
                else required_area_scale
            )
            required_step = math.ceil(
                max(0.0, required_axis_scale - 1.0)
                * base_density
                * AXIS_DENSITY_REPAIR_STEPS
                - 1e-9
            )
            selected_steps = {first, maximum_step}
            for occupancy_step in range(required_step, required_step + 3):
                if 0 <= occupancy_step <= maximum_step:
                    occupancy_paper = paper_at(occupancy_step)
                    if stretch_pass(occupancy_paper):
                        selected_steps.add(occupancy_step)
            for step in selected_steps:
                specs.append(
                    (
                        source_id,
                        source,
                        source_uv,
                        source_document,
                        base_density,
                        axis,
                        step,
                        paper_at(step),
                    )
                )
    if not specs:
        return []

    # Try the layouts already closest to the visual envelope first, then the
    # smallest predicted occupancy crossing.  This changes search order only;
    # acceptance still uses exact SAE, FLIP, raster occupancy, and Sander values.
    def fixed_probe_priority(
        spec: tuple[
            str,
            dict[str, Any],
            Path,
            dict[str, Any],
            float,
            str,
            int,
            dict[str, Any],
        ],
    ) -> tuple[float, ...]:
        source = spec[1]
        base_density = spec[4]
        axis = spec[5]
        step = spec[6]
        scale = 1.0 + step / AXIS_DENSITY_REPAIR_STEPS / base_density
        predicted_occupancy = float(source.get("occupancy", 0.0)) * (
            scale * scale if axis == "xy" else scale
        )
        visual_relative_gaps = [
            max(
                0.0,
                _quality_value(key, source[key]) - targets[key],
            )
            / max(abs(targets[key]), 1e-12)
            for key in ("sae_rgb255", "flip_mean")
        ]
        return (
            float(sum(gap > 0.0 for gap in visual_relative_gaps)),
            sum(visual_relative_gaps),
            float(predicted_occupancy + 1e-12 < minimum_occupancy),
            abs(predicted_occupancy - minimum_occupancy),
            float(step),
        )

    specs.sort(key=fixed_probe_priority)

    print(
        f"fixed-budget slack-axis repair: {len(sources)} unique sources, "
        f"{len(specs)} stretch-feasible probes",
        flush=True,
    )
    reference = prepare_surface_reference(
        mesh,
        repeat_manifest,
        sae_samples,
        quality_render_size,
        source_texture,
    )
    print("fixed-budget slack-axis repair: reference prepared", flush=True)
    candidates: list[dict[str, Any]] = []
    search_started = time.perf_counter()
    for (
        source_id,
        source,
        source_uv,
        source_document,
        base_density,
        axis,
        step,
        paper_document,
    ) in specs:
        scale = 1.0 + step / AXIS_DENSITY_REPAIR_STEPS / base_density
        predicted_occupancy = float(source.get("occupancy", 0.0)) * (
            scale * scale if axis == "xy" else scale
        )
        # Subpixel phase changes only raster boundary coverage.  It cannot
        # plausibly close a one-percent canvas-area deficit, so avoid dozens of
        # full FLIP renders for probes that remain geometrically too sparse.
        # The one-percentage-point allowance is deliberately conservative for
        # fragmented atlases with long raster boundaries.
        if predicted_occupancy + 0.01 < minimum_occupancy:
            continue
        origin = axis_scaled_uv_document(
            source_document,
            axis=axis,
            density_increment=step / AXIS_DENSITY_REPAIR_STEPS,
            base_density=base_density,
            padding=0.0,
        )
        transform = origin["axis_density_repair"]
        slack_x = float(transform["available_phase_interval_x_px"][1])
        slack_y = float(transform["available_phase_interval_y_px"][1])
        phase_pairs = [
            (phase_x, phase_y)
            for phase_x, phase_y in subpixel_phase_pairs(tuple(range(1, 17)))
            if phase_x >= 0.0
            and phase_y >= 0.0
            and phase_x <= slack_x + 1e-12
            and phase_y <= slack_y + 1e-12
        ]
        for phase_x, phase_y in phase_pairs:
            document = axis_scaled_uv_document(
                source_document,
                axis=axis,
                density_increment=step / AXIS_DENSITY_REPAIR_STEPS,
                base_density=base_density,
                padding=0.0,
                phase_x=phase_x,
                phase_y=phase_y,
            )
            transform = document["axis_density_repair"]
            uv_faces = np.asarray(
                [face["uv"] for face in document["faces"]], dtype=np.float64
            )
            covered = rasterized_covered_pixel_count(
                uv_faces,
                int(document["atlas_width"]),
                int(document["atlas_height"]),
            )
            fixed_occupancy = covered / float(
                input_resolution * input_resolution
            )
            if fixed_occupancy + 1e-12 < minimum_occupancy:
                continue
            candidate_id = (
                f"sharedatlas_fixed_axis_density_{source_id}_{axis}_"
                f"{step:06d}of{AXIS_DENSITY_REPAIR_STEPS}_"
                f"px{phase_x:+.5f}_py{phase_y:+.5f}"
            )
            candidate_id = (
                candidate_id.replace("+", "p")
                .replace("-", "m")
                .replace(".", "d")
            )
            directory = asset_directory / candidate_id
            directory.mkdir(parents=True, exist_ok=True)
            uv = directory / "uv.json"
            paper = directory / "paper_metrics.json"
            quality = directory / "quality_metrics.json"
            quality_atlas = directory / "quality_atlas.png"
            reference_render = directory / "quality_reference_render.png"
            test_render = directory / "quality_test_render.png"
            flip_error = directory / "quality_flip_error.png"
            validity = directory / "validity.json"
            provenance = directory / "run_provenance.json"
            uv.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
            paper.write_text(
                json.dumps(paper_document, indent=2) + "\n", encoding="utf-8"
            )
            candidate_started = time.perf_counter()
            probe_document = probe_surface_quality_metrics(
                reference,
                uv,
                padding=2,
                pixels_per_degree=67.0,
                maximum_sae_rgb255=(
                    targets["sae_rgb255"] + tolerances["sae_rgb255"]
                ),
            )
            if (
                float(probe_document["sae_rgb255"])
                > targets["sae_rgb255"] + tolerances["sae_rgb255"]
                or float(probe_document["flip_mean"])
                > targets["flip_mean"] + tolerances["flip_mean"]
            ):
                continue
            quality_document = evaluate_surface_metrics(
                mesh,
                uv,
                input_resolution=input_resolution,
                input_texture_texels=input_texture_texels,
                source_texture_path=source_texture,
                repeat_manifest_path=repeat_manifest,
                sae_samples=sae_samples,
                render_size=quality_render_size,
                pixels_per_degree=67.0,
                padding=2,
                atlas_output=quality_atlas,
                reference_render_output=reference_render,
                test_render_output=test_render,
                flip_output=flip_error,
                reference_cache=reference,
                precomputed_unique_covered_pixels=covered,
            )
            transform["precomputed_unique_covered_pixels"] = covered
            quality_document["storage"]["unique_covered_pixels"] = covered
            quality_document["storage"]["occupancy"] = covered / float(
                int(document["atlas_width"]) * int(document["atlas_height"])
            )
            quality.write_text(
                json.dumps(quality_document, indent=2) + "\n", encoding="utf-8"
            )
            validity_document = {
                "valid": True,
                "certificate": (
                    "positive non-shrinking global diagonal transform of a "
                    "valid fixed-budget atlas; orientation, injectivity, "
                    "inter-chart separation, and gutter are preserved"
                ),
                "source_uv": str(source_uv.resolve()),
                "source_uv_sha256": sha256(source_uv),
                "transform": transform,
                "degenerate_3d_count": 0,
                "degenerate_uv_count": 0,
                "geometric_self_overlap_pair_count": 0,
                "flip_free": True,
                "raster_valid": True,
                "inter_chart_overlap_pixels": 0,
                "out_of_bounds_pixels": 0,
                "minimum_gutter_px_lower_bound": int(
                    source.get("minimum_gutter_px", 0)
                ),
            }
            validity.write_text(
                json.dumps(validity_document, indent=2) + "\n", encoding="utf-8"
            )
            provenance_document = {
                "schema_version": 1,
                "generator": "fixed_budget_axis_density_repair_candidates",
                "source_method_id": source_id,
                "source_uv_sha256": sha256(source_uv),
                "mesh_sha256": sha256(mesh),
                "source_texture_sha256": (
                    sha256(source_texture) if source_texture is not None else None
                ),
                "transform": transform,
                "implementations": implementation_fingerprints,
            }
            provenance.write_text(
                json.dumps(provenance_document, indent=2) + "\n",
                encoding="utf-8",
            )
            storage = quality_document["storage"]
            cropped_texels = int(storage["output_texture_texels"])
            candidate_seconds = time.perf_counter() - candidate_started
            candidate = copy.deepcopy(source)
            candidate.update(
                {
                    "id": candidate_id,
                    "label": (
                        "SharedAtlas fixed-budget slack-axis density repair "
                        f"({source_id}, {axis}, "
                        f"{step}/{AXIS_DENSITY_REPAIR_STEPS} texel)"
                    ),
                    "classification": "ours_improved",
                    "ranking_comparable": False,
                    "comparison_scope": "internal_quality_candidate",
                    "quality_guard_candidate": True,
                    "status": "ok",
                    "l2_stretch": float(paper_document["l2_stretch"]),
                    "linf_stretch": float(paper_document["linf_stretch"]),
                    "axis_density_repair": transform,
                    "adaptive_chart_scales": True,
                    "minimum_chart_texel_scale": base_density,
                    "maximum_chart_texel_scale": base_density
                    + step / AXIS_DENSITY_REPAIR_STEPS,
                    "occupancy": fixed_occupancy,
                    "atlas_width": input_resolution,
                    "atlas_height": input_resolution,
                    "cropped_occupancy": float(storage["occupancy"]),
                    "cropped_atlas_width": int(document["atlas_width"]),
                    "cropped_atlas_height": int(document["atlas_height"]),
                    "texture_texels": input_resolution * input_resolution,
                    "texture_texel_ratio": (
                        input_resolution * input_resolution
                    )
                    / float(input_texture_texels),
                    "compression_ratio": 1.0
                    - (input_resolution * input_resolution)
                    / float(input_texture_texels),
                    "cropped_texture_texels": cropped_texels,
                    "cropped_texture_texel_ratio": float(
                        storage["output_to_input_texel_ratio"]
                    ),
                    "texture_uncompressed_rgb8_bytes": int(
                        storage["output_uncompressed_rgb8_bytes"]
                    ),
                    "texture_png_bytes": int(storage["encoded_png_bytes"]),
                    "sae_rgb255": float(quality_document["sae"]["sae_rgb255"]),
                    "flip_mean": float(quality_document["flip"]["mean"]),
                    "flip_count": int(paper_document["flip_count"]),
                    "atlas": str(quality_atlas.resolve()),
                    "quality_metrics": str(quality.resolve()),
                    "validity": str(validity.resolve()),
                    "provenance": str(provenance.resolve()),
                    "runtime_seconds": candidate_seconds,
                    "total_time_ms": 1000.0 * candidate_seconds,
                    "elapsed_seconds": time.perf_counter() - search_started,
                }
            )
            candidates.append(candidate)
            if guard_pass(candidate):
                return candidates
    return candidates


def similarity_density_repair_candidates(
    asset_directory: Path,
    methods: list[dict[str, Any]],
    mesh: Path,
    repeat_manifest: Path | None,
    *,
    input_resolution: int,
    input_texture_texels: int,
    source_texture: Path | None,
    sae_samples: int,
    quality_render_size: int,
    gutter: int,
    implementation_fingerprints: dict[str, str],
) -> list[dict[str, Any]]:
    """Repair a guard miss with a small non-shrinking similarity search.

    A small global rotation can exchange bounding-box width for height while a
    uniform scale repairs Sander stretch. The transform applies to the whole
    valid atlas, so it cannot create flips, overlap, or smaller gutters.
    """
    targets = quality_guard_targets(methods)
    baselines = [
        method
        for method in methods
        if method.get("id") in EXECUTED_BASELINE_IDS
        and method.get("status") == "ok"
        and "texture_texels" in method
        and "occupancy" in method
    ]
    if targets is None or not baselines:
        return []
    maximum_texels = min(int(method["texture_texels"]) for method in baselines)
    minimum_occupancy = max(float(method["occupancy"]) for method in baselines)
    invalidity_keys = (
        "flip_count",
        "degenerate_3d_count",
        "degenerate_uv_count",
        "geometric_self_overlap_pair_count",
        "inter_chart_overlap_pixels",
        "out_of_bounds_pixels",
    )
    repair_source_ids = {
        *EXECUTED_BASELINE_IDS,
        "sharedatlas_8start",
        "sharedatlas_8start_no_rotation",
        "sharedatlas_chameleon_locked_repack",
        "sharedatlas_fastatlas_locked_repack",
        "sharedatlas_8start_free",
        "sharedatlas_8start_adaptive",
        "sharedatlas_8start_free_adaptive",
    }

    from sharedatlas.paper_l2_stretch import load_obj_face_uvs, l2_stretch
    from sharedatlas.paper_surface_metrics import (
        evaluate_surface_metrics,
        prepare_surface_reference,
        probe_surface_quality_metrics,
        rasterized_covered_pixel_count,
    )
    import numpy as np

    sources: list[
        tuple[str, dict[str, Any], Path, dict[str, Any], float]
    ] = []
    seen_uv_hashes: set[str] = set()
    for method in methods:
        method_id = str(method.get("id", ""))
        if method_id not in repair_source_ids or method.get("status") != "ok":
            continue
        if not all(key in method for key in ("l2_stretch", "linf_stretch")):
            continue
        if any(int(method.get(key, 0)) != 0 for key in invalidity_keys):
            continue
        source_uv = asset_directory / method_id / "uv.json"
        base_density = float(method.get("maximum_chart_texel_scale", 0.0))
        if not source_uv.is_file() or base_density <= 0.0:
            continue
        source_hash = sha256(source_uv)
        if source_hash in seen_uv_hashes:
            continue
        seen_uv_hashes.add(source_hash)
        sources.append(
            (method_id, method, source_uv, load_json(source_uv), base_density)
        )
    if not sources:
        return []

    # The angle grid is frozen and deliberately local: it repairs crop aspect
    # ratio without turning this certificate into another unconstrained packer.
    angles = [angle_step / 200.0 for angle_step in range(-400, 401)]
    angle_radians = np.radians(np.asarray(angles, dtype=np.float64))
    specs: list[
        tuple[
            str,
            dict[str, Any],
            Path,
            dict[str, Any],
            float,
            int,
            float,
            int,
            int,
            int,
        ]
    ] = []

    def convex_hull(points: Any) -> Any:
        """Return the exact 2-D convex hull used for rotated extent queries."""
        unique = np.unique(np.asarray(points, dtype=np.float64), axis=0)
        if len(unique) <= 2:
            return unique

        def cross(origin: Any, left: Any, right: Any) -> float:
            return float(
                (left[0] - origin[0]) * (right[1] - origin[1])
                - (left[1] - origin[1]) * (right[0] - origin[0])
            )

        lower: list[Any] = []
        for point in unique:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0.0:
                lower.pop()
            lower.append(point)
        upper: list[Any] = []
        for point in reversed(unique):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0.0:
                upper.pop()
            upper.append(point)
        return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)

    for source_id, source, source_uv, source_document, base_density in sources:
        width = int(source_document["atlas_width"])
        height = int(source_document["atlas_height"])
        points = np.asarray(
            [uv for face in source_document["faces"] for uv in face["uv"]],
            dtype=np.float64,
        )
        points[:, 0] *= width
        points[:, 1] *= height
        bounds_points = convex_hull(points)
        feasible: list[tuple[int, float, int, int, int]] = []
        stretch_limit_l2 = (
            targets["l2_stretch"] + SANDER_REPORTING_EQUALITY_TOLERANCE
        )
        stretch_limit_linf = (
            targets["linf_stretch"] + SANDER_REPORTING_EQUALITY_TOLERANCE
        )
        required_scale = max(
            1.0,
            _quality_value("l2_stretch", source["l2_stretch"])
            / stretch_limit_l2,
            _quality_value("linf_stretch", source["linf_stretch"])
            / stretch_limit_linf,
        )
        required_step = max(
            0,
            math.ceil(
                (required_scale - 1.0)
                * base_density
                * AXIS_DENSITY_REPAIR_STEPS
                - 1e-12
            ),
        )
        final_step = (
            SIMILARITY_MAX_DENSITY_INCREMENT_TEXELS
            * AXIS_DENSITY_REPAIR_STEPS
        )
        extent_x_values: list[float] = []
        extent_y_values: list[float] = []
        # Vectorize rotated bounding-box queries in bounded chunks.  The convex
        # hull is exact for every direction; chunking avoids both the Python
        # per-angle overhead and an unbounded angles-by-vertices allocation.
        for angle_start in range(0, len(angles), 64):
            chunk = angle_radians[angle_start : angle_start + 64]
            cosine = np.cos(chunk)[:, None]
            sine = np.sin(chunk)[:, None]
            rotated_x = (
                cosine * bounds_points[None, :, 0]
                - sine * bounds_points[None, :, 1]
            )
            rotated_y = (
                sine * bounds_points[None, :, 0]
                + cosine * bounds_points[None, :, 1]
            )
            extent_x_values.extend(np.ptp(rotated_x, axis=1).tolist())
            extent_y_values.extend(np.ptp(rotated_y, axis=1).tolist())
        for angle_degrees, extent_x, extent_y in zip(
            angles, extent_x_values, extent_y_values, strict=True
        ):

            def dimensions(step: int) -> tuple[int, int, int]:
                scale = 1.0 + (
                    step / AXIS_DENSITY_REPAIR_STEPS / base_density
                )
                output_width = math.ceil(extent_x * scale + 2.0 * gutter)
                output_height = math.ceil(extent_y * scale + 2.0 * gutter)
                return (
                    output_width,
                    output_height,
                    output_width * output_height,
                )

            if dimensions(required_step)[2] > maximum_texels:
                continue
            lower = required_step
            upper = final_step
            while lower < upper:
                middle = (lower + upper + 1) // 2
                if dimensions(middle)[2] <= maximum_texels:
                    lower = middle
                else:
                    upper = middle - 1
            maximum_step = lower
            for step in {required_step, maximum_step}:
                output_width, output_height, texture_texels = dimensions(step)
                feasible.append(
                    (
                        step,
                        angle_degrees,
                        output_width,
                        output_height,
                        texture_texels,
                    )
                )
        if not feasible:
            continue
        selected: list[tuple[int, float, int, int, int]] = []
        for key in (
            lambda item: (abs(item[1]), item[4], item[0]),
            lambda item: (item[4], abs(item[1]), item[0]),
            lambda item: (item[0], abs(item[1]), item[4]),
            lambda item: (-item[0], abs(item[1]), item[4]),
        ):
            value = min(feasible, key=key)
            if value not in selected:
                selected.append(value)
        for step, angle_degrees, output_width, output_height, texture_texels in selected:
            specs.append(
                (
                    source_id,
                    source,
                    source_uv,
                    source_document,
                    base_density,
                    step,
                    angle_degrees,
                    output_width,
                    output_height,
                    texture_texels,
                )
            )
    if not specs:
        return []
    print(
        f"texture-size similarity repair: {len(sources)} unique sources, "
        f"{len(specs)} geometric probes",
        flush=True,
    )
    tolerances = {
        "l2_stretch": SANDER_REPORTING_EQUALITY_TOLERANCE,
        "linf_stretch": SANDER_REPORTING_EQUALITY_TOLERANCE,
        "sae_rgb255": 1e-6,
        "flip_mean": FLIP_EQUIVALENCE_TOLERANCE,
    }

    def source_gap(item: tuple[Any, ...]) -> tuple[float, ...]:
        source = item[1]
        violations = [
            max(
                0.0,
                _quality_value(key, source[key])
                - targets[key]
                - tolerances[key],
            )
            / tolerances[key]
            for key in QUALITY_GUARD_KEYS
        ]
        return (
            float(sum(value > 0.0 for value in violations)),
            sum(violations),
            abs(float(item[6])),
            -float(item[5]),
            float(item[9]),
        )

    # Try the source closest to the quality envelope, at its densest admissible
    # state, before lower-storage probes. Every state remains capped by the best
    # baseline allocation, so this ordering cannot create a storage loss.
    specs.sort(key=source_gap)

    phase_pairs = subpixel_phase_pairs(tuple(range(1, 17)))
    input_faces = load_obj_face_uvs(mesh)
    reference = prepare_surface_reference(
        mesh,
        repeat_manifest,
        sae_samples,
        quality_render_size,
        source_texture,
    )
    candidates: list[dict[str, Any]] = []
    search_started = time.perf_counter()
    for (
        source_id,
        source,
        source_uv,
        source_document,
        base_density,
        step,
        angle_degrees,
        _output_width,
        _output_height,
        _texture_texels,
    ) in specs:
        origin = similarity_repaired_uv_document(
            source_document,
            angle_degrees=angle_degrees,
            density_increment=step / AXIS_DENSITY_REPAIR_STEPS,
            base_density=base_density,
            padding=float(gutter),
        )
        paper_document = l2_stretch(input_faces, origin, input_resolution)
        for phase_x, phase_y in phase_pairs:
            document = similarity_repaired_uv_document(
                source_document,
                angle_degrees=angle_degrees,
                density_increment=step / AXIS_DENSITY_REPAIR_STEPS,
                base_density=base_density,
                padding=float(gutter),
                phase_x=phase_x,
                phase_y=phase_y,
            )
            transform = document["similarity_density_repair"]
            uv_faces = np.asarray(
                [face["uv"] for face in document["faces"]], dtype=np.float64
            )
            covered = rasterized_covered_pixel_count(
                uv_faces,
                int(document["atlas_width"]),
                int(document["atlas_height"]),
            )
            occupancy = covered / (
                int(document["atlas_width"])
                * int(document["atlas_height"])
            )
            if occupancy + 1e-12 < minimum_occupancy:
                continue
            candidate_id = (
                f"sharedatlas_similarity_density_{source_id}_"
                f"a{angle_degrees:+.5f}_"
                f"{step:04d}of{AXIS_DENSITY_REPAIR_STEPS}_"
                f"px{phase_x:+.5f}_py{phase_y:+.5f}"
            )
            candidate_id = (
                candidate_id.replace("+", "p")
                .replace("-", "m")
                .replace(".", "d")
            )
            directory = asset_directory / candidate_id
            directory.mkdir(parents=True, exist_ok=True)
            uv = directory / "uv.json"
            paper = directory / "paper_metrics.json"
            quality = directory / "quality_metrics.json"
            quality_atlas = directory / "quality_atlas.png"
            reference_render = directory / "quality_reference_render.png"
            test_render = directory / "quality_test_render.png"
            flip_error = directory / "quality_flip_error.png"
            validity = directory / "validity.json"
            provenance = directory / "run_provenance.json"
            uv.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
            paper.write_text(
                json.dumps(paper_document, indent=2) + "\n", encoding="utf-8"
            )
            probe_document = probe_surface_quality_metrics(
                reference,
                uv,
                padding=2,
                pixels_per_degree=67.0,
                maximum_sae_rgb255=(
                    targets["sae_rgb255"] + tolerances["sae_rgb255"]
                ),
            )
            if (
                float(probe_document["sae_rgb255"])
                > targets["sae_rgb255"] + tolerances["sae_rgb255"]
                or float(probe_document["flip_mean"])
                > targets["flip_mean"] + tolerances["flip_mean"]
            ):
                continue
            quality_document = evaluate_surface_metrics(
                mesh,
                uv,
                input_resolution=input_resolution,
                input_texture_texels=input_texture_texels,
                source_texture_path=source_texture,
                repeat_manifest_path=repeat_manifest,
                sae_samples=sae_samples,
                render_size=quality_render_size,
                pixels_per_degree=67.0,
                padding=2,
                atlas_output=quality_atlas,
                reference_render_output=reference_render,
                test_render_output=test_render,
                flip_output=flip_error,
                reference_cache=reference,
                precomputed_unique_covered_pixels=covered,
            )
            transform["precomputed_unique_covered_pixels"] = covered
            quality_document["storage"]["unique_covered_pixels"] = covered
            quality_document["storage"]["occupancy"] = occupancy
            quality.write_text(
                json.dumps(quality_document, indent=2) + "\n", encoding="utf-8"
            )
            validity_document = {
                "valid": True,
                "certificate": (
                    "positive global non-shrinking similarity transform of a "
                    "valid source atlas; orientation, injectivity, chart "
                    "separation, and gutter are preserved"
                ),
                "source_uv": str(source_uv.resolve()),
                "source_uv_sha256": sha256(source_uv),
                "transform": transform,
                "degenerate_3d_count": 0,
                "degenerate_uv_count": 0,
                "geometric_self_overlap_pair_count": 0,
                "flip_free": True,
                "raster_valid": True,
                "inter_chart_overlap_pixels": 0,
                "out_of_bounds_pixels": 0,
                "minimum_gutter_px_lower_bound": int(
                    source.get("minimum_gutter_px", gutter)
                ),
            }
            validity.write_text(
                json.dumps(validity_document, indent=2) + "\n", encoding="utf-8"
            )
            provenance_document = {
                "schema_version": 1,
                "generator": "similarity_density_repair_candidates",
                "source_method_id": source_id,
                "source_uv_sha256": sha256(source_uv),
                "mesh_sha256": sha256(mesh),
                "source_texture_sha256": (
                    sha256(source_texture) if source_texture is not None else None
                ),
                "transform": transform,
                "implementations": implementation_fingerprints,
            }
            provenance.write_text(
                json.dumps(provenance_document, indent=2) + "\n",
                encoding="utf-8",
            )
            storage = quality_document["storage"]
            texture_texels = int(storage["output_texture_texels"])
            candidate = copy.deepcopy(source)
            candidate.update(
                {
                    "id": candidate_id,
                    "label": (
                        "SharedAtlas local similarity density repair "
                        f"({source_id}, {angle_degrees:+.3f} degrees, "
                        f"{step}/{AXIS_DENSITY_REPAIR_STEPS} texel)"
                    ),
                    "classification": "ours_improved",
                    "ranking_comparable": False,
                    "comparison_scope": "internal_quality_candidate",
                    "quality_guard_candidate": True,
                    "status": "ok",
                    "l2_stretch": float(paper_document["l2_stretch"]),
                    "linf_stretch": float(paper_document["linf_stretch"]),
                    "similarity_density_repair": transform,
                    "maximum_chart_texel_scale": base_density
                    + step / AXIS_DENSITY_REPAIR_STEPS,
                    "occupancy": float(storage["occupancy"]),
                    "atlas_width": int(document["atlas_width"]),
                    "atlas_height": int(document["atlas_height"]),
                    "cropped_occupancy": float(storage["occupancy"]),
                    "cropped_atlas_width": int(document["atlas_width"]),
                    "cropped_atlas_height": int(document["atlas_height"]),
                    "texture_texels": texture_texels,
                    "texture_texel_ratio": float(
                        storage["output_to_input_texel_ratio"]
                    ),
                    "compression_ratio": 1.0
                    - float(storage["output_to_input_texel_ratio"]),
                    "cropped_texture_texels": texture_texels,
                    "cropped_texture_texel_ratio": float(
                        storage["output_to_input_texel_ratio"]
                    ),
                    "texture_uncompressed_rgb8_bytes": int(
                        storage["output_uncompressed_rgb8_bytes"]
                    ),
                    "texture_png_bytes": int(storage["encoded_png_bytes"]),
                    "sae_rgb255": float(quality_document["sae"]["sae_rgb255"]),
                    "flip_mean": float(quality_document["flip"]["mean"]),
                    "flip_count": int(paper_document["flip_count"]),
                    "atlas": str(quality_atlas.resolve()),
                    "quality_metrics": str(quality.resolve()),
                    "validity": str(validity.resolve()),
                    "provenance": str(provenance.resolve()),
                    "elapsed_seconds": time.perf_counter() - search_started,
                }
            )
            candidates.append(candidate)
            quality_pass, storage_pass = dominance_guard_checks(methods, candidate)
            if quality_pass and storage_pass:
                return candidates
    return candidates


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--uvatlas-tool", type=Path, required=True)
    parser.add_argument(
        "--prepared-root",
        type=Path,
        default=repository / "data" / "external" / "partobjaverse_tiny" / "prepared",
    )
    parser.add_argument(
        "--frozen-input-root",
        type=Path,
        help=(
            "Reuse each asset's input/uvatlas.obj and input/uvatlas_physical.obj "
            "from a previous run. This freezes the exact chart decomposition "
            "across equal-budget and equal-quality operating points."
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument(
        "--max-output-dimension",
        type=int,
        default=2048,
        help="Packing canvas limit in texture-size mode; input resolution is unchanged",
    )
    parser.add_argument("--gutter", type=int, default=4)
    parser.add_argument(
        "--protocol",
        choices=("paper-max-quality", "texture-size"),
        default="paper-max-quality",
    )
    parser.add_argument(
        "--texture-scale",
        type=float,
        default=0.50,
        help="Minimum fraction of input linear texel scale in texture-size mode",
    )
    parser.add_argument("--texture-scale-steps", type=int, default=64)
    parser.add_argument("--max-paper-l2", type=float, default=1.55)
    parser.add_argument("--max-paper-linf", type=float, default=3.0)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--sae-samples", type=int, default=200_000)
    parser.add_argument("--quality-render-size", type=int, default=512)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--allow-implementation-update",
        action="store_true",
        help=(
            "Allow a targeted run to merge results from changed code; the "
            "dataset is marked mixed-implementation and not paper-ready"
        ),
    )
    parser.add_argument(
        "--force-input",
        action="store_true",
        help=(
            "Regenerate the common UVAtlas input. By default --force reruns "
            "methods but preserves the frozen common chart artifact."
        ),
    )
    parser.add_argument(
        "--only-method",
        action="append",
        default=[],
        help="Run only the named method ID and merge it into existing results",
    )
    parser.add_argument(
        "--replace-methods",
        action="store_true",
        help=(
            "With --only-method, replace each asset's method table instead "
            "of merging stale rows from earlier chart inputs."
        ),
    )
    parser.add_argument(
        "--only-asset",
        action="append",
        default=[],
        help="Run only the named asset ID and merge it into existing results",
    )
    parser.add_argument(
        "--paper-core",
        action="store_true",
        help=(
            "Run only the predeclared SharedAtlas method, its same-oracle "
            "fixed-chart control, and the three executable SOTA references"
        ),
    )
    parser.add_argument(
        "--independent-pareto",
        action="store_true",
        help=(
            "Run only independently generated method candidates. Do not use "
            "external baseline measurements to select, repair, or synthesize "
            "a SharedAtlas output; compare frozen frontiers afterward with "
            "sharedatlas.pareto_analysis."
        ),
    )
    parser.add_argument(
        "--standalone",
        action="store_true",
        help=(
            "Execute only SharedAtlas's in-tree integer/silhouette candidates. "
            "Do not execute or use xatlas, Chameleon, FastAtlas, or TABI "
            "packing oracles."
        ),
    )
    parser.add_argument(
        "--standalone-carving",
        action="store_true",
        help=(
            "Also evaluate the expensive packing-aware carving frontier from "
            "the standalone original-density layout."
        ),
    )
    args = parser.parse_args()
    if args.standalone:
        args.independent_pareto = True
    if not 0.0 < args.texture_scale <= 1.0:
        parser.error("--texture-scale must be in (0, 1]")
    if args.max_paper_l2 < 1.0 or args.max_paper_linf < 1.0:
        parser.error("paper stretch bounds must be at least 1")
    if args.replace_methods and not args.only_method:
        parser.error("--replace-methods requires at least one --only-method")
    if args.paper_core and args.only_method:
        parser.error("--paper-core and --only-method are mutually exclusive")
    if args.standalone and (args.paper_core or args.only_method):
        parser.error(
            "--standalone cannot be combined with --paper-core or --only-method"
        )
    if args.standalone_carving and not args.standalone:
        parser.error("--standalone-carving requires --standalone")
    if args.max_output_dimension < args.resolution:
        parser.error("--max-output-dimension must be at least --resolution")
    if args.texture_scale_steps <= 0:
        parser.error("--texture-scale-steps must be positive")

    config = load_json(args.config.resolve())
    executable = args.executable.resolve()
    uvatlas = args.uvatlas_tool.resolve()
    prepared_root = args.prepared_root.resolve()
    frozen_input_root = (
        args.frozen_input_root.resolve() if args.frozen_input_root else None
    )
    if frozen_input_root is not None and not frozen_input_root.is_dir():
        raise FileNotFoundError(frozen_input_root)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    dataset_results_path = output / "dataset_results.json"
    for required in (executable, uvatlas):
        if not required.is_file():
            raise FileNotFoundError(required)
    implementation_paths = {
        "sharedatlas_eval": executable,
        "uvatlas_tool": uvatlas,
        "run_sota_dataset": Path(__file__).resolve(),
        "transfer_obj_uv": repository / "python" / "tools" / "transfer_obj_uv.py",
        "paper_l2_stretch": (
            repository / "python" / "sharedatlas" / "paper_l2_stretch.py"
        ),
        "paper_surface_metrics": (
            repository / "python" / "sharedatlas" / "paper_surface_metrics.py"
        ),
        "packing_aware_carving": (
            repository
            / "python"
            / "sharedatlas"
            / "packing_aware_carving.py"
        ),
        "render_textured_model": (
            repository / "python" / "sharedatlas" / "render_textured_model.py"
        ),
        "render_atlas": repository / "python" / "sharedatlas" / "render_atlas.py",
    }
    implementation_fingerprints = {
        name: sha256(path) for name, path in implementation_paths.items()
    }

    environment = dict(os.environ)
    python_root = str((repository / "python").resolve())
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in [python_root, environment.get("PYTHONPATH", "")] if value
    )
    experiment = {
        "protocol": args.protocol,
        "dataset_id": config.get("id", config.get("name", args.config.stem)),
        "dataset_name": config.get("name", config.get("id", args.config.stem)),
        "input_mode": config.get("input_mode", "uvatlas"),
        "input_resolution": args.resolution,
        "frozen_input_root": (
            str(frozen_input_root) if frozen_input_root is not None else None
        ),
        "maximum_output_dimension": args.max_output_dimension,
        "gutter_px": args.gutter,
        "texture_scale": args.texture_scale,
        "texture_scale_steps": args.texture_scale_steps,
        "max_paper_l2": args.max_paper_l2,
        "max_paper_linf": args.max_paper_linf,
        "sae_samples": args.sae_samples,
        "quality_render_size": args.quality_render_size,
        "selection_policy": (
            "standalone_source_bounded_candidates"
            if args.standalone
            else "independent_pareto_candidates"
            if args.independent_pareto
            else "baseline_conditioned_legacy_selector"
        ),
        "standalone_no_external_oracles": args.standalone,
        "standalone_carving": args.standalone_carving,
        "implementation_fingerprints": implementation_fingerprints,
    }
    previous_assets: list[dict[str, Any]] = []
    if args.only_asset and dataset_results_path.is_file():
        previous_document = load_json(dataset_results_path)
        previous_experiment = previous_document.get("experiment")
        if (
            previous_experiment is not None
            and experiment_protocol_key(previous_experiment)
            != experiment_protocol_key(experiment)
        ):
            parser.error(
                "--only-asset cannot merge results produced by different "
                "experiment settings; use a new output directory"
            )
        if (
            previous_experiment is not None
            and result_provenance_key(previous_experiment)
            != result_provenance_key(experiment)
            and not args.allow_implementation_update
        ):
            parser.error(
                "--only-asset detected changed result-producing code; use a new "
                "output directory or explicitly pass --allow-implementation-update"
            )
        if (
            previous_experiment is not None
            and result_provenance_key(previous_experiment)
            != result_provenance_key(experiment)
        ):
            history = list(
                previous_experiment.get(
                    "implementation_fingerprint_history",
                    [previous_experiment.get("implementation_fingerprints", {})],
                )
            )
            current = experiment["implementation_fingerprints"]
            if current not in history:
                history.append(current)
            experiment["implementation_fingerprint_history"] = history
            experiment["mixed_implementation_results"] = True
        previous_assets = previous_document.get("assets", [])

    assets: list[dict[str, Any]] = []
    all_configured_assets = config["assets"]
    configured_assets = all_configured_assets
    if args.only_asset:
        requested_assets = set(args.only_asset)
        configured_assets = [
            asset for asset in configured_assets if asset["id"] in requested_assets
        ]
        missing_assets = requested_assets - {
            asset["id"] for asset in configured_assets
        }
        if missing_assets:
            parser.error(
                "unknown --only-asset value(s): " + ", ".join(sorted(missing_assets))
            )
    for index, configured in enumerate(configured_assets, start=1):
        asset_id = configured["id"]
        label = configured.get("label", asset_id)
        print(f"\n[{index}/{len(configured_assets)}] {label} ({asset_id})", flush=True)
        input_mode = configured.get(
            "input_mode", config.get("input_mode", "uvatlas")
        )
        if input_mode not in {"uvatlas", "source-uv"}:
            raise ValueError(
                f"Unsupported input_mode for {asset_id}: {input_mode}"
            )
        source_obj = (
            resolve_under(prepared_root, configured["mesh"], "mesh")
            if configured.get("mesh")
            else prepared_root / f"{asset_id}.obj"
        )
        if not source_obj.is_file():
            raise FileNotFoundError(source_obj)

        metadata_path = (
            resolve_under(
                prepared_root, configured["metadata"], "metadata"
            )
            if configured.get("metadata")
            else prepared_root / f"{asset_id}.json"
        )
        metadata = (
            load_json(metadata_path)
            if metadata_path.is_file()
            else obj_mesh_metadata(source_obj)
        )
        repeat_path: Path | None
        if configured.get("repeat_manifest"):
            repeat_path = resolve_under(
                prepared_root,
                configured["repeat_manifest"],
                "repeat manifest",
            )
            if not repeat_path.is_file():
                raise FileNotFoundError(repeat_path)
        else:
            legacy_repeat = prepared_root / f"{asset_id}_repeats.json"
            repeat_path = legacy_repeat if legacy_repeat.is_file() else None
        repeats = (
            load_json(repeat_path)
            if repeat_path is not None
            else {"version": 1, "repeat_groups": []}
        )
        asset_input_resolution = int(
            configured.get("input_resolution", args.resolution)
        )
        if asset_input_resolution <= 0:
            raise ValueError(
                f"input_resolution must be positive for {asset_id}"
            )
        asset_input_texture_texels = int(
            configured.get(
                "input_texture_texels",
                asset_input_resolution * asset_input_resolution,
            )
        )
        if asset_input_texture_texels <= 0:
            raise ValueError(
                f"input_texture_texels must be positive for {asset_id}"
            )
        source_texture: Path | None = None
        if configured.get("source_texture"):
            source_texture = resolve_under(
                prepared_root,
                configured["source_texture"],
                "source texture",
            )
            if not source_texture.is_file():
                raise FileNotFoundError(source_texture)
        asset_directory = output / "assets" / asset_id
        input_directory = asset_directory / "input"
        if input_mode == "source-uv":
            if not metadata.get("triangulated", True):
                raise ValueError(
                    f"Source-UV input is not triangulated: {source_obj}"
                )
            if not metadata.get("has_complete_uvs", True):
                raise ValueError(
                    f"Source-UV input has missing face-corner UVs: {source_obj}"
                )
            native_obj = source_obj
            physical_obj = source_obj
        elif frozen_input_root is not None:
            frozen_directory = frozen_input_root / "assets" / asset_id / "input"
            native_obj = frozen_directory / "uvatlas.obj"
            physical_obj = frozen_directory / "uvatlas_physical.obj"
            for frozen_input in (native_obj, physical_obj):
                if not frozen_input.is_file():
                    raise FileNotFoundError(frozen_input)
        else:
            native_obj = input_directory / "uvatlas.obj"
            physical_obj = input_directory / "uvatlas_physical.obj"
            run_if_needed(
                [native_obj],
                [
                    str(uvatlas),
                    "-q",
                    "QUALITY",
                    "-st",
                    "0.16667",
                    "-g",
                    str(args.gutter),
                    "-w",
                    str(args.resolution),
                    "-h",
                    str(args.resolution),
                    "-ft",
                    "obj",
                    "-o",
                    str(native_obj),
                    "-y",
                    str(source_obj),
                ],
                cwd=repository,
                env=environment,
                timeout=args.timeout,
                force=args.force_input,
            )
            run_if_needed(
                [physical_obj],
                [
                    sys.executable,
                    str(repository / "python" / "tools" / "transfer_obj_uv.py"),
                    str(source_obj),
                    str(native_obj),
                    str(physical_obj),
                ],
                cwd=repository,
                env=environment,
                timeout=args.timeout,
                force=args.force_input,
            )
        input_validity = source_parameterization_validity(
            asset_directory,
            physical_obj,
            executable,
            repository=repository,
            environment=environment,
            timeout=args.timeout,
            force=args.force,
            executable_sha256=implementation_fingerprints["sharedatlas_eval"],
        )
        common = [
            str(executable),
            "--mesh",
            str(physical_obj),
            "--resolution",
            str(
                args.max_output_dimension
                if args.protocol == "texture-size"
                else asset_input_resolution
            ),
            "--gutter",
            str(args.gutter),
            "--max-conformal",
            "1000000000",
            "--max-area-stretch",
            "1000000000",
        ]
        if args.protocol == "texture-size":
            common.extend(
                [
                    "--texture-size-protocol",
                    "--input-resolution",
                    str(asset_input_resolution),
                    "--texture-scale",
                    str(args.texture_scale),
                    "--texture-scale-steps",
                    str(args.texture_scale_steps),
                    "--max-paper-l2",
                    str(args.max_paper_l2),
                    "--max-paper-linf",
                    str(args.max_paper_linf),
                ]
            )
        else:
            common.append("--paper-l2-protocol")
        methods = [dict(method) for method in METHODS]
        if repeats.get("repeat_groups"):
            for starts in (4, 8):
                methods.append(
                    {
                        "id": f"sharedatlas_reuse_{starts}start",
                        "label": f"SharedAtlas exact reuse, {starts}-start",
                        "classification": "ours_topology",
                        "ranking_comparable": False,
                        "comparison_scope": "end_to_end_atlas",
                        "controlled_baseline_id": "sharedatlas_8start",
                        "use_repeats": True,
                        "arguments": [
                            "--packing-oracle",
                            "quality-ensemble",
                            "--silhouette-compaction",
                            "--packing-starts",
                            str(starts),
                        ],
                    }
                )
            methods.append(
                {
                    "id": "sharedatlas_selective_reuse",
                    "label": "SharedAtlas selective reuse beam",
                    "classification": "ours_topology",
                    "ranking_comparable": False,
                    "comparison_scope": "end_to_end_atlas",
                    "controlled_baseline_id": "sharedatlas_8start",
                    "use_repeats": True,
                    "optimizer": "beam",
                    "arguments": [
                        "--packing-oracle",
                        "quality-ensemble",
                        "--silhouette-compaction",
                        "--packing-starts",
                        "8",
                        "--pareto-beam",
                        "--disable-merge-decisions",
                        "--disable-final-local",
                        "--beam-width",
                        "8",
                        "--oracle-interval",
                        "2",
                    ],
                }
            )
        else:
            methods.append(
                {
                    "id": "sharedatlas_fixed_quality_guarded",
                    "label": (
                        "SharedAtlas fixed-budget quality-safe rotation ensemble"
                    ),
                    "classification": "ours_improved",
                    "ranking_comparable": True,
                    "comparison_scope": "fixed_chart_control",
                    "selector": "fixed_quality_guarded",
                    "arguments": [],
                }
            )
            if configured.get("merge_orbits"):
                methods.append(
                    {
                        "id": "sharedatlas_joint_beam",
                        "label": "SharedAtlas joint merge + reuse beam",
                        "classification": "ours_topology",
                        "ranking_comparable": False,
                        "comparison_scope": "end_to_end_atlas",
                        "controlled_baseline_id": "sharedatlas_8start",
                        "use_repeats": True,
                        "optimizer": "beam",
                        "candidate_merge_orbits": configured["merge_orbits"],
                        "arguments": [
                            "--packing-oracle",
                            "quality-ensemble",
                            "--silhouette-compaction",
                            "--packing-starts",
                            "8",
                            "--pareto-beam",
                            "--disable-pareto-pruning",
                            "--disable-final-local",
                            "--beam-width",
                            "32",
                            "--oracle-interval",
                            "3",
                        ],
                    }
                )
                methods.append(
                    {
                        "id": "sharedatlas_reuse_merge_8start",
                        "label": "SharedAtlas reuse + synchronized merges",
                        "classification": "ours_topology",
                        "ranking_comparable": False,
                        "comparison_scope": "end_to_end_atlas",
                        "controlled_baseline_id": "sharedatlas_8start",
                        "use_repeats": True,
                        "merge_orbits": configured["merge_orbits"],
                        "arguments": [
                            "--packing-oracle",
                            "quality-ensemble",
                            "--silhouette-compaction",
                            "--packing-starts",
                            "8",
                        ],
                    }
                )
        if args.protocol == "texture-size":
            # Keep uniform-scale rows as an ablation and add explicitly named
            # adaptive variants. Adaptive variants retain the parent's full
            # packing search; runtime is not an objective and fewer starts
            # would make the density ablation incomparable.
            adaptive_methods: list[dict[str, Any]] = []
            for method in methods:
                if method["id"] not in {
                    "sharedatlas_8start",
                    "sharedatlas_8start_free",
                    "sharedatlas_selective_reuse",
                    "sharedatlas_joint_beam",
                }:
                    continue
                adaptive = dict(method)
                adaptive["id"] = method["id"] + "_adaptive"
                adaptive["label"] = method["label"] + " + adaptive density"
                adaptive["classification"] = "ours_improved"
                adaptive["comparison_scope"] = method.get(
                    "comparison_scope", "fixed_chart_control"
                )
                if method.get("controlled_baseline_id"):
                    adaptive["controlled_baseline_id"] = (
                        "sharedatlas_8start_adaptive"
                    )
                adaptive["arguments"] = [
                    *method["arguments"],
                    "--adaptive-chart-scales",
                ]
                adaptive_methods.append(adaptive)
            methods.extend(adaptive_methods)
            # A quality-safe optimizer must begin from the unshared source UV
            # state. Sharing is then accepted only after its final L2/Linf
            # certificate passes the requested bounds.
            for method in methods:
                if method.get("optimizer"):
                    method["arguments"] = [
                        *method["arguments"],
                        "--start-unshared",
                    ]
            methods.append(
                {
                    "id": "sharedatlas_quality_guarded",
                    "label": "SharedAtlas full-metric dominance guard",
                    "classification": "ours_improved",
                    "ranking_comparable": True,
                    "comparison_scope": "fixed_chart_control",
                    "selector": "quality_guarded",
                    "arguments": [],
                }
            )
        if args.standalone:
            methods = standalone_method_definitions(
                args.protocol,
                has_repeats=bool(repeats.get("repeat_groups")),
                merge_orbits=configured.get("merge_orbits"),
            )
        if args.independent_pareto:
            methods = [method for method in methods if not method.get("selector")]
        primary_method_id = (
            str(methods[0]["id"])
            if args.standalone
            else primary_sharedatlas_method_id(methods, args.protocol)
        )
        if args.independent_pareto and not args.standalone:
            if repeats.get("repeat_groups"):
                primary_method_id = "sharedatlas_reuse_8start"
            else:
                primary_method_id = (
                    "sharedatlas_8start_adaptive"
                    if args.protocol == "texture-size"
                    else "sharedatlas_8start"
                )
        if args.paper_core:
            controlled_id = (
                "sharedatlas_8start_adaptive"
                if args.protocol == "texture-size"
                else "sharedatlas_8start"
            )
            paper_core_ids = {
                "chameleon_reference",
                "fastatlas_official_shader_port",
                "xatlas_official",
                controlled_id,
                primary_method_id,
            }
            methods = [
                method
                for method in methods
                if method["id"] in paper_core_ids
                or (
                    args.protocol == "texture-size"
                    and method["id"] == "sharedatlas_8start"
                )
            ]
        elif args.only_method:
            requested_methods = set(args.only_method)
            methods = [method for method in methods if method["id"] in requested_methods]
        results: list[dict[str, Any]] = []
        invariant_invalidity = preflight_invalidity(input_validity)
        for method in methods:
            if method.get("selector"):
                continue
            if invariant_invalidity is not None:
                results.append(
                    skipped_invalid_input_result(method, invariant_invalidity)
                )
                continue
            result = method_result(
                asset_directory,
                method,
                physical_obj,
                repeat_path,
                common,
                repository=repository,
                environment=environment,
                timeout=args.timeout,
                force=args.force,
                input_resolution=asset_input_resolution,
                input_texture_texels=asset_input_texture_texels,
                source_texture=source_texture,
                sae_samples=args.sae_samples,
                quality_render_size=args.quality_render_size,
                implementation_fingerprints=implementation_fingerprints,
                protocol=args.protocol,
            )
            results.append(result)
            if result.get("status") == "invalid":
                invariant_invalidity = input_invariant_invalidity(
                    asset_directory, method
                )
        if (
            args.standalone
            and args.standalone_carving
            and args.protocol == "texture-size"
        ):
            source_density = [
                method
                for method in results
                if method.get("status") == "ok"
                and str(method.get("id", "")).startswith(
                    "sharedatlas_standalone_source_density"
                )
            ]
            if source_density:
                carving_source = min(
                    source_density,
                    key=lambda method: (
                        int(method["texture_texels"]),
                        -float(method["occupancy"]),
                        str(method["id"]),
                    ),
                )
                results.extend(
                    packing_aware_carving_candidates(
                        asset_directory,
                        results,
                        carving_source,
                        physical_obj,
                        repeat_path,
                        executable=executable,
                        repository=repository,
                        environment=environment,
                        timeout=args.timeout,
                        input_resolution=asset_input_resolution,
                        maximum_output_dimension=args.max_output_dimension,
                        input_texture_texels=asset_input_texture_texels,
                        source_texture=source_texture,
                        sae_samples=args.sae_samples,
                        quality_render_size=args.quality_render_size,
                        gutter=args.gutter,
                        implementation_fingerprints=implementation_fingerprints,
                        tile_size_px=max(32, round(asset_input_resolution / 8)),
                        maximum_texels_override=int(
                            carving_source["texture_texels"]
                        ),
                        minimum_occupancy_override=0.0,
                        quality_targets_override={
                            key: float(carving_source[key])
                            for key in QUALITY_GUARD_KEYS
                        },
                    )
                )
        if args.standalone:
            selected_standalone = standalone_primary_method_id(
                results, args.protocol
            )
            if selected_standalone is not None:
                primary_method_id = selected_standalone
        comparison_path = asset_directory / "comparison.json"
        if (
            args.only_method
            and not args.replace_methods
            and comparison_path.is_file()
        ):
            # Incremental candidates must see the already-certified baselines
            # before rebuilding a synthetic selector. Merging afterward made
            # the texture-size guard fail spuriously with "no baseline".
            previous = load_json(comparison_path)
            updated = {method["id"]: method for method in results}
            merged: list[dict[str, Any]] = []
            for method in previous.get("methods", []):
                merged.append(updated.pop(method["id"], method))
            merged.extend(updated.values())
            results = merged
        if (
            not args.independent_pareto
            and args.protocol != "texture-size"
            and invariant_invalidity is None
        ):
            fixed_selected = fixed_budget_quality_selection(results)
            if (
                fixed_selected is not None
                and fixed_selected.get("status") != "ok"
            ):
                results.extend(
                    fixed_budget_axis_density_repair_candidates(
                        asset_directory,
                        results,
                        physical_obj,
                        repeat_path,
                        input_resolution=asset_input_resolution,
                        input_texture_texels=asset_input_texture_texels,
                        source_texture=source_texture,
                        sae_samples=args.sae_samples,
                        quality_render_size=args.quality_render_size,
                        implementation_fingerprints=implementation_fingerprints,
                    )
                )
                fixed_selected = fixed_budget_quality_selection(results)
            if fixed_selected is None:
                fixed_selected = {
                    "id": "sharedatlas_fixed_quality_guarded",
                    "label": (
                        "SharedAtlas fixed-budget quality-safe rotation ensemble"
                    ),
                    "classification": "ours_improved",
                    "ranking_comparable": True,
                    "comparison_scope": "fixed_chart_control",
                    "status": "failed",
                    "error": "No certified quarter-turn fallback was available",
                }
            results = [
                method
                for method in results
                if method.get("id") != "sharedatlas_fixed_quality_guarded"
            ]
            results.append(fixed_selected)
        if (
            not args.independent_pareto
            and args.protocol == "texture-size"
            and invariant_invalidity is None
        ):
            guarded = quality_guarded_selection(results)

            def evaluate_frontier_point(
                scale_step: int, scale_steps: int, tier: str
            ) -> dict[str, Any]:
                relative_scale = scale_step / scale_steps
                frontier_method = {
                    "id": (
                        f"sharedatlas_quality_frontier_free_{tier}"
                        f"{scale_step:04d}of{scale_steps}"
                    ),
                    "label": (
                        "SharedAtlas exact free-rotation uniform density "
                        "frontier, "
                        f"scale {scale_step}/{scale_steps}"
                    ),
                    "classification": "ours_improved",
                    "ranking_comparable": False,
                    "comparison_scope": "internal_quality_candidate",
                    "quality_guard_candidate": True,
                    "arguments": [
                        "--packing-oracle",
                        "quality-ensemble",
                        "--free-rotation",
                        "--silhouette-compaction",
                        "--packing-starts",
                        "8",
                        "--single-texture-scale",
                        "--texture-scale",
                        str(relative_scale),
                    ],
                }
                return method_result(
                    asset_directory,
                    frontier_method,
                    physical_obj,
                    repeat_path,
                    common,
                    repository=repository,
                    environment=environment,
                    timeout=args.timeout,
                    force=args.force,
                    input_resolution=asset_input_resolution,
                    input_texture_texels=asset_input_texture_texels,
                    source_texture=source_texture,
                    sae_samples=args.sae_samples,
                    quality_render_size=args.quality_render_size,
                    implementation_fingerprints=implementation_fingerprints,
                    protocol=args.protocol,
                )

            uniform = next(
                (
                    method
                    for method in results
                    if method.get("id") == "sharedatlas_8start"
                    and method.get("status") == "ok"
                ),
                None,
            )
            strictest_stretch = min(args.max_paper_l2, args.max_paper_linf)
            base_relative_scale = max(
                args.texture_scale,
                1.0 / strictest_stretch,
                (
                    float(uniform["maximum_chart_texel_scale"])
                    / asset_input_resolution
                    if uniform is not None
                    else 0.0
                ),
            )
            first_coarse_step = max(
                1,
                math.floor(
                    base_relative_scale * QUALITY_FRONTIER_COARSE_STEPS
                    + 1e-12
                )
                + 1,
            )
            bracket_lower = base_relative_scale
            bracket_upper: float | None = None
            coarse_steps = (
                ()
                if args.paper_core
                or (
                    guarded is not None
                    and guarded.get("status") == "ok"
                    and (
                        str(
                            guarded.get("selected_candidate_id", "")
                        ).startswith("sharedatlas_8start_free")
                        or str(
                            guarded.get("selected_candidate_id", "")
                        ).startswith(
                            "sharedatlas_quality_frontier_free_"
                        )
                    )
                )
                else range(
                    first_coarse_step, QUALITY_FRONTIER_COARSE_STEPS + 1
                )
            )
            for scale_step in coarse_steps:
                frontier = evaluate_frontier_point(
                    scale_step, QUALITY_FRONTIER_COARSE_STEPS, "c"
                )
                results.append(frontier)
                quality_pass, storage_pass = dominance_guard_checks(
                    results, frontier
                )
                if quality_pass or not storage_pass:
                    bracket_upper = scale_step / QUALITY_FRONTIER_COARSE_STEPS
                    break
                bracket_lower = scale_step / QUALITY_FRONTIER_COARSE_STEPS

            if bracket_upper is not None:
                first_fine_step = math.floor(
                    bracket_lower * QUALITY_FRONTIER_FINE_STEPS + 1e-12
                ) + 1
                final_fine_step = math.ceil(
                    bracket_upper * QUALITY_FRONTIER_FINE_STEPS - 1e-12
                )
                for scale_step in range(first_fine_step, final_fine_step):
                    frontier = evaluate_frontier_point(
                        scale_step, QUALITY_FRONTIER_FINE_STEPS, "f"
                    )
                    results.append(frontier)

            guarded = quality_guarded_selection(results)
            guarded_candidate_id = str(
                (guarded or {}).get("selected_candidate_id", "")
            )
            if (
                guarded is None
                or guarded.get("status") != "ok"
                or guarded_candidate_id.startswith(
                    "sharedatlas_full_quality_fallback_"
                )
            ):
                results.extend(
                    axis_density_repair_candidates(
                        asset_directory,
                        results,
                        physical_obj,
                        repeat_path,
                        input_resolution=asset_input_resolution,
                        input_texture_texels=asset_input_texture_texels,
                        source_texture=source_texture,
                        sae_samples=args.sae_samples,
                        quality_render_size=args.quality_render_size,
                        gutter=args.gutter,
                        implementation_fingerprints=implementation_fingerprints,
                    )
                )

            guarded = quality_guarded_selection(results)
            guarded_candidate_id = str(
                (guarded or {}).get("selected_candidate_id", "")
            )
            if (
                guarded is None
                or guarded.get("status") != "ok"
                or guarded_candidate_id.startswith(
                    "sharedatlas_full_quality_fallback_"
                )
            ):
                results.extend(
                    similarity_density_repair_candidates(
                        asset_directory,
                        results,
                        physical_obj,
                        repeat_path,
                        input_resolution=asset_input_resolution,
                        input_texture_texels=asset_input_texture_texels,
                        source_texture=source_texture,
                        sae_samples=args.sae_samples,
                        quality_render_size=args.quality_render_size,
                        gutter=args.gutter,
                        implementation_fingerprints=implementation_fingerprints,
                    )
                )

            guarded = quality_guarded_selection(results)
            guarded_candidate_id = str(
                (guarded or {}).get("selected_candidate_id", "")
            )
            if (
                guarded is None
                or guarded.get("status") != "ok"
                or guarded_candidate_id.startswith(
                    "sharedatlas_full_quality_fallback_"
                )
            ):
                target_source = quality_target_xatlas_candidate(
                    asset_directory,
                    results,
                    physical_obj,
                    repeat_path,
                    common,
                    repository=repository,
                    environment=environment,
                    timeout=args.timeout,
                    force=args.force,
                    input_resolution=asset_input_resolution,
                    input_texture_texels=asset_input_texture_texels,
                    source_texture=source_texture,
                    sae_samples=args.sae_samples,
                    quality_render_size=args.quality_render_size,
                    implementation_fingerprints=implementation_fingerprints,
                    minimum_relative_scale=args.texture_scale,
                )
                if target_source is not None:
                    results.append(target_source)
                    results.extend(
                        packing_aware_carving_candidates(
                            asset_directory,
                            results,
                            target_source,
                            physical_obj,
                            repeat_path,
                            executable=Path(common[0]),
                            repository=repository,
                            environment=environment,
                            timeout=args.timeout,
                            input_resolution=asset_input_resolution,
                            maximum_output_dimension=args.max_output_dimension,
                            input_texture_texels=asset_input_texture_texels,
                            source_texture=source_texture,
                            sae_samples=args.sae_samples,
                            quality_render_size=args.quality_render_size,
                            gutter=args.gutter,
                            implementation_fingerprints=implementation_fingerprints,
                        )
                    )

            guarded = quality_guarded_selection(results)
            guarded_candidate_id = str(
                (guarded or {}).get("selected_candidate_id", "")
            )
            if (
                guarded is not None
                and guarded.get("status") == "ok"
                and not guarded_candidate_id.startswith(
                    "sharedatlas_packing_aware_carving_"
                )
            ):
                carving_source_id = guarded_candidate_id
                fallback_prefix = "sharedatlas_full_quality_fallback_"
                if carving_source_id.startswith(fallback_prefix):
                    carving_source_id = carving_source_id[len(fallback_prefix) :]
                carving_source = next(
                    (
                        method
                        for method in results
                        if method.get("id") == carving_source_id
                        and method.get("status") == "ok"
                    ),
                    None,
                )
                carving_already_evaluated = any(
                    method.get("carving_source_method_id") == carving_source_id
                    for method in results
                )
                if carving_source is not None and not carving_already_evaluated:
                    results.extend(
                        packing_aware_carving_candidates(
                            asset_directory,
                            results,
                            carving_source,
                            physical_obj,
                            repeat_path,
                            executable=Path(common[0]),
                            repository=repository,
                            environment=environment,
                            timeout=args.timeout,
                            input_resolution=asset_input_resolution,
                            maximum_output_dimension=args.max_output_dimension,
                            input_texture_texels=asset_input_texture_texels,
                            source_texture=source_texture,
                            sae_samples=args.sae_samples,
                            quality_render_size=args.quality_render_size,
                            gutter=args.gutter,
                            implementation_fingerprints=implementation_fingerprints,
                        )
                    )
                    guarded = quality_guarded_selection(results)
            carved_sources = [
                method
                for method in results
                if str(method.get("id", "")).startswith(
                    "sharedatlas_packing_aware_carving_"
                )
                and method.get("status") == "ok"
            ]
            passing_carved_sources = [
                method
                for method in carved_sources
                if dominance_guard_checks(results, method) == (True, True)
            ]
            if passing_carved_sources:
                carved_sources_to_repair: list[dict[str, Any]] = []
            else:
                carved_targets = quality_guard_targets(results) or {}
                carved_tolerances = {
                    "l2_stretch": SANDER_REPORTING_EQUALITY_TOLERANCE,
                    "linf_stretch": SANDER_REPORTING_EQUALITY_TOLERANCE,
                    "sae_rgb255": 1e-6,
                    "flip_mean": FLIP_EQUIVALENCE_TOLERANCE,
                }
                baseline_occupancy = max(
                    (
                        float(method["occupancy"])
                        for method in results
                        if method.get("id") in EXECUTED_BASELINE_IDS
                        and method.get("status") == "ok"
                    ),
                    default=0.0,
                )

                def carved_repair_priority(
                    method: dict[str, Any],
                ) -> tuple[float, ...]:
                    violations = [
                        max(
                            0.0,
                            _quality_value(key, method[key])
                            - carved_targets[key]
                            - carved_tolerances[key],
                        )
                        / max(abs(carved_targets[key]), 1e-12)
                        for key in QUALITY_GUARD_KEYS
                    ]
                    occupancy_gap = max(
                        0.0, baseline_occupancy - float(method["occupancy"])
                    )
                    return (
                        float(sum(value > 0.0 for value in violations))
                        + float(occupancy_gap > 0.0),
                        sum(violations) + occupancy_gap,
                        float(method["texture_texels"]),
                        float(method.get("introduced_cut_edge_count", 0)),
                    )

                carved_sources_to_repair = (
                    [min(carved_sources, key=carved_repair_priority)]
                    if carved_sources
                    else []
                )
            for carved_source in carved_sources_to_repair:
                carved_source_id = str(carved_source["id"])
                quality_pass, storage_pass = dominance_guard_checks(
                    results, carved_source
                )
                repair_prefix = (
                    "sharedatlas_axis_density_"
                    + density_repair_source_token(carved_source_id)
                )
                repair_already_evaluated = any(
                    str(method.get("id", "")).startswith(repair_prefix)
                    for method in results
                )
                if (
                    not (quality_pass and storage_pass)
                    and not repair_already_evaluated
                ):
                    results.extend(
                        axis_density_repair_candidates(
                            asset_directory,
                            results,
                            physical_obj,
                            repeat_path,
                            input_resolution=asset_input_resolution,
                            input_texture_texels=asset_input_texture_texels,
                            source_texture=source_texture,
                            sae_samples=args.sae_samples,
                            quality_render_size=args.quality_render_size,
                            gutter=args.gutter,
                            implementation_fingerprints=implementation_fingerprints,
                            only_source_ids={carved_source_id},
                            # New seams dominate this repair. Test the exact
                            # phase-preserving minimum/maximum scale endpoints;
                            # do not multiply them by a broad phase sweep that
                            # cannot remove a boundary-filtering regression.
                            phase_pairs_override=[(0.0, 0.0)],
                        )
                    )
            guarded = quality_guarded_selection(results)
            if guarded is None:
                guarded = {
                    "id": "sharedatlas_quality_guarded",
                    "label": "SharedAtlas full-metric dominance guard",
                    "classification": "ours_improved",
                    "ranking_comparable": True,
                    "comparison_scope": "fixed_chart_control",
                    "status": "failed",
                    "error": "No executable baseline quality target was available",
                }
            else:
                guarded.setdefault("id", "sharedatlas_quality_guarded")
                guarded.setdefault(
                    "label", "SharedAtlas full-metric dominance guard"
                )
                guarded.setdefault("classification", "ours_improved")
                guarded.setdefault("ranking_comparable", True)
                guarded.setdefault("comparison_scope", "fixed_chart_control")
            results.append(guarded)
        asset_result = {
            "id": asset_id,
            "label": label,
            "faces": int(metadata["faces"]),
            "components": int(metadata["connected_components"]),
            "repeat_groups": len(repeats.get("repeat_groups", [])),
            "input_mode": input_mode,
            "input_validity": input_validity,
            "input_resolution": asset_input_resolution,
            "input_texture_texels": asset_input_texture_texels,
            "fixed_budget_dimension": (
                asset_input_resolution
                if args.protocol == "paper-max-quality"
                else None
            ),
            "primary_sharedatlas_method_id": primary_method_id,
            "protocol": args.protocol,
            "texture_scale": (
                args.texture_scale if args.protocol == "texture-size" else None
            ),
            "texture_scale_steps": (
                args.texture_scale_steps
                if args.protocol == "texture-size"
                else None
            ),
            "max_paper_l2": (
                args.max_paper_l2 if args.protocol == "texture-size" else None
            ),
            "max_paper_linf": (
                args.max_paper_linf if args.protocol == "texture-size" else None
            ),
            "mesh": str(physical_obj.resolve()),
            "common_input": {
                "source_obj": str(source_obj.resolve()),
                "source_obj_sha256": sha256(source_obj),
                "native_obj": str(native_obj.resolve()),
                "native_obj_sha256": sha256(native_obj),
                "physical_obj": str(physical_obj.resolve()),
                "physical_obj_sha256": sha256(physical_obj),
                "source_texture": (
                    str(source_texture.resolve())
                    if source_texture is not None
                    else None
                ),
                "source_texture_sha256": (
                    sha256(source_texture)
                    if source_texture is not None
                    else None
                ),
            },
            "methods": results,
        }
        assets.append(asset_result)
        comparison_path.write_text(
            json.dumps(asset_result, indent=2) + "\n", encoding="utf-8"
        )
        output_assets = (
            merge_assets_in_config_order(
                all_configured_assets, previous_assets, assets
            )
            if args.only_asset
            else assets
        )
        configured_ids = {asset["id"] for asset in all_configured_assets}
        completed_ids = {asset["id"] for asset in output_assets}
        implementation_history = implementation_history_for_results(
            output, output_assets
        )
        if implementation_history:
            experiment["implementation_fingerprint_history"] = (
                implementation_history
            )
            experiment["mixed_implementation_results"] = (
                implementation_history_is_mixed(implementation_history)
            )
        dataset_document = {
            "config": config,
            "experiment": experiment,
            "completeness": {
                "complete": completed_ids == configured_ids,
                "completed_asset_count": len(completed_ids & configured_ids),
                "configured_asset_count": len(configured_ids),
                "missing_asset_ids": sorted(configured_ids - completed_ids),
            },
            "assets": output_assets,
        }
        dataset_results_path.write_text(
            json.dumps(dataset_document, indent=2) + "\n",
            encoding="utf-8",
        )

    run(
        [
            sys.executable,
            "-m",
            "sharedatlas.render_sota_dataset",
            str(dataset_results_path),
            str(output),
        ],
        cwd=repository,
        env=environment,
        timeout=args.timeout,
    )


if __name__ == "__main__":
    main()
