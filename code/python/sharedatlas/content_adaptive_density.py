"""Content-measured, own-anchor-bounded chart-density proposals.

The local RGB errors below are proposal heuristics, not quality certificates.
Every assembled atlas requires the normal full-atlas validity and quality
checks.  Scaling is relative to the frozen anchor, never above its density.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import math
from typing import Any, Callable, Iterable

import numpy as np

from sharedatlas.chart_phase_refinement import _local_chart_uv, _rgb8_roundtrip
from sharedatlas.microchart_shelf_repack import microchart_shelf_repack_document
from sharedatlas.packing_aware_carving import _chart_face_groups
from sharedatlas.paper_surface_metrics import (
    SurfaceMetricReference,
    bake_metric_texture,
    bake_source_texture,
)
from sharedatlas.render_textured_model import bilinear_sample


VERSION = "content-density-v2"


@dataclass(frozen=True)
class ChartDensityOption:
    factor: float
    phase_x: float
    phase_y: float
    surface_squared_error: float
    render_squared_error: float
    surface_samples: int
    render_samples: int
    footprint_texels: int

    @property
    def local_score(self) -> float:
        return (
            self.surface_squared_error / max(1, self.surface_samples)
            + self.render_squared_error / max(1, self.render_samples)
        )


def unique_chart_geometry(document: dict[str, Any]) -> tuple[np.ndarray, list[list[int]]]:
    """Read only unique, uncarved charts; unsupported reuse is explicit."""
    if document.get("texture_retiling") is not None:
        raise ValueError("content density requires an uncarved source without texture_retiling")
    entries = sorted(document["faces"], key=lambda entry: int(entry["face"]))
    if not entries or any(int(entry["face"]) != index for index, entry in enumerate(entries)):
        raise ValueError("source face IDs must be nonempty and contiguous")
    canonical_faces = [entry.get("canonical_face") for entry in entries]
    assigned = [face for face in canonical_faces if face is not None]
    if len(set(assigned)) != len(assigned):
        raise ValueError("content density does not support reused canonical faces")
    canonical_count = document.get("canonical_face_count")
    if canonical_count is not None and int(canonical_count) != len(entries):
        raise ValueError("content density does not support canonical reuse")
    uv = np.asarray([entry["uv"] for entry in entries], dtype=np.float64)
    dimensions = np.asarray((document["atlas_width"], document["atlas_height"]), dtype=np.float64)
    if uv.shape != (len(entries), 3, 2) or not np.all(np.isfinite(uv)) or np.any(dimensions <= 0):
        raise ValueError("source atlas geometry must be finite and positive")
    return uv * dimensions, _chart_face_groups(uv)


def scaled_chart_pixels(pixel_faces: np.ndarray, factor: float, phase: tuple[float, float]) -> np.ndarray:
    """Scale about an integer origin, preserving a well-defined texel phase."""
    if not math.isfinite(factor) or not 0.0 < factor <= 1.0:
        raise ValueError("chart factors must be finite, positive, and at most one")
    offset = np.asarray(phase, dtype=np.float64)
    if offset.shape != (2,) or not np.all(np.isfinite(offset)):
        raise ValueError("chart phases must contain two finite values")
    origin = np.floor(pixel_faces.reshape(-1, 2).min(axis=0))
    return origin + factor * (pixel_faces - origin) + offset


def measure_chart_options(
    document: dict[str, Any],
    reference: SurfaceMetricReference,
    *,
    relative_scales: Iterable[float],
    phase_steps: int = 4,
    bake_padding: int = 2,
    gutter_px: int = 4,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[list[list[int]], list[list[ChartDensityOption]]]:
    """Evaluate the unchanged RGB8 baker over per-chart scale/phase grids.

    All local surface errors use the same frozen area-uniform sample set as
    final SAE. Render RGB error is used only to diversify phase proposals;
    it does not approximate a passing official FLIP certificate.
    """
    pixels, groups = unique_chart_geometry(document)
    scales = sorted(set(float(scale) for scale in relative_scales), reverse=True)
    if not scales or scales[0] != 1.0 or any(not math.isfinite(s) or not 0 < s <= 1 for s in scales):
        raise ValueError("relative scales must include one and lie in (0, 1]")
    if phase_steps <= 0 or bake_padding < 0 or gutter_px < 0:
        raise ValueError("invalid local density sampling parameters")
    if len(pixels) != len(reference.faces) or reference.repeat_mapped_member_components:
        raise ValueError("reference must match the unique, non-repeated source")
    face_chart = np.empty(len(pixels), dtype=np.int32)
    for chart, group in enumerate(groups):
        face_chart[group] = chart
    sample_charts = face_chart[reference.sample_face_indices]
    render_size = reference.reference_render.shape[0]
    view_records: list[list[tuple[np.ndarray, ...]]] = [[] for _ in groups]
    for view_index, gbuffer in enumerate(reference.view_gbuffers):
        y, x = np.nonzero(gbuffer.face_indices >= 0)
        faces = gbuffer.face_indices[y, x]
        for chart in range(len(groups)):
            selected = face_chart[faces] == chart
            if np.any(selected):
                cy, cx = y[selected], x[selected]
                view_records[chart].append((
                    faces[selected], gbuffer.barycentrics[cy, cx],
                    gbuffer.lighting[cy, cx],
                    reference.reference_render[cy, cx + view_index * render_size],
                ))
    all_options: list[list[ChartDensityOption]] = []
    for chart, group in enumerate(groups):
        # The OpenCV face-ID raster pass is order-dependent where rounded
        # thin triangles cover the same texel. Match the final atlas baker's
        # original face order, not the chart extractor's BFS traversal order.
        # Keep ``groups`` unchanged for topology/placement bookkeeping.
        indices = np.asarray(sorted(group), dtype=np.int32)
        local_face = np.full(len(pixels), -1, dtype=np.int32)
        local_face[indices] = np.arange(len(indices))
        samples = np.flatnonzero(sample_charts == chart)
        sampled_local_faces = local_face[reference.sample_face_indices[samples]]
        chart_options: list[ChartDensityOption] = []
        for factor in scales:
            phase_options: list[ChartDensityOption] = []
            for phase_x in range(phase_steps):
                for phase_y in range(phase_steps):
                    phase = (phase_x / phase_steps, phase_y / phase_steps)
                    transformed = scaled_chart_pixels(pixels[indices], factor, phase)
                    uv, width, height = _local_chart_uv(transformed, 0, 0, bake_padding + 1)
                    if reference.source_uv_faces is not None and reference.source_texture is not None:
                        texture = bake_source_texture(reference.source_uv_faces[indices], reference.source_texture,
                                                      uv, width, height, bake_padding)
                    else:
                        texture = bake_metric_texture(reference.signal_vertices, reference.faces[indices],
                                                      uv, width, height, bake_padding)
                    texture = _rgb8_roundtrip(texture)
                    surface_error = 0.0
                    if len(samples):
                        sample_uv = np.einsum("ni,nij->nj", reference.sample_barycentrics[samples], uv[sampled_local_faces])
                        difference = reference.sample_reference_colors[samples] - bilinear_sample(texture, sample_uv)
                        surface_error = float(np.sum(difference * difference))
                    render_error, render_count = 0.0, 0
                    for faces, barycentrics, lighting, colors in view_records[chart]:
                        sample_uv = np.einsum("ni,nij->nj", barycentrics, uv[local_face[faces]])
                        reconstruction = np.clip(bilinear_sample(texture, sample_uv) * lighting[:, None], 0, 1)
                        difference = colors - reconstruction
                        render_error += float(np.sum(difference * difference))
                        render_count += len(difference)
                    minimum = np.floor(transformed.reshape(-1, 2).min(axis=0))
                    maximum = np.ceil(transformed.reshape(-1, 2).max(axis=0))
                    extent = maximum - minimum + gutter_px
                    option = ChartDensityOption(factor, *phase, surface_error, render_error,
                                                len(samples), render_count, int(np.prod(extent)))
                    phase_options.append(option)
            # Retain distinct surface-only and surface+render phase optima at
            # each density, plus the exact original phase at scale one.
            selected = [min(phase_options, key=lambda item: (item.surface_squared_error, item.render_squared_error, item.phase_x, item.phase_y)),
                        min(phase_options, key=lambda item: (item.local_score, item.phase_x, item.phase_y))]
            if factor == 1.0:
                selected.append(phase_options[0])
            for option in selected:
                if option not in chart_options:
                    chart_options.append(option)
        all_options.append(chart_options)
        if progress is not None:
            progress(chart + 1, len(groups))
    return groups, all_options


def choice_signature(choices: list[ChartDensityOption]) -> tuple[tuple[float, float, float], ...]:
    return tuple((option.factor, option.phase_x, option.phase_y) for option in choices)


def initial_assignments(options: list[list[ChartDensityOption]]) -> list[tuple[str, list[ChartDensityOption]]]:
    original = [next(item for item in chart if item.factor == 1 and item.phase_x == 0 and item.phase_y == 0) for chart in options]
    phased = [min((item for item in chart if item.factor == 1), key=lambda item: (item.local_score, item.phase_x, item.phase_y)) for chart in options]
    conservative = []
    for chart_options, anchor in zip(options, original, strict=True):
        allowed = [item for item in chart_options
                   if item.surface_squared_error <= anchor.surface_squared_error + 1e-15
                   and item.render_squared_error <= anchor.render_squared_error + 1e-15]
        conservative.append(min(allowed, key=lambda item: (item.footprint_texels, item.local_score, -item.factor)))
    return [("all1_original_phase", original), ("all1_optimized_phase", phased), ("conservative_density", conservative)]


def coordinate_proposals(current: list[ChartDensityOption], options: list[list[ChartDensityOption]]) -> list[list[ChartDensityOption]]:
    """Rank one-chart reductions by observed error increase per saved texel."""
    proposals = []
    surface_samples = max(1, sum(item.surface_samples for item in current))
    render_samples = max(1, sum(item.render_samples for item in current))
    for chart, chart_options in enumerate(options):
        before = current[chart]
        for after in chart_options:
            saving = before.footprint_texels - after.footprint_texels
            if after.factor >= before.factor or saving <= 0:
                continue
            # Across charts use their contributions to the global error,
            # not an unweighted average of per-chart MSE values.
            increase = (
                (after.surface_squared_error - before.surface_squared_error) / surface_samples
                + (after.render_squared_error - before.render_squared_error) / render_samples
            )
            proposal = list(current)
            proposal[chart] = after
            proposals.append(((increase / saving, -saving, chart, after.factor, after.phase_x, after.phase_y), proposal))
    return [proposal for _, proposal in sorted(proposals, key=lambda item: item[0])]


def assemble_density_document(
    source_document: dict[str, Any], groups: list[list[int]], choices: list[ChartDensityOption],
    *, gutter_px: int, maximum_dimension: int, container_widths: Iterable[int], source_uv_sha256: str,
) -> dict[str, Any]:
    """Apply chosen scales/phases, then translate charts by integer pixels.

    Shelf boxes are a safe intermediate representation, not a storage gain.
    Subsequent packing-aware carving can exploit the reduced chart footprints.
    """
    pixels, expected_groups = unique_chart_geometry(source_document)
    if groups != expected_groups or len(choices) != len(groups):
        raise ValueError("density assignment does not match source chart topology")
    result = copy.deepcopy(source_document)
    by_face = {int(entry["face"]): entry for entry in result["faces"]}
    dimensions = np.asarray((result["atlas_width"], result["atlas_height"]), dtype=np.float64)
    transformed = np.array(pixels, copy=True)
    for group, choice in zip(groups, choices, strict=True):
        transformed[group] = scaled_chart_pixels(pixels[group], choice.factor, (choice.phase_x, choice.phase_y))
        for face in group:
            by_face[face]["uv"] = (transformed[face] / dimensions).tolist()
    result = microchart_shelf_repack_document(result, gutter_px=gutter_px,
                                             maximum_dimension=maximum_dimension, container_widths=container_widths)
    by_face = {int(entry["face"]): entry for entry in result["faces"]}
    for chart, group in enumerate(groups):
        for face in group:
            by_face[face]["chart"] = chart
            by_face[face]["canonical_face"] = face
    result["canonical_chart_count"] = len(groups)
    result["canonical_face_count"] = len(pixels)
    packed = np.asarray([entry["uv"] for entry in sorted(result["faces"], key=lambda item: item["face"])])
    packed *= np.asarray((result["atlas_width"], result["atlas_height"]))
    translations = []
    for group in groups:
        delta = packed[group] - transformed[group]
        translation = delta[0, 0]
        if not np.allclose(delta, translation, atol=1e-8, rtol=0) or not np.allclose(translation, np.rint(translation), atol=1e-8, rtol=0):
            raise RuntimeError("shelf packing changed the selected sampling phase")
        translations.append(np.rint(translation).astype(int).tolist())
    result["content_adaptive_density"] = {
        "version": VERSION, "source_uv_sha256": source_uv_sha256,
        "chart_groups": groups, "chart_factors": [item.factor for item in choices],
        "chart_phases_px": [[item.phase_x, item.phase_y] for item in choices],
        "shelf_integer_translations_px": translations,
        "per_chart_proposal_statistics": [asdict(item) for item in choices],
        "source_density_is_per_chart_upper_bound": True,
        "local_errors_are_proposal_scores_only": True,
        "temporary_shelf_layout_requires_final_carving": True,
        "external_baseline_inputs": [],
    }
    return result
