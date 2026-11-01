"""Chart-local finite-resolution phase refinement for packed UV atlases.

The operation is deliberately topology- and density-preserving.  Every chart
keeps its shape, orientation, and scale; only its fractional texel translation
inside a clearance-padded packing is selected.  Because atlas texel sampling
is separable across gutter-isolated charts, local RGB reconstruction error can
be evaluated chart by chart before one exact global SAE/FLIP certification.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from sharedatlas.packing_aware_carving import _chart_face_groups
from sharedatlas.paper_surface_metrics import (
    SurfaceMetricReference,
    bake_metric_texture,
    bake_source_texture,
)
from sharedatlas.render_textured_model import bilinear_sample


CHART_PHASE_SEMANTICS_VERSION = "lattice3"


def _rgb8_roundtrip(image: np.ndarray) -> np.ndarray:
    return np.uint8(np.clip(image * 255.0 + 0.5, 0.0, 255.0)).astype(
        np.float64
    ) / 255.0


def _local_chart_uv(
    pixel_faces: np.ndarray,
    phase_x: float,
    phase_y: float,
    padding: int,
) -> tuple[np.ndarray, int, int]:
    shifted = pixel_faces + np.asarray((phase_x, phase_y), dtype=np.float64)
    minimum = shifted.reshape(-1, 2).min(axis=0)
    maximum = shifted.reshape(-1, 2).max(axis=0)
    origin = np.floor(minimum) - float(padding)
    extent = np.ceil(maximum) - np.floor(minimum) + 2.0 * float(padding)
    width = max(1, int(extent[0]))
    height = max(1, int(extent[1]))
    local = shifted - origin
    local[:, :, 0] /= width
    local[:, :, 1] /= height
    return local, width, height


def annotate_canonical_charts_document(
    source_document: dict[str, Any],
    *,
    chart_groups: list[list[int]] | None = None,
) -> dict[str, Any]:
    """Attach canonical chart/face IDs, including exact reused overlaps."""

    result = copy.deepcopy(source_document)
    entries = sorted(result["faces"], key=lambda face: int(face["face"]))
    uv_faces = np.asarray([entry["uv"] for entry in entries], dtype=np.float64)
    groups = _chart_face_groups(uv_faces) if chart_groups is None else chart_groups
    face_chart = np.full(len(entries), -1, dtype=np.int32)
    for chart, group in enumerate(groups):
        face_chart[np.asarray(group, dtype=np.int32)] = chart
    canonical_faces: dict[
        tuple[int, tuple[tuple[float, float], ...]], int
    ] = {}
    for face, entry in enumerate(entries):
        chart = int(face_chart[face])
        if chart < 0:
            raise ValueError("failed to assign a canonical chart")
        triangle_key = tuple(
            sorted(
                tuple(round(float(value), 9) for value in vertex)
                for vertex in uv_faces[face]
            )
        )
        key = (chart, triangle_key)
        canonical_face = canonical_faces.setdefault(key, len(canonical_faces))
        entry["chart"] = chart
        entry["canonical_face"] = canonical_face
    result["canonical_chart_count"] = len(groups)
    result["canonical_face_count"] = len(canonical_faces)
    return result


def apply_chart_phases_document(
    source_document: dict[str, Any],
    chart_phases: list[tuple[float, float]],
    *,
    outer_padding: float = 5.0,
    chart_groups: list[list[int]] | None = None,
) -> dict[str, Any]:
    """Apply chart phases, then crop by an integer offset preserving those phases.

    Aligning the minimum directly to ``outer_padding`` would introduce a new
    fractional translation. For one chart it cancels the entire selected phase;
    for several charts it changes every locally optimized sampling location.
    Integer crop bounds preserve the texel lattice and leave at least the
    requested padding on all four sides.
    """
    if not math.isfinite(outer_padding) or outer_padding < 0.0:
        raise ValueError("outer padding must be finite and nonnegative")
    width = int(source_document["atlas_width"])
    height = int(source_document["atlas_height"])
    entries = sorted(source_document["faces"], key=lambda face: int(face["face"]))
    if not entries or any(int(entry["face"]) != index for index, entry in enumerate(entries)):
        raise ValueError("UV face order must be nonempty and contiguous")
    uv_faces = np.asarray([entry["uv"] for entry in entries], dtype=np.float64)
    groups = (
        _chart_face_groups(uv_faces)
        if chart_groups is None
        else chart_groups
    )
    if len(chart_phases) != len(groups):
        raise ValueError("phase count does not match inferred chart count")
    phase_array = np.asarray(chart_phases, dtype=np.float64)
    if phase_array.shape != (len(groups), 2) or not np.all(np.isfinite(phase_array)):
        raise ValueError("chart phases must contain two finite values per chart")
    phased = uv_faces * np.asarray((width, height), dtype=np.float64)
    for chart, group in enumerate(groups):
        phased[np.asarray(group, dtype=np.int32)] += np.asarray(
            phase_array[chart], dtype=np.float64
        )
    points = phased.reshape(-1, 2)
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    origin = np.floor(minimum - outer_padding)
    extent = np.ceil(maximum + outer_padding) - origin
    output_width = max(1, int(extent[0]))
    output_height = max(1, int(extent[1]))
    phased -= origin
    phased[:, :, 0] /= output_width
    phased[:, :, 1] /= output_height
    result = copy.deepcopy(source_document)
    by_face = {int(entry["face"]): entry for entry in result["faces"]}
    for face_index, triangle in enumerate(phased):
        by_face[face_index]["uv"] = triangle.tolist()
    result["atlas_width"] = output_width
    result["atlas_height"] = output_height
    result["chart_phase_recrop"] = {
        "semantics_version": CHART_PHASE_SEMANTICS_VERSION,
        "translation_px": (-origin).tolist(),
        "outer_padding_px": outer_padding,
        "integer_translation_only": True,
        "selected_sampling_phase_preserved": True,
    }
    return annotate_canonical_charts_document(result, chart_groups=groups)


def apply_global_phase_document(
    source_document: dict[str, Any],
    offset_px: tuple[float, float],
) -> dict[str, Any]:
    """Translate the complete atlas by a fractional texel without recropping.

    A common translation preserves chart topology, density, orientation,
    pairwise separation, and atlas dimensions.  Independent bounds and gutter
    validation is still required because the available outer margin depends on
    the source layout.
    """

    width = int(source_document["atlas_width"])
    height = int(source_document["atlas_height"])
    entries = sorted(source_document["faces"], key=lambda face: int(face["face"]))
    if not entries or any(
        int(entry["face"]) != index for index, entry in enumerate(entries)
    ):
        raise ValueError("UV face order must be nonempty and contiguous")
    offset = np.asarray(offset_px, dtype=np.float64)
    if offset.shape != (2,) or not np.all(np.isfinite(offset)):
        raise ValueError("global phase offset must contain two finite values")
    faces = np.asarray([entry["uv"] for entry in entries], dtype=np.float64)
    pixels = faces * np.asarray((width, height), dtype=np.float64)
    pixels += offset
    result = copy.deepcopy(source_document)
    by_face = {int(entry["face"]): entry for entry in result["faces"]}
    scale = np.asarray((width, height), dtype=np.float64)
    for face_index, triangle in enumerate(pixels):
        by_face[face_index]["uv"] = (triangle / scale).tolist()
    result["global_phase_refinement"] = {
        "offset_px": offset.tolist(),
        "atlas_dimensions_preserved": True,
        "topology_preserving": True,
        "density_preserving": True,
        "pairwise_separation_preserving": True,
        "external_baseline_inputs": [],
    }
    return annotate_canonical_charts_document(result)


def integer_recrop_document(
    source_document: dict[str, Any], *, outer_padding: int
) -> dict[str, Any]:
    """Tightly crop an atlas using only an integer pixel translation.

    Integer translation preserves every chart's sampling phase in addition to
    its topology, shape, orientation, density, and pairwise separation.
    """

    if outer_padding < 0:
        raise ValueError("outer padding cannot be negative")
    width = int(source_document["atlas_width"])
    height = int(source_document["atlas_height"])
    entries = sorted(source_document["faces"], key=lambda face: int(face["face"]))
    if not entries or any(
        int(entry["face"]) != index for index, entry in enumerate(entries)
    ):
        raise ValueError("UV face order must be nonempty and contiguous")
    faces = np.asarray([entry["uv"] for entry in entries], dtype=np.float64)
    pixels = faces * np.asarray((width, height), dtype=np.float64)
    minimum = pixels.reshape(-1, 2).min(axis=0)
    maximum = pixels.reshape(-1, 2).max(axis=0)
    translation = np.asarray(
        (
            outer_padding - math.floor(float(minimum[0])),
            outer_padding - math.floor(float(minimum[1])),
        ),
        dtype=np.float64,
    )
    output_width = max(
        1, int(math.ceil(float(maximum[0] + translation[0]) + outer_padding))
    )
    output_height = max(
        1, int(math.ceil(float(maximum[1] + translation[1]) + outer_padding))
    )
    pixels += translation
    pixels[:, :, 0] /= output_width
    pixels[:, :, 1] /= output_height
    result = copy.deepcopy(source_document)
    by_face = {int(entry["face"]): entry for entry in result["faces"]}
    for face_index, triangle in enumerate(pixels):
        by_face[face_index]["uv"] = triangle.tolist()
    result["atlas_width"] = output_width
    result["atlas_height"] = output_height
    result["integer_recrop"] = {
        "source_atlas_width": width,
        "source_atlas_height": height,
        "translation_px": translation.tolist(),
        "outer_padding_px": outer_padding,
        "integer_translation_only": True,
        "topology_preserving": True,
        "density_preserving": True,
        "sampling_phase_preserving": True,
        "external_baseline_inputs": [],
    }
    return annotate_canonical_charts_document(result)


def apply_integer_chart_offsets_document(
    source_document: dict[str, Any],
    *,
    chart_offsets_px: dict[int, tuple[int, int]],
    chart_groups: list[list[int]] | None = None,
) -> dict[str, Any]:
    """Translate canonical charts by integer numbers of texels.

    Atlas dimensions remain unchanged so an independent validator can certify
    each local move.  A final :func:`integer_recrop_document` removes any
    boundary space exposed by accepted moves.
    """

    width = int(source_document["atlas_width"])
    height = int(source_document["atlas_height"])
    entries = sorted(source_document["faces"], key=lambda face: int(face["face"]))
    if not entries or any(
        int(entry["face"]) != index for index, entry in enumerate(entries)
    ):
        raise ValueError("UV face order must be nonempty and contiguous")
    uv_faces = np.asarray([entry["uv"] for entry in entries], dtype=np.float64)
    groups = _chart_face_groups(uv_faces) if chart_groups is None else chart_groups
    normalized_offsets: dict[int, tuple[int, int]] = {}
    for chart_index, offset_px in chart_offsets_px.items():
        if chart_index < 0 or chart_index >= len(groups):
            raise ValueError("chart index is out of range")
        offset = (int(offset_px[0]), int(offset_px[1]))
        if offset != (0, 0):
            normalized_offsets[int(chart_index)] = offset
    if not normalized_offsets:
        return annotate_canonical_charts_document(
            source_document, chart_groups=groups
        )
    pixels = uv_faces * np.asarray((width, height), dtype=np.float64)
    for chart_index, offset in normalized_offsets.items():
        pixels[np.asarray(groups[chart_index], dtype=np.int32)] += np.asarray(
            offset, dtype=np.float64
        )
    result = copy.deepcopy(source_document)
    by_face = {int(entry["face"]): entry for entry in result["faces"]}
    scale = np.asarray((width, height), dtype=np.float64)
    for face_index, triangle in enumerate(pixels):
        by_face[face_index]["uv"] = (triangle / scale).tolist()
    result["integer_chart_offsets"] = {
        "chart_offsets_px": {
            str(chart): list(offset)
            for chart, offset in sorted(normalized_offsets.items())
        },
        "integer_translation_only": True,
        "topology_preserving": True,
        "density_preserving": True,
        "sampling_phase_preserving": True,
        "external_baseline_inputs": [],
    }
    return annotate_canonical_charts_document(result, chart_groups=groups)


def apply_integer_chart_offset_document(
    source_document: dict[str, Any],
    *,
    chart_index: int,
    offset_px: tuple[int, int],
    chart_groups: list[list[int]] | None = None,
) -> dict[str, Any]:
    """Convenience wrapper for one integer chart translation."""

    return apply_integer_chart_offsets_document(
        source_document,
        chart_offsets_px={chart_index: offset_px},
        chart_groups=chart_groups,
    )


def chart_local_phase_portfolio_documents(
    source_document: dict[str, Any],
    reference: SurfaceMetricReference,
    *,
    phase_steps: int = 8,
    phase_span_steps: int | None = None,
    phase_offset_x: float = 0.0,
    phase_offset_y: float = 0.0,
    bake_padding: int = 2,
    outer_padding: float = 5.0,
    render_weights: tuple[float, ...] = (1.0,),
) -> dict[float, dict[str, Any]]:
    """Return chart-phase candidates for several objective weights.

    Surface and render errors for every chart/phase are evaluated once and
    reused across all requested weights.  Each returned atlas must still pass
    the unchanged exact SAE, official FLIP, stretch, overlap, bounds, and
    gutter checks.
    """
    if phase_steps <= 0 or bake_padding < 0 or outer_padding < 0.0:
        raise ValueError("invalid chart-phase parameters")
    span_steps = phase_steps if phase_span_steps is None else phase_span_steps
    if span_steps <= 0 or span_steps > phase_steps:
        raise ValueError("phase span must be in [1, phase_steps]")
    weights = tuple(dict.fromkeys(float(weight) for weight in render_weights))
    if not weights or any(weight < 0.0 for weight in weights):
        raise ValueError("render weights must be nonempty and nonnegative")
    width = int(source_document["atlas_width"])
    height = int(source_document["atlas_height"])
    entries = sorted(source_document["faces"], key=lambda face: int(face["face"]))
    if len(entries) != len(reference.faces) or any(
        int(entry["face"]) != index for index, entry in enumerate(entries)
    ):
        raise ValueError("UV face order does not match the metric reference")
    uv_faces = np.asarray([entry["uv"] for entry in entries], dtype=np.float64)
    groups = _chart_face_groups(uv_faces)
    face_chart = np.full(len(entries), -1, dtype=np.int32)
    for chart, group in enumerate(groups):
        face_chart[np.asarray(group, dtype=np.int32)] = chart
    if np.any(face_chart < 0):
        raise ValueError("failed to assign every face to a UV chart")

    sample_charts = face_chart[reference.sample_face_indices]
    view_records: list[list[tuple[Any, ...]]] = [[] for _ in groups]
    render_size = int(reference.reference_render.shape[0])
    for view_index, gbuffer in enumerate(reference.view_gbuffers):
        selected_y, selected_x = np.nonzero(gbuffer.face_indices >= 0)
        selected_faces = gbuffer.face_indices[selected_y, selected_x]
        selected_charts = face_chart[selected_faces]
        order = np.argsort(selected_charts, kind="stable")
        sorted_charts = selected_charts[order]
        starts = np.flatnonzero(
            np.r_[True, sorted_charts[1:] != sorted_charts[:-1]]
        )
        ends = np.r_[starts[1:], len(order)]
        for start, end in zip(starts, ends, strict=True):
            indices = order[start:end]
            chart = int(sorted_charts[start])
            y = selected_y[indices]
            x = selected_x[indices]
            view_records[chart].append(
                (
                    selected_faces[indices],
                    gbuffer.barycentrics[y, x],
                    gbuffer.lighting[y, x],
                    reference.reference_render[
                        y, x + view_index * render_size
                    ],
                )
            )

    phases_x = [phase_offset_x + step / phase_steps for step in range(span_steps)]
    phases_y = [phase_offset_y + step / phase_steps for step in range(span_steps)]
    chosen: dict[float, list[tuple[float, float]]] = {
        weight: [] for weight in weights
    }
    chosen_scores: dict[float, list[float]] = {
        weight: [] for weight in weights
    }
    anchor_scores: dict[float, list[float]] = {
        weight: [] for weight in weights
    }
    pixel_scale = np.asarray((width, height), dtype=np.float64)
    for chart, group in enumerate(groups):
        # Chart connectivity uses BFS order, but the certified global baker
        # rasterizes faces in their original global order. OpenCV coverage at
        # shared raster edges is order-dependent, so keep that same order in
        # every local bake and derive all face lookups from it. This changes
        # neither chart membership nor chart order or packing geometry.
        group_indices = np.asarray(sorted(group), dtype=np.int32)
        global_to_local = np.full(len(entries), -1, dtype=np.int32)
        global_to_local[group_indices] = np.arange(
            len(group_indices), dtype=np.int32
        )
        chart_pixels = uv_faces[group_indices] * pixel_scale
        sample_indices = np.flatnonzero(sample_charts == chart)
        sample_local_faces = global_to_local[
            reference.sample_face_indices[sample_indices]
        ]
        best: dict[float, tuple[float, float, float] | None] = {
            weight: None for weight in weights
        }
        anchor_score: dict[float, float | None] = {
            weight: None for weight in weights
        }
        for phase_x in phases_x:
            for phase_y in phases_y:
                local_uv, local_width, local_height = _local_chart_uv(
                    chart_pixels,
                    phase_x,
                    phase_y,
                    bake_padding + 1,
                )
                if (
                    reference.source_uv_faces is not None
                    and reference.source_texture is not None
                ):
                    texture = bake_source_texture(
                        reference.source_uv_faces[group_indices],
                        reference.source_texture,
                        local_uv,
                        local_width,
                        local_height,
                        bake_padding,
                    )
                else:
                    texture = bake_metric_texture(
                        reference.signal_vertices,
                        reference.faces[group_indices],
                        local_uv,
                        local_width,
                        local_height,
                        bake_padding,
                    )
                texture = _rgb8_roundtrip(texture)
                surface_mse = 0.0
                if len(sample_indices):
                    sampled_uv = np.einsum(
                        "ni,nij->nj",
                        reference.sample_barycentrics[sample_indices],
                        local_uv[sample_local_faces],
                    )
                    reconstructed = bilinear_sample(texture, sampled_uv)
                    difference = (
                        reference.sample_reference_colors[sample_indices]
                        - reconstructed
                    )
                    surface_mse = float(np.mean(np.sum(difference * difference, axis=1)))

                render_squared_error = 0.0
                render_sample_count = 0
                for (
                    record_faces,
                    record_barycentrics,
                    record_lighting,
                    record_reference,
                ) in view_records[chart]:
                    record_local_faces = global_to_local[record_faces]
                    sampled_uv = np.einsum(
                        "ni,nij->nj",
                        record_barycentrics,
                        local_uv[record_local_faces],
                    )
                    reconstructed = np.clip(
                        bilinear_sample(texture, sampled_uv)
                        * record_lighting[:, None],
                        0.0,
                        1.0,
                    )
                    difference = record_reference - reconstructed
                    render_squared_error += float(np.sum(difference * difference))
                    render_sample_count += len(difference)
                render_mse = (
                    render_squared_error / render_sample_count
                    if render_sample_count
                    else 0.0
                )
                for weight in weights:
                    score = surface_mse + weight * render_mse
                    if phase_x == phases_x[0] and phase_y == phases_y[0]:
                        anchor_score[weight] = score
                    record = (score, phase_x, phase_y)
                    if best[weight] is None or record < best[weight]:
                        best[weight] = record
        for weight in weights:
            selected = best[weight]
            anchor = anchor_score[weight]
            assert selected is not None
            assert anchor is not None
            chosen[weight].append((selected[1], selected[2]))
            chosen_scores[weight].append(selected[0])
            anchor_scores[weight].append(anchor)

    results: dict[float, dict[str, Any]] = {}
    for weight in weights:
        phases = chosen[weight]
        result = apply_chart_phases_document(
            source_document,
            phases,
            outer_padding=outer_padding,
            chart_groups=groups,
        )
        result["chart_local_phase_refinement"] = {
            "semantics_version": CHART_PHASE_SEMANTICS_VERSION,
            "local_bake_face_order": "ascending_global_face_index",
            "phase_steps": phase_steps,
            "phase_span_steps": span_steps,
            "phase_offset_x_px": phase_offset_x,
            "phase_offset_y_px": phase_offset_y,
            "maximum_relative_phase_px": (span_steps - 1) / phase_steps,
            "phase_period_px": 1.0,
            "bake_padding_px": bake_padding,
            "outer_padding_px": outer_padding,
            "render_mse_weight": weight,
            "chart_count": len(groups),
            "nonzero_phase_chart_count": sum(
                phase_x != 0.0 or phase_y != 0.0
                for phase_x, phase_y in phases
            ),
            "chart_phases_px": [list(phase) for phase in phases],
            "chart_local_objective_improvements": [
                max(0.0, anchor - selected)
                for anchor, selected in zip(
                    anchor_scores[weight], chosen_scores[weight], strict=True
                )
            ],
            "topology_preserving": True,
            "density_preserving": True,
            "external_baseline_inputs": [],
        }
        results[weight] = result
    return results


def chart_local_phase_document(
    source_document: dict[str, Any],
    reference: SurfaceMetricReference,
    *,
    phase_steps: int = 8,
    phase_span_steps: int | None = None,
    phase_offset_x: float = 0.0,
    phase_offset_y: float = 0.0,
    bake_padding: int = 2,
    outer_padding: float = 5.0,
    render_weight: float = 1.0,
) -> dict[str, Any]:
    """Return one chart-locally phased copy minimizing RGB error."""

    return chart_local_phase_portfolio_documents(
        source_document,
        reference,
        phase_steps=phase_steps,
        phase_span_steps=phase_span_steps,
        phase_offset_x=phase_offset_x,
        phase_offset_y=phase_offset_y,
        bake_padding=bake_padding,
        outer_padding=outer_padding,
        render_weights=(render_weight,),
    )[float(render_weight)]
