"""Paper-facing storage, SAE, and FLIP metrics for a packed UV artifact.

When a corpus supplies diffuse albedo, the original face-corner UVs and image
define the reference surface signal.  Otherwise every method receives the same
continuous analytic RGB signal.  In both cases the signal is baked through the
method's final UVs, sampled back over the physical surface for Sander-style
signal approximation error (SAE), and rendered from two frozen views for
NVIDIA's official LDR-FLIP evaluator.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
import cv2
from PIL import Image

from sharedatlas.stored_texture import load_stored_texture

from sharedatlas.render_textured_model import (
    bilinear_sample,
    canonical_diagnostic_vertices,
    diagnostic_color,
    dilate_texture,
    load_obj,
    load_uv_layout,
    render_signal_view,
    render_view,
    project,
    barycentric_grid,
)


FLIP_REFERENCE = (
    "Andersson et al. 2020, official NVIDIA flip-evaluator 1.7"
)
SAE_REFERENCE = (
    "Sander et al. 2002 signal approximation error: area-uniform surface "
    "samples, RGB-vector L2 difference, RMS pooling"
)


@dataclass
class ViewGBuffer:
    face_indices: np.ndarray
    barycentrics: np.ndarray
    lighting: np.ndarray


@dataclass
class SurfaceMetricReference:
    vertices: np.ndarray
    faces: np.ndarray
    signal_vertices: np.ndarray
    sample_face_indices: np.ndarray
    sample_barycentrics: np.ndarray
    sample_reference_colors: np.ndarray
    view_gbuffers: list[ViewGBuffer]
    reference_render: np.ndarray
    repeat_mapped_member_components: int
    source_signal: str
    source_uv_faces: np.ndarray | None
    source_texture: np.ndarray | None


def load_obj_uv_faces(path: Path, expected_face_count: int) -> np.ndarray:
    """Load triangulated OBJ face-corner UVs in the physical face order."""
    texture_coordinates: list[tuple[float, float]] = []
    faces: list[tuple[int, int, int]] = []
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = raw_line.split()
        if not fields:
            continue
        if fields[0] == "vt":
            if len(fields) < 3:
                raise ValueError(f"Malformed OBJ texture coordinate in {path}")
            texture_coordinates.append((float(fields[1]), float(fields[2])))
        elif fields[0] == "f":
            if len(fields) != 4:
                raise ValueError("Only triangulated OBJ input is supported")
            indices: list[int] = []
            for corner in fields[1:4]:
                parts = corner.split("/")
                if len(parts) < 2 or not parts[1]:
                    raise ValueError(f"OBJ face is missing a texture coordinate: {path}")
                index = int(parts[1])
                indices.append(
                    index - 1 if index > 0 else len(texture_coordinates) + index
                )
            faces.append(tuple(indices))
    if len(faces) != expected_face_count:
        raise ValueError(
            f"OBJ has {len(faces)} UV faces but expected {expected_face_count}"
        )
    coordinates = np.asarray(texture_coordinates, dtype=np.float64)
    indices = np.asarray(faces, dtype=np.int32)
    if indices.size and (
        np.any(indices < 0) or np.any(indices >= len(texture_coordinates))
    ):
        raise ValueError(f"OBJ texture-coordinate index is out of range: {path}")
    return coordinates[indices]


def load_rgb_texture(path: Path) -> np.ndarray:
    """Load an image as an sRGB RGB array in [0, 1]."""
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0


def canonical_reference_vertices(
    vertices: np.ndarray,
    faces: np.ndarray,
    repeat_manifest_path: Path | None,
) -> tuple[np.ndarray, int]:
    """Assign every exact-repeat member its canonical continuous signal."""
    if repeat_manifest_path is None:
        return vertices.copy(), 0
    manifest = json.loads(repeat_manifest_path.read_text(encoding="utf-8"))
    selected_groups = []
    for group in manifest.get("repeat_groups", []):
        selected_groups.append(
            {
                "id": str(group["id"]),
                "canonical_component": int(group["canonical_component"]),
                "member_components": [
                    int(member["component"])
                    for member in group.get("members", [])
                ],
                "shared": True,
            }
        )
    return canonical_diagnostic_vertices(
        vertices,
        faces,
        {"repeat_groups": selected_groups},
        repeat_manifest_path,
    )


def area_uniform_surface_samples(
    vertices: np.ndarray,
    faces: np.ndarray,
    sample_count: int,
    *,
    stratum_offset: float = 0.5,
    sequence_offset: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic face IDs and barycentrics, uniform in 3D area."""
    if sample_count <= 0:
        raise ValueError("SAE sample count must be positive")
    if not 0.0 < stratum_offset < 1.0 or not 0.0 < sequence_offset < 1.0:
        raise ValueError("Surface sample offsets must lie strictly inside (0, 1)")
    triangle_vertices = vertices[faces]
    cross = np.cross(
        triangle_vertices[:, 1] - triangle_vertices[:, 0],
        triangle_vertices[:, 2] - triangle_vertices[:, 0],
    )
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    total_area = float(areas.sum())
    if not math.isfinite(total_area) or total_area <= 0.0:
        raise ValueError("Mesh has no positive-area surface for SAE")

    targets = (np.arange(sample_count, dtype=np.float64) + stratum_offset) * (
        total_area / sample_count
    )
    face_indices = np.searchsorted(np.cumsum(areas), targets, side="right")
    face_indices = np.minimum(face_indices, len(faces) - 1).astype(np.int32)

    # Two irrational rotations provide a deterministic low-discrepancy point
    # sequence.  The square-root transform makes the barycentrics uniform over
    # each selected triangle.
    indices = np.arange(sample_count, dtype=np.float64) + sequence_offset
    first = np.mod(indices * 0.7548776662466927, 1.0)
    second = np.mod(indices * 0.5698402909980532, 1.0)
    root = np.sqrt(first)
    barycentrics = np.column_stack(
        (1.0 - root, root * (1.0 - second), root * second)
    )
    return face_indices, barycentrics


def signal_approximation_error(
    geometry_vertices: np.ndarray,
    signal_vertices: np.ndarray,
    faces: np.ndarray,
    uv_faces: np.ndarray,
    texture: np.ndarray,
    sample_count: int,
) -> dict:
    """Measure SAE as the RMS RGB-vector error on area-uniform samples."""
    face_indices, barycentrics = area_uniform_surface_samples(
        geometry_vertices, faces, sample_count
    )
    sampled_faces = faces[face_indices]
    signal_positions = np.einsum(
        "ni,nij->nj", barycentrics, signal_vertices[sampled_faces]
    )
    sampled_uv = np.einsum(
        "ni,nij->nj", barycentrics, uv_faces[face_indices]
    )
    signal_minimum = signal_vertices.min(axis=0)
    signal_span = np.maximum(
        signal_vertices.max(axis=0) - signal_minimum, 1e-12
    )
    reference = diagnostic_color(signal_positions, signal_minimum, signal_span)
    reconstructed = bilinear_sample(texture, sampled_uv)
    squared_l2 = np.sum((reference - reconstructed) ** 2, axis=1)
    point_l2 = np.sqrt(squared_l2)
    sae_rgb01 = float(np.sqrt(np.mean(squared_l2)))
    return {
        "metric": "signal approximation error",
        "reference": SAE_REFERENCE,
        "lower_is_better": True,
        "ideal": 0.0,
        "sample_count": int(sample_count),
        "sampling_domain": "physical 3D surface area",
        "signal": "continuous correspondence-aware diagnostic RGB",
        "sae_rgb01": sae_rgb01,
        "sae_rgb255": 255.0 * sae_rgb01,
        "point_error_p95_rgb01": float(np.quantile(point_l2, 0.95)),
        "point_error_max_rgb01": float(point_l2.max()),
    }


def bake_metric_texture(
    signal_vertices: np.ndarray,
    faces: np.ndarray,
    uv_faces: np.ndarray,
    width: int,
    height: int,
    padding: int,
) -> np.ndarray:
    """Rasterize a diagnostic bake with an OpenCV face-ID pass.

    Pixel-center barycentrics and signal evaluation remain identical to the
    reference implementation.  OpenCV only replaces tens of thousands of
    Python bounding-box loops with deterministic triangle-ID rasterization.
    """
    texture = np.full((height, width, 3), 0.08, dtype=np.float64)
    face_map = np.full((height, width), -1, dtype=np.int32)
    pixel_triangles = np.empty((len(faces), 3, 2), dtype=np.float64)
    pixel_triangles[:, :, 0] = uv_faces[:, :, 0] * width
    pixel_triangles[:, :, 1] = (1.0 - uv_faces[:, :, 1]) * height
    fixed_scale = 256.0
    for face_index, points in enumerate(pixel_triangles):
        fixed = np.rint((points - 0.5) * fixed_scale).astype(np.int32)
        cv2.fillConvexPoly(
            face_map,
            fixed,
            int(face_index),
            lineType=cv2.LINE_8,
            shift=8,
        )
    selected_y, selected_x = np.nonzero(face_map >= 0)
    if selected_y.size:
        selected_faces = face_map[selected_y, selected_x]
        points = pixel_triangles[selected_faces]
        sample_x = selected_x.astype(np.float64) + 0.5
        sample_y = selected_y.astype(np.float64) + 0.5
        a, b, c = points[:, 0], points[:, 1], points[:, 2]
        denominator = (
            (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0])
            + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        )
        valid = np.abs(denominator) > 1e-14
        first = np.zeros_like(denominator)
        second = np.zeros_like(denominator)
        first[valid] = (
            (b[valid, 1] - c[valid, 1]) * (sample_x[valid] - c[valid, 0])
            + (c[valid, 0] - b[valid, 0])
            * (sample_y[valid] - c[valid, 1])
        ) / denominator[valid]
        second[valid] = (
            (c[valid, 1] - a[valid, 1]) * (sample_x[valid] - c[valid, 0])
            + (a[valid, 0] - c[valid, 0])
            * (sample_y[valid] - c[valid, 1])
        ) / denominator[valid]
        weights = np.column_stack((first, second, 1.0 - first - second))
        valid &= np.all(weights >= -2e-3, axis=1)
        selected_y = selected_y[valid]
        selected_x = selected_x[valid]
        selected_faces = selected_faces[valid]
        weights = weights[valid]
        positions = np.einsum(
            "ni,nij->nj", weights, signal_vertices[faces[selected_faces]]
        )
        signal_minimum = signal_vertices.min(axis=0)
        signal_span = np.maximum(
            signal_vertices.max(axis=0) - signal_minimum, 1e-12
        )
        texture[selected_y, selected_x] = diagnostic_color(
            positions, signal_minimum, signal_span
        )
    covered = np.zeros((height, width), dtype=bool)
    covered[selected_y, selected_x] = True
    dilate_texture(texture, covered, padding)
    return np.clip(texture, 0.0, 1.0)


def rasterized_covered_pixel_count(
    uv_faces: np.ndarray, width: int, height: int
) -> int:
    """Count covered centers with the independent validator's raster rule.

    This mirrors ``cpp/src/raster_validator.cpp``: atlas coordinates use the
    full width and height, samples are pixel centers, and shared edges follow
    the top-left convention.  Keeping this separate from the texture baker is
    important because OpenCV's polygon inclusion rule is not identical.
    """
    covered = np.zeros((height, width), dtype=bool)
    epsilon = 1e-10
    for normalized in uv_faces:
        triangle = np.asarray(normalized, dtype=np.float64).copy()
        triangle[:, 0] *= width
        triangle[:, 1] *= height
        twice_area = float(
            (triangle[1, 0] - triangle[0, 0])
            * (triangle[2, 1] - triangle[0, 1])
            - (triangle[1, 1] - triangle[0, 1])
            * (triangle[2, 0] - triangle[0, 0])
        )
        if abs(twice_area) <= 1e-14:
            continue
        if twice_area < 0.0:
            triangle[[1, 2]] = triangle[[2, 1]]
        minimum = triangle.min(axis=0)
        maximum = triangle.max(axis=0)
        min_x = max(0, int(math.ceil(float(minimum[0]) - 0.5)))
        max_x = min(width - 1, int(math.floor(float(maximum[0]) - 0.5)))
        min_y = max(0, int(math.ceil(float(minimum[1]) - 0.5)))
        max_y = min(height - 1, int(math.floor(float(maximum[1]) - 0.5)))
        if min_x > max_x or min_y > max_y:
            continue
        sample_x = np.arange(min_x, max_x + 1, dtype=np.float64) + 0.5
        for y in range(min_y, max_y + 1):
            sample_y = y + 0.5
            inside = np.ones(len(sample_x), dtype=bool)
            for edge_index in range(3):
                a = triangle[edge_index]
                b = triangle[(edge_index + 1) % 3]
                edge_x = b[0] - a[0]
                edge_y = b[1] - a[1]
                values = edge_x * (sample_y - a[1]) - edge_y * (
                    sample_x - a[0]
                )
                top_left = edge_y > 1e-12 or (
                    abs(edge_y) <= 1e-12 and edge_x < 0.0
                )
                inside &= (values > epsilon) | (
                    (np.abs(values) <= epsilon) & top_left
                )
            covered[y, min_x : max_x + 1] |= inside
    return int(np.count_nonzero(covered))


def bake_source_texture(
    source_uv_faces: np.ndarray,
    source_texture: np.ndarray,
    packed_uv_faces: np.ndarray,
    width: int,
    height: int,
    padding: int,
) -> np.ndarray:
    """Resample a source-UV albedo image into a method's packed atlas."""
    texture = np.full((height, width, 3), 0.08, dtype=np.float64)
    face_map = np.full((height, width), -1, dtype=np.int32)
    pixel_triangles = np.empty((len(packed_uv_faces), 3, 2), dtype=np.float64)
    pixel_triangles[:, :, 0] = packed_uv_faces[:, :, 0] * width
    pixel_triangles[:, :, 1] = (1.0 - packed_uv_faces[:, :, 1]) * height
    fixed_scale = 256.0
    for face_index, points in enumerate(pixel_triangles):
        fixed = np.rint((points - 0.5) * fixed_scale).astype(np.int32)
        cv2.fillConvexPoly(
            face_map,
            fixed,
            int(face_index),
            lineType=cv2.LINE_8,
            shift=8,
        )
    selected_y, selected_x = np.nonzero(face_map >= 0)
    if selected_y.size:
        selected_faces = face_map[selected_y, selected_x]
        points = pixel_triangles[selected_faces]
        sample_x = selected_x.astype(np.float64) + 0.5
        sample_y = selected_y.astype(np.float64) + 0.5
        a, b, c = points[:, 0], points[:, 1], points[:, 2]
        denominator = (
            (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0])
            + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        )
        valid = np.abs(denominator) > 1e-14
        first = np.zeros_like(denominator)
        second = np.zeros_like(denominator)
        first[valid] = (
            (b[valid, 1] - c[valid, 1]) * (sample_x[valid] - c[valid, 0])
            + (c[valid, 0] - b[valid, 0])
            * (sample_y[valid] - c[valid, 1])
        ) / denominator[valid]
        second[valid] = (
            (c[valid, 1] - a[valid, 1]) * (sample_x[valid] - c[valid, 0])
            + (a[valid, 0] - c[valid, 0])
            * (sample_y[valid] - c[valid, 1])
        ) / denominator[valid]
        weights = np.column_stack((first, second, 1.0 - first - second))
        valid &= np.all(weights >= -2e-3, axis=1)
        selected_y = selected_y[valid]
        selected_x = selected_x[valid]
        selected_faces = selected_faces[valid]
        weights = weights[valid]
        source_uv = np.einsum(
            "ni,nij->nj", weights, source_uv_faces[selected_faces]
        )
        texture[selected_y, selected_x] = bilinear_sample(
            source_texture, source_uv
        )
    covered = np.zeros((height, width), dtype=bool)
    covered[selected_y, selected_x] = True
    dilate_texture(texture, covered, padding)
    return np.clip(texture, 0.0, 1.0)


def _rgb8_roundtrip(texture: np.ndarray) -> np.ndarray:
    """Return the exact finite-resolution representation used by the paper."""
    return np.uint8(np.clip(texture * 255.0 + 0.5, 0.0, 255.0)).astype(
        np.float64
    ) / 255.0


def retile_carved_texture(
    source_texture: np.ndarray,
    packed_uv_faces: np.ndarray,
    artifact: dict,
    width: int,
    height: int,
    padding: int,
) -> np.ndarray:
    """Copy a source RGB8 atlas through rigid carving-piece transforms.

    A freshly introduced cut changes bilinear filtering if its empty gutter is
    synthesized from only one side of the cut.  The carver therefore records
    the original atlas coordinates and its exact integer rigid transform for
    every piece.  This routine copies the corresponding source texels into
    both the piece interior and its padding halo, retaining the original
    finite-resolution reconstruction on the surface.
    """
    retiling = artifact.get("texture_retiling")
    if not isinstance(retiling, dict):
        raise ValueError("carved texture artifact is missing retiling metadata")
    entries = artifact.get("faces", [])
    if len(entries) != len(packed_uv_faces):
        raise ValueError("carved texture face metadata is incomplete")
    face_piece = np.asarray(
        [int(entry["chart"]) for entry in entries], dtype=np.int32
    )
    records = {
        int(record["piece"]): record for record in retiling.get("pieces", [])
    }
    declared_pieces = set(int(value) for value in np.unique(face_piece))
    if set(records) != declared_pieces:
        raise ValueError("carved texture piece transforms are incomplete")

    piece_masks: dict[int, np.ndarray] = {}
    interior_owner = np.full((height, width), -1, dtype=np.int32)
    for piece in sorted(declared_pieces):
        mask = np.zeros((height, width), dtype=np.uint8)
        for face_index in np.flatnonzero(face_piece == piece):
            points = np.empty((3, 2), dtype=np.float64)
            points[:, 0] = packed_uv_faces[face_index, :, 0] * width
            points[:, 1] = (
                1.0 - packed_uv_faces[face_index, :, 1]
            ) * height
            fixed = np.rint((points - 0.5) * 256.0).astype(np.int32)
            cv2.fillConvexPoly(
                mask, fixed, 1, lineType=cv2.LINE_8, shift=8
            )
        overlap = mask.astype(bool) & (interior_owner >= 0)
        if np.any(overlap):
            raise ValueError("carved texture pieces overlap during retiling")
        interior_owner[mask.astype(bool)] = piece
        piece_masks[piece] = mask

    # Protect every piece interior first. Padding ownership is deterministic;
    # a valid atlas with the declared gutter has no conflicting filter support.
    support_owner = interior_owner.copy()
    kernel = np.ones((2 * padding + 1, 2 * padding + 1), dtype=np.uint8)
    for piece in sorted(declared_pieces):
        support = cv2.dilate(piece_masks[piece], kernel).astype(bool)
        support_owner[support & (support_owner < 0)] = piece

    output = np.full((height, width, 3), 0.08, dtype=np.float64)
    source_height, source_width = source_texture.shape[:2]
    if source_width != int(retiling["source_atlas_width"]) or source_height != int(
        retiling["source_atlas_height"]
    ):
        raise ValueError("source texture dimensions do not match retiling metadata")
    for piece in sorted(declared_pieces):
        rows, columns = np.nonzero(support_owner == piece)
        if rows.size == 0:
            continue
        record = records[piece]
        target = np.column_stack(
            (
                columns.astype(np.float64) + 0.5,
                height - (rows.astype(np.float64) + 0.5),
            )
        )
        if "target_from_source_linear" in record:
            linear = np.asarray(
                record["target_from_source_linear"], dtype=np.float64
            )
            if linear.shape != (2, 2) or abs(np.linalg.det(linear) - 1.0) > 1e-9:
                raise ValueError("retiling transform is not a proper rigid map")
            offset = np.asarray(
                record["target_from_source_offset_px"], dtype=np.float64
            )
            source_pixels = (target - offset) @ np.linalg.inv(linear)
        else:
            origin = np.asarray(
                record["source_origin_px"], dtype=np.float64
            )
            placement = np.asarray(
                record["placement_px"], dtype=np.float64
            )
            shifted = target - placement
            if bool(record["quarter_turned"]):
                mask_width = int(record["source_mask_shape_px"][1])
                local = np.column_stack(
                    (mask_width - shifted[:, 1], shifted[:, 0])
                )
            else:
                local = shifted
            source_pixels = local + origin
        source_uv = source_pixels / np.asarray(
            (source_width, source_height), dtype=np.float64
        )
        output[rows, columns] = bilinear_sample(source_texture, source_uv)
    return np.clip(output, 0.0, 1.0)


def bake_layout_texture(
    reference: SurfaceMetricReference,
    uv_faces: np.ndarray,
    width: int,
    height: int,
    padding: int,
    artifact: dict,
) -> tuple[np.ndarray, str]:
    """Load a bound RGB8 output, bake a legacy layout, or retile its source."""
    retiling = artifact.get("texture_retiling")
    stored = artifact.get("stored_texture")
    if retiling is not None and stored is not None:
        raise ValueError("a top-level stored texture cannot override retiling lineage")
    if stored is not None:
        return (load_stored_texture(stored, uv_faces, width, height,
                                    [entry["face"] for entry in artifact["faces"]]),
                "explicit hash-bound RGB8 output texture")
    if isinstance(retiling, dict):
        source_uv_faces = np.asarray(
            retiling.get("source_uv_faces", []), dtype=np.float64
        )
        if source_uv_faces.shape != uv_faces.shape:
            raise ValueError("carved source UV lineage has the wrong shape")
        source_width = int(retiling["source_atlas_width"])
        source_height = int(retiling["source_atlas_height"])
        source_stored = retiling.get("source_stored_texture")
        if source_stored is not None:
            source_atlas = load_stored_texture(source_stored, source_uv_faces, source_width, source_height,
                                               retiling.get("source_face_ids"))
        elif reference.source_uv_faces is not None and reference.source_texture is not None:
            source_atlas = bake_source_texture(
                reference.source_uv_faces,
                reference.source_texture,
                source_uv_faces,
                source_width,
                source_height,
                padding,
            )
        else:
            source_atlas = bake_metric_texture(
                reference.signal_vertices,
                reference.faces,
                source_uv_faces,
                source_width,
                source_height,
                padding,
            )
        return (
            retile_carved_texture(
                _rgb8_roundtrip(source_atlas),
                uv_faces,
                artifact,
                width,
                height,
                padding,
            ),
            "content-preserving rigid RGB8 texture retiling",
        )
    if reference.source_uv_faces is not None and reference.source_texture is not None:
        return (
            bake_source_texture(
                reference.source_uv_faces,
                reference.source_texture,
                uv_faces,
                width,
                height,
                padding,
            ),
            "deterministic pixel-center bilinear bake",
        )
    return (
        bake_metric_texture(
            reference.signal_vertices,
            reference.faces,
            uv_faces,
            width,
            height,
            padding,
        ),
        "deterministic pixel-center bilinear bake",
    )


def build_view_gbuffer(
    vertices: np.ndarray,
    faces: np.ndarray,
    size: int,
    azimuth: float,
    elevation: float,
) -> ViewGBuffer:
    projected, depth = project(vertices, azimuth, elevation)
    minimum = projected.min(axis=0)
    span = np.maximum(projected.max(axis=0) - minimum, 1e-12)
    scale = 0.90 * (size - 1) / max(span)
    offset = 0.5 * np.array([size - 1, size - 1]) - scale * (
        minimum + 0.5 * span
    )
    pixels = projected * scale + offset
    pixels[:, 1] = size - 1 - pixels[:, 1]
    face_map = np.full((size, size), -1, dtype=np.int32)
    barycentrics = np.zeros((size, size, 3), dtype=np.float64)
    z_buffer = np.full((size, size), -np.inf, dtype=np.float64)
    for face_index, face in enumerate(faces):
        raster = barycentric_grid(pixels[face], size, size)
        if raster is None:
            continue
        grid_x, grid_y, weights, inside = raster
        candidate_depth = weights @ depth[face]
        visible = inside & (candidate_depth > z_buffer[grid_y, grid_x])
        if not np.any(visible):
            continue
        selected_y = grid_y[visible]
        selected_x = grid_x[visible]
        face_map[selected_y, selected_x] = face_index
        barycentrics[selected_y, selected_x] = weights[visible]
        z_buffer[selected_y, selected_x] = candidate_depth[visible]
    face_normals = np.cross(
        vertices[faces[:, 1]] - vertices[faces[:, 0]],
        vertices[faces[:, 2]] - vertices[faces[:, 0]],
    )
    lengths = np.linalg.norm(face_normals, axis=1)
    light = np.asarray([0.35, -0.42, 0.84], dtype=np.float64)
    light /= np.linalg.norm(light)
    per_face_lighting = np.full(len(faces), 0.45, dtype=np.float64)
    nondegenerate = lengths > 1e-14
    per_face_lighting[nondegenerate] = 0.42 + 0.58 * np.abs(
        (face_normals[nondegenerate] / lengths[nondegenerate, None]) @ light
    )
    lighting = np.ones((size, size), dtype=np.float64)
    visible = face_map >= 0
    lighting[visible] = per_face_lighting[face_map[visible]]
    return ViewGBuffer(face_map, barycentrics, lighting)


def render_gbuffer_signal(
    gbuffer: ViewGBuffer,
    signal_vertices: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    size = gbuffer.face_indices.shape[0]
    image = np.full((size, size, 3), [0.94, 0.95, 0.97], dtype=np.float64)
    selected_y, selected_x = np.nonzero(gbuffer.face_indices >= 0)
    face_indices = gbuffer.face_indices[selected_y, selected_x]
    weights = gbuffer.barycentrics[selected_y, selected_x]
    positions = np.einsum(
        "ni,nij->nj", weights, signal_vertices[faces[face_indices]]
    )
    signal_minimum = signal_vertices.min(axis=0)
    signal_span = np.maximum(signal_vertices.max(axis=0) - signal_minimum, 1e-12)
    colors = diagnostic_color(positions, signal_minimum, signal_span)
    image[selected_y, selected_x] = np.clip(
        colors * gbuffer.lighting[selected_y, selected_x, None], 0.0, 1.0
    )
    return image


def render_gbuffer_texture(
    gbuffer: ViewGBuffer,
    uv_faces: np.ndarray,
    texture: np.ndarray,
) -> np.ndarray:
    size = gbuffer.face_indices.shape[0]
    image = np.full((size, size, 3), [0.94, 0.95, 0.97], dtype=np.float64)
    selected_y, selected_x = np.nonzero(gbuffer.face_indices >= 0)
    face_indices = gbuffer.face_indices[selected_y, selected_x]
    weights = gbuffer.barycentrics[selected_y, selected_x]
    sampled_uv = np.einsum(
        "ni,nij->nj", weights, uv_faces[face_indices]
    )
    colors = bilinear_sample(texture, sampled_uv)
    image[selected_y, selected_x] = np.clip(
        colors * gbuffer.lighting[selected_y, selected_x, None], 0.0, 1.0
    )
    return image


def prepare_surface_reference(
    mesh_path: Path,
    repeat_manifest_path: Path | None,
    sae_samples: int,
    render_size: int,
    source_texture_path: Path | None = None,
) -> SurfaceMetricReference:
    vertices, faces = load_obj(mesh_path)
    source_uv_faces: np.ndarray | None = None
    source_texture: np.ndarray | None = None
    if source_texture_path is None:
        signal_vertices, mapped_components = canonical_reference_vertices(
            vertices, faces, repeat_manifest_path
        )
        source_signal = "continuous correspondence-aware diagnostic RGB"
    else:
        signal_vertices = vertices.copy()
        mapped_components = 0
        source_uv_faces = load_obj_uv_faces(mesh_path, len(faces))
        source_texture = load_rgb_texture(source_texture_path)
        source_signal = "source diffuse albedo sampled through original UVs"
    sample_face_indices, sample_barycentrics = area_uniform_surface_samples(
        vertices, faces, sae_samples
    )
    if source_uv_faces is None or source_texture is None:
        sample_positions = np.einsum(
            "ni,nij->nj",
            sample_barycentrics,
            signal_vertices[faces[sample_face_indices]],
        )
        signal_minimum = signal_vertices.min(axis=0)
        signal_span = np.maximum(
            signal_vertices.max(axis=0) - signal_minimum, 1e-12
        )
        sample_reference_colors = diagnostic_color(
            sample_positions, signal_minimum, signal_span
        )
    else:
        sample_source_uv = np.einsum(
            "ni,nij->nj",
            sample_barycentrics,
            source_uv_faces[sample_face_indices],
        )
        sample_reference_colors = bilinear_sample(
            source_texture, sample_source_uv
        )
    gbuffers = [
        build_view_gbuffer(vertices, faces, render_size, azimuth, 34.0)
        for azimuth in (-58.0, 122.0)
    ]
    if source_uv_faces is None or source_texture is None:
        reference_views = [
            render_gbuffer_signal(gbuffer, signal_vertices, faces)
            for gbuffer in gbuffers
        ]
    else:
        reference_views = [
            render_gbuffer_texture(gbuffer, source_uv_faces, source_texture)
            for gbuffer in gbuffers
        ]
    reference_render = np.concatenate(reference_views, axis=1)
    return SurfaceMetricReference(
        vertices=vertices,
        faces=faces,
        signal_vertices=signal_vertices,
        sample_face_indices=sample_face_indices,
        sample_barycentrics=sample_barycentrics,
        sample_reference_colors=sample_reference_colors,
        view_gbuffers=gbuffers,
        reference_render=reference_render,
        repeat_mapped_member_components=mapped_components,
        source_signal=source_signal,
        source_uv_faces=source_uv_faces,
        source_texture=source_texture,
    )


def cached_signal_approximation_error(
    reference: SurfaceMetricReference,
    uv_faces: np.ndarray,
    texture: np.ndarray,
) -> dict:
    sampled_uv = np.einsum(
        "ni,nij->nj",
        reference.sample_barycentrics,
        uv_faces[reference.sample_face_indices],
    )
    reconstructed = bilinear_sample(texture, sampled_uv)
    squared_l2 = np.sum(
        (reference.sample_reference_colors - reconstructed) ** 2, axis=1
    )
    point_l2 = np.sqrt(squared_l2)
    sae_rgb01 = float(np.sqrt(np.mean(squared_l2)))
    return {
        "metric": "signal approximation error",
        "reference": SAE_REFERENCE,
        "lower_is_better": True,
        "ideal": 0.0,
        "sample_count": int(len(reference.sample_face_indices)),
        "sampling_domain": "physical 3D surface area",
        "signal": reference.source_signal,
        "sae_rgb01": sae_rgb01,
        "sae_rgb255": 255.0 * sae_rgb01,
        "point_error_p95_rgb01": float(np.quantile(point_l2, 0.95)),
        "point_error_max_rgb01": float(point_l2.max()),
    }


def save_rgb8(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = np.uint8(np.clip(image * 255.0 + 0.5, 0.0, 255.0))
    Image.fromarray(encoded).save(
        path, format="PNG", compress_level=9, optimize=False
    )


def render_pair(
    vertices: np.ndarray,
    signal_vertices: np.ndarray,
    faces: np.ndarray,
    uv_faces: np.ndarray,
    texture: np.ndarray,
    size: int,
) -> tuple[np.ndarray, np.ndarray]:
    references = []
    tests = []
    for azimuth in (-58.0, 122.0):
        references.append(
            render_signal_view(
                vertices, signal_vertices, faces, size, azimuth, 34.0
            )
        )
        test, _, _, _ = render_view(
            vertices, faces, uv_faces, texture, size, azimuth, 34.0
        )
        tests.append(test)
    return np.concatenate(references, axis=1), np.concatenate(tests, axis=1)


def official_flip(
    reference: np.ndarray,
    test: np.ndarray,
    pixels_per_degree: float,
) -> tuple[dict, np.ndarray]:
    try:
        import flip_evaluator
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Official FLIP is required; install the pinned flip-evaluator==1.7"
        ) from error
    scalar_map, mean_error, parameters = flip_evaluator.evaluate(
        reference.astype(np.float32),
        test.astype(np.float32),
        "LDR",
        inputsRGB=True,
        applyMagma=False,
        computeMeanError=True,
        parameters={"ppd": float(pixels_per_degree)},
    )
    color_map, _, _ = flip_evaluator.evaluate(
        reference.astype(np.float32),
        test.astype(np.float32),
        "LDR",
        inputsRGB=True,
        applyMagma=True,
        computeMeanError=False,
        parameters={"ppd": float(pixels_per_degree)},
    )
    values = np.asarray(scalar_map, dtype=np.float64).reshape(-1)
    return (
        {
            "metric": "LDR-FLIP",
            "reference": FLIP_REFERENCE,
            "lower_is_better": True,
            "ideal": 0.0,
            "mean": float(mean_error),
            "p95": float(np.quantile(values, 0.95)),
            "maximum": float(values.max()),
            "pixels_per_degree": float(parameters["ppd"]),
            "input_encoding": "sRGB LDR",
            "view_count": 2,
        },
        np.asarray(color_map, dtype=np.float64),
    )


def official_flip_mean(
    reference: np.ndarray,
    test: np.ndarray,
    pixels_per_degree: float,
) -> float:
    """Return the exact official mean FLIP without building a color map.

    Candidate search needs the same scalar used for final certification, but
    not the second evaluator pass that only colorizes the diagnostic image.
    The accepted candidate is still rerun through :func:`official_flip` so the
    paper artifacts and all reported fields are produced by the full path.
    """
    try:
        import flip_evaluator
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Official FLIP is required; install the pinned flip-evaluator==1.7"
        ) from error
    _, mean_error, _ = flip_evaluator.evaluate(
        reference.astype(np.float32),
        test.astype(np.float32),
        "LDR",
        inputsRGB=True,
        applyMagma=False,
        computeMeanError=True,
        parameters={"ppd": float(pixels_per_degree)},
    )
    return float(mean_error)


def probe_surface_quality_metrics(
    reference: SurfaceMetricReference,
    uv_path: Path,
    *,
    padding: int,
    pixels_per_degree: float,
    maximum_sae_rgb255: float | None = None,
) -> dict:
    """Evaluate the exact SAE and mean FLIP constraints without artifacts.

    This is a search-only fast path.  It uses the same RGB8 atlas, dense SAE
    samples, frozen views, and official FLIP evaluator as final reporting.
    Only PNG encoding, coverage rasterization, and FLIP-map colorization are
    deferred until a candidate has passed both visual constraints.
    """
    uv_faces, atlas_width, atlas_height, artifact = load_uv_layout(
        uv_path, len(reference.faces)
    )
    texture, _ = bake_layout_texture(
        reference,
        uv_faces,
        atlas_width,
        atlas_height,
        padding,
        artifact,
    )
    texture = _rgb8_roundtrip(texture)
    sae = cached_signal_approximation_error(reference, uv_faces, texture)
    sae_rgb255 = float(sae["sae_rgb255"])
    if (
        maximum_sae_rgb255 is not None
        and sae_rgb255 > maximum_sae_rgb255
    ):
        return {
            "sae_rgb255": sae_rgb255,
            "flip_mean": math.inf,
            "flip_evaluated": False,
            "rejection": "SAE exceeds the declared guard",
        }
    test_render = np.concatenate(
        [
            render_gbuffer_texture(gbuffer, uv_faces, texture)
            for gbuffer in reference.view_gbuffers
        ],
        axis=1,
    )
    return {
        "sae_rgb255": sae_rgb255,
        "flip_mean": official_flip_mean(
            reference.reference_render, test_render, pixels_per_degree
        ),
        "flip_evaluated": True,
    }


def evaluate_surface_metrics(
    mesh_path: Path,
    uv_path: Path,
    *,
    input_resolution: int,
    input_texture_texels: int | None = None,
    source_texture_path: Path | None = None,
    repeat_manifest_path: Path | None,
    sae_samples: int,
    render_size: int,
    pixels_per_degree: float,
    padding: int,
    atlas_output: Path,
    reference_render_output: Path,
    test_render_output: Path,
    flip_output: Path,
    reference_cache: SurfaceMetricReference | None = None,
    precomputed_unique_covered_pixels: int | None = None,
) -> dict:
    started = time.perf_counter()
    reference = reference_cache or prepare_surface_reference(
        mesh_path,
        repeat_manifest_path,
        sae_samples,
        render_size,
        source_texture_path,
    )
    faces = reference.faces
    uv_faces, atlas_width, atlas_height, artifact = load_uv_layout(
        uv_path, len(faces)
    )
    texture, reconstruction_method = bake_layout_texture(
        reference,
        uv_faces,
        atlas_width,
        atlas_height,
        padding,
        artifact,
    )
    retiling_metadata = artifact.get("texture_retiling")
    has_stored_source = isinstance(retiling_metadata, dict) and retiling_metadata.get("source_stored_texture") is not None
    reconstruction = {
        "method": reconstruction_method,
        "paper_protocol": (
            "explicit RGB8 output texture evaluated with the unchanged surface and rendering metrics"
            if artifact.get("stored_texture") is not None
            or has_stored_source
            else "surface signal sampled at regular texture-grid centers"
        ),
    }
    if artifact.get("stored_texture") is not None:
        reconstruction["stored_texture"] = artifact["stored_texture"]
        reconstruction["optimization"] = artifact.get("texture_reconstruction_optimization", {})
    elif has_stored_source:
        reconstruction["source_stored_texture"] = artifact["texture_retiling"]["source_stored_texture"]
    # SAE and FLIP evaluate the actual RGB8 atlas representation written below,
    # rather than an unquantized in-memory precursor.
    texture = _rgb8_roundtrip(texture)
    reconstruction["evaluated_representation"] = "encoded RGB8 texels"
    save_rgb8(atlas_output, texture)
    sae = cached_signal_approximation_error(reference, uv_faces, texture)
    reference_render = reference.reference_render
    test_render = np.concatenate(
        [
            render_gbuffer_texture(gbuffer, uv_faces, texture)
            for gbuffer in reference.view_gbuffers
        ],
        axis=1,
    )
    flip, flip_image = official_flip(
        reference_render, test_render, pixels_per_degree
    )
    save_rgb8(reference_render_output, reference_render)
    save_rgb8(test_render_output, test_render)
    save_rgb8(flip_output, flip_image)

    input_texels = (
        int(input_texture_texels)
        if input_texture_texels is not None
        else int(input_resolution) * int(input_resolution)
    )
    if input_texels <= 0:
        raise ValueError("input texture texel count must be positive")
    output_texels = int(atlas_width) * int(atlas_height)
    if precomputed_unique_covered_pixels is None:
        unique_covered_pixels = rasterized_covered_pixel_count(
            uv_faces, atlas_width, atlas_height
        )
    else:
        unique_covered_pixels = int(precomputed_unique_covered_pixels)
        if not 0 <= unique_covered_pixels <= output_texels:
            raise ValueError("precomputed coverage is outside the output atlas")
    texel_ratio = output_texels / input_texels
    input_rgb8_bytes = 3 * input_texels
    output_rgb8_bytes = 3 * output_texels
    return {
        "protocol": {
            "development_only": True,
            "source_signal": reference.source_signal,
            "repeat_policy": (
                "all exact-repeat manifest members receive canonical signal"
            ),
            "atlas_encoding": "RGB8 PNG, compression level 9",
            "input_resolution": int(input_resolution),
            "input_texture_texels": input_texels,
            "source_texture": (
                str(source_texture_path.resolve())
                if source_texture_path is not None
                else None
            ),
            "padding_pixels": int(padding),
        },
        "texture_reconstruction": reconstruction,
        "storage": {
            "input_texture_texels": input_texels,
            "output_texture_texels": output_texels,
            "unique_covered_pixels": unique_covered_pixels,
            "occupancy": unique_covered_pixels / output_texels,
            "output_to_input_texel_ratio": texel_ratio,
            "compression_ratio": 1.0 - texel_ratio,
            "input_uncompressed_rgb8_bytes": input_rgb8_bytes,
            "output_uncompressed_rgb8_bytes": output_rgb8_bytes,
            "encoded_png_bytes": atlas_output.stat().st_size,
        },
        "sae": sae,
        "flip": flip,
        "repeat_mapped_member_components": int(
            reference.repeat_mapped_member_components
        ),
        "artifacts": {
            "atlas": str(atlas_output.resolve()),
            "reference_render": str(reference_render_output.resolve()),
            "test_render": str(test_render_output.resolve()),
            "flip_error_map": str(flip_output.resolve()),
        },
        "evaluation_runtime_ms": 1000.0 * (time.perf_counter() - started),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mesh", type=Path)
    parser.add_argument("uv_json", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--input-resolution", type=int, required=True)
    parser.add_argument("--input-texture-texels", type=int)
    parser.add_argument("--source-texture", type=Path)
    parser.add_argument("--repeat-manifest", type=Path)
    parser.add_argument("--sae-samples", type=int, default=200_000)
    parser.add_argument("--render-size", type=int, default=512)
    parser.add_argument("--pixels-per-degree", type=float, default=67.0)
    parser.add_argument("--padding", type=int, default=2)
    parser.add_argument("--atlas-output", type=Path, required=True)
    parser.add_argument("--reference-render-output", type=Path, required=True)
    parser.add_argument("--test-render-output", type=Path, required=True)
    parser.add_argument("--flip-output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate_surface_metrics(
        args.mesh,
        args.uv_json,
        input_resolution=args.input_resolution,
        input_texture_texels=args.input_texture_texels,
        source_texture_path=args.source_texture,
        repeat_manifest_path=args.repeat_manifest,
        sae_samples=args.sae_samples,
        render_size=args.render_size,
        pixels_per_degree=args.pixels_per_degree,
        padding=args.padding,
        atlas_output=args.atlas_output,
        reference_render_output=args.reference_render_output,
        test_render_output=args.test_render_output,
        flip_output=args.flip_output,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {args.output}: SAE {result['sae']['sae_rgb255']:.4f}, "
        f"FLIP {result['flip']['mean']:.6f}, "
        f"texel ratio {result['storage']['output_to_input_texel_ratio']:.4f}"
    )


if __name__ == "__main__":
    main()
