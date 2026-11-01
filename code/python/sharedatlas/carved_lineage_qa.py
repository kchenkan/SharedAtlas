"""Independent, post-hoc contract checks for immutable rigid carving outputs.

Packing pieces are allocation/motion groups, not necessarily raw-index UV
connected components.  This module never packs, repairs, relabels, or changes an
atlas.  It requires physical components to refine pieces and pieces to refine
one original source chart, then checks the exact source map and actual texels.
The strict fixed-chart baseline topology validator is intentionally unchanged.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import cv2
import numpy as np

from tools.replay_external_baseline_performance import _edge_partition


VERSION = "immutable-carved-lineage-posthoc-qa-v1"
ROTATIONS = tuple(np.asarray(value, dtype=np.float64) for value in (
    ((1, 0), (0, 1)), ((0, -1), (1, 0)), ((-1, 0), (0, -1)), ((0, 1), (-1, 0))))


class ContractFailure(ValueError):
    """The original selected output does not satisfy this supplemental gate."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractFailure(message)


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _cross(left: np.ndarray, right: np.ndarray) -> float:
    return float(left[0] * right[1] - left[1] * right[0])


def _faces(document: dict, count: int) -> list[dict]:
    raw = document.get("faces", [])
    _require(all(isinstance(row.get("face"), int) and not isinstance(row["face"], bool) for row in raw),
             "Physical face IDs must be integers, not converted strings/floats")
    entries = sorted(raw, key=lambda row: row["face"])
    _require([row["face"] for row in entries] == list(range(count)),
             "Every original physical face must occur exactly once")
    _require(not document.get("repeat_groups") and not document.get("merged_boundary_orbits"),
             "No source-chart merging or texture reuse is admitted")
    _require(all(isinstance(row.get("canonical_face", row["face"]), int)
                 and not isinstance(row.get("canonical_face", row["face"]), bool)
                 and row.get("canonical_face", row["face"]) == row["face"] for row in entries),
             "Canonical correspondence must be physical-face identity")
    _require(all(isinstance(row.get("chart"), int) and not isinstance(row["chart"], bool)
                 and row["chart"] >= 0 for row in entries), "Packing/source chart IDs must be nonnegative integers")
    return entries


def _partition(entries: list[dict]) -> list[list[int]]:
    groups: dict[int, list[int]] = {}
    for entry in entries:
        piece = int(entry["chart"])
        _require(piece >= 0, "Piece/chart labels cannot be negative")
        groups.setdefault(piece, []).append(int(entry["face"]))
    return sorted(groups.values())


def validate_lineage(
    mesh_faces: list[list[int]], original_source_partition: list[list[int]],
    source: dict, destination: dict, *, expected_source_sha256: str,
    actual_source_sha256: str, tolerance_px: float = 1e-7,
) -> dict:
    """Validate immutable face/source/partition/motion witnesses, without masks."""
    _require(expected_source_sha256 == actual_source_sha256, "Carving provenance source UV SHA differs")
    source_faces = _faces(source, len(mesh_faces))
    target_faces = _faces(destination, len(mesh_faces))
    lineage = destination.get("texture_retiling")
    _require(isinstance(lineage, dict), "A carved selected output must retain its original retiling lineage")
    _require(source.get("texture_retiling") is None, "Nested carving sources require an explicit separately audited source chain")
    source_dimensions = np.asarray((source["atlas_width"], source["atlas_height"]), dtype=np.int64)
    target_dimensions = np.asarray((destination["atlas_width"], destination["atlas_height"]), dtype=np.int64)
    _require(np.all(source_dimensions > 0) and np.all(target_dimensions > 0), "Atlas dimensions must be positive")
    _require(tuple(source_dimensions) == (lineage.get("source_atlas_width"), lineage.get("source_atlas_height")),
             "Embedded source dimensions differ from hash-bound source")
    source_uv = np.asarray([row["uv"] for row in source_faces], dtype=np.float64)
    target_uv = np.asarray([row["uv"] for row in target_faces], dtype=np.float64)
    _require(source_uv.shape == target_uv.shape == (len(mesh_faces), 3, 2)
             and np.all(np.isfinite(source_uv)) and np.all(np.isfinite(target_uv)), "UV arrays must be complete and finite")
    _require(np.array_equal(source_uv, np.asarray(lineage.get("source_uv_faces"), dtype=np.float64)),
             "Embedded source UV values differ from the exact source document")
    if "source_face_ids" in lineage:
        _require(lineage["source_face_ids"] == list(range(len(mesh_faces))), "Stored-source physical face order differs")
    original_ids = np.full(len(mesh_faces), -1, dtype=np.int64)
    for chart, members in enumerate(original_source_partition):
        for face in members:
            _require(isinstance(face, int) and not isinstance(face, bool) and 0 <= face < len(mesh_faces),
                     "Original source partition contains an invalid physical face")
            _require(original_ids[face] < 0, "Original source partition duplicates a face")
            original_ids[face] = chart
    _require(np.all(original_ids >= 0), "Original source partition is incomplete")
    source_labels = np.asarray([int(row["chart"]) for row in source_faces], dtype=np.int64)
    target_labels = np.asarray([int(row["chart"]) for row in target_faces], dtype=np.int64)
    source_partition = _edge_partition(mesh_faces, [[tuple(map(float, uv)) for uv in row["uv"]] for row in source_faces])
    _require(source_partition == _partition(source_faces), "Source chart labels must retain their strict physical-UV partition")
    for members in source_partition:
        _require(len(set(original_ids[members])) == 1, "Source chart crosses original chart boundaries")
    physical = _edge_partition(mesh_faces, [[tuple(map(float, uv)) for uv in row["uv"]] for row in target_faces])
    component_to_piece = []
    for members in physical:
        owners = set(map(int, target_labels[members]))
        _require(len(owners) == 1, "A physical UV component crosses declared packing pieces")
        component_to_piece.append(next(iter(owners)))
    pieces = lineage.get("pieces", [])
    _require(all(isinstance(row.get("piece"), int) and not isinstance(row["piece"], bool) for row in pieces),
             "Transform-ledger piece IDs must be integers")
    records = {int(row["piece"]): row for row in pieces}
    labels = set(map(int, target_labels))
    _require(len(records) == len(pieces) and set(records) == labels,
             "The piece transform ledger is duplicated or incomplete")
    _require(labels == set(range(len(labels))), "Packing-piece IDs must be contiguous allocation labels")
    source_pixels = source_uv * source_dimensions
    target_pixels = target_uv * target_dimensions
    max_residual = 0.
    parents = {}
    witness = []
    for piece in sorted(records):
        members = np.flatnonzero(target_labels == piece)
        parent_labels, parent_original = set(map(int, source_labels[members])), set(map(int, original_ids[members]))
        _require(len(parent_labels) == len(parent_original) == 1,
                 "Packing piece crosses a certified source chart or original source chart")
        record = records[piece]
        linear = np.asarray(record.get("target_from_source_linear"), dtype=np.float64)
        offset = np.asarray(record.get("target_from_source_offset_px"), dtype=np.float64)
        turns = record.get("rotation_quarter_turns", -1)
        _require(isinstance(turns, int) and not isinstance(turns, bool), "Quarter-turn count must be an integer")
        _require(0 <= turns < 4 and np.array_equal(linear, ROTATIONS[turns]), "Piece linear map must be its exact proper quarter turn")
        _require(offset.shape == (2,) and np.all(np.isfinite(offset)) and np.array_equal(offset, np.rint(offset)),
                 "Piece translation must preserve the integer texel lattice")
        origin = np.asarray(record.get("source_origin_px"), dtype=np.float64)
        placement = np.asarray(record.get("placement_px"), dtype=np.float64)
        shape = record.get("source_mask_shape_px", [])
        _require(origin.shape == placement.shape == (2,) and np.all(np.isfinite(origin)) and np.all(np.isfinite(placement))
                 and np.array_equal(origin, np.rint(origin)) and np.array_equal(placement, np.rint(placement)),
                 "Source origin and destination placement must be integer")
        _require(len(shape) == 2 and all(isinstance(value, int) and not isinstance(value, bool) and value > 0 for value in shape),
                 "Mask dimensions must be positive integers")
        height, width = shape
        local = ((0, 0), (0, width), (width, height), (height, 0))[turns]
        _require(np.array_equal(placement + local - origin @ linear, offset), "Mask-origin/placement transform formula differs")
        residual = float(np.max(np.abs(source_pixels[members] @ linear + offset - target_pixels[members])))
        _require(residual <= tolerance_px, "At least one face corner violates its single source-to-destination map")
        max_residual = max(max_residual, residual)
        parents[str(piece)] = {"source_chart": next(iter(parent_labels)), "original_source_chart": next(iter(parent_original))}
        witness.append({"piece": piece, "faces": members.tolist(), **parents[str(piece)],
            "linear": linear.tolist(), "offset_px": offset.tolist()})
    return {"version": VERSION, "passed": True, "face_count": len(mesh_faces), "canonical_identity": True,
        "source_chart_count": len(source_partition), "original_source_chart_count": len(original_source_partition),
        "physical_uv_component_count": len(physical), "packing_piece_count": len(labels),
        "physical_components_refine_packing_pieces": True, "pieces_refine_single_source_chart": True,
        "component_to_piece": component_to_piece, "piece_to_source_chart": parents,
        "physical_component_partition_sha256": _hash(physical), "packing_partition_sha256": _hash(_partition(target_faces)),
        "source_partition_sha256": _hash(source_partition), "rigid_lineage_witness_sha256": _hash(witness),
        "maximum_corner_residual_px": max_residual, "corner_tolerance_px": tolerance_px,
        "source_uv_sha256": actual_source_sha256}


def validate_native_certificate(certificate: dict, *, gutter_px: int = 4) -> dict:
    errors = ("degenerate_3d_count", "degenerate_uv_count", "flip_count", "geometric_self_overlap_pair_count",
              "self_overlap_pixels", "inter_chart_overlap_pixels", "out_of_bounds_pixels")
    _require(certificate.get("valid") is True and certificate.get("raster_valid") is True,
             "Independent native geometry/raster certificate rejected the original selected output")
    _require(all(certificate.get(name) == 0 for name in errors) and certificate.get("geometry_out_of_bounds") is False,
             "Native certificate contains nonzero geometry/overlap/bounds errors")
    _require(certificate.get("requested_gutter_px") == gutter_px and certificate.get("minimum_gutter_px", -1) >= gutter_px,
             "Independent native gutter is below the unchanged required four pixels")
    return {"passed": True, "required_gutter_px": gutter_px, "minimum_gutter_px": certificate["minimum_gutter_px"]}


def constructor_union_mask(triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct the frozen search-mask policy; this is not the validity mask."""
    minimum = np.floor(triangles.reshape(-1, 2).min(axis=0) - .5).astype(np.int64)
    maximum = np.ceil(triangles.reshape(-1, 2).max(axis=0) + .5).astype(np.int64)
    span = np.maximum(1, maximum - minimum + 1)
    covered = np.zeros((int(span[1]), int(span[0])), dtype=np.uint8)
    for triangle in triangles:
        cv2.fillConvexPoly(covered, np.rint((triangle - minimum - .5) * 256).astype(np.int32),
                           1, lineType=cv2.LINE_8, shift=8)
    ys, xs = np.nonzero(covered)
    _require(bool(len(xs)), "Recorded source mask has no covered centers")
    left, bottom, right, top = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    return covered[bottom:top, left:right].astype(bool), minimum + (left, bottom)


def _triangle_mask(triangles: np.ndarray, width: int, height: int, *, filter_support: bool) -> np.ndarray:
    """Independent bottom-left pixel mask; support uses triangle/box SAT.

    A bilinear texel can influence a surface point only within its open radius-1
    axis-aligned square. Closed intersection is a conservative support superset.
    The validity mask separately mirrors native top-left pixel-center coverage.
    """
    mask = np.zeros((height, width), dtype=bool)
    for original in triangles:
        triangle = np.array(original, dtype=np.float64, copy=True)
        area = _cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        if area < 0:
            triangle[[1, 2]] = triangle[[2, 1]]
        if abs(float(area)) <= 1e-14:
            continue
        radius = 1. if filter_support else 0.
        low = np.maximum(np.ceil(triangle.min(axis=0) - radius - .5).astype(int), 0)
        high = np.minimum(np.floor(triangle.max(axis=0) + radius - .5).astype(int), (width - 1, height - 1))
        if np.any(low > high):
            continue
        xs = np.arange(low[0], high[0] + 1, dtype=np.float64) + .5
        if filter_support:
            edges = np.roll(triangle, -1, axis=0) - triangle
            normals = np.column_stack((-edges[:, 1], edges[:, 0]))
            projections = triangle @ normals.T
            lo_projection, hi_projection = projections.min(axis=0), projections.max(axis=0)
        for y in range(low[1], high[1] + 1):
            inside = np.ones(len(xs), dtype=bool)
            if filter_support:
                for axis, normal in enumerate(normals):
                    center = xs * normal[0] + (y + .5) * normal[1]
                    extent = abs(normal[0]) + abs(normal[1])
                    inside &= (center + extent >= lo_projection[axis] - 1e-10) & (center - extent <= hi_projection[axis] + 1e-10)
            else:
                for a, b in zip(triangle, np.roll(triangle, -1, axis=0), strict=True):
                    ex, ey = b - a
                    value = ex * (y + .5 - a[1]) - ey * (xs - a[0])
                    top_left = ey > 1e-12 or (abs(ey) <= 1e-12 and ex < 0)
                    inside &= (value > 1e-10) | ((np.abs(value) <= 1e-10) & top_left)
            mask[y, low[0]:high[0] + 1] |= inside
    return mask


def _source_colors(source_rgb8: np.ndarray, xs: np.ndarray, ys: np.ndarray, record: dict) -> np.ndarray:
    target = np.column_stack((xs.astype(np.float64) + .5, ys.astype(np.float64) + .5))
    linear = np.asarray(record["target_from_source_linear"], dtype=np.float64)
    offset = np.asarray(record["target_from_source_offset_px"], dtype=np.float64)
    source = (target - offset) @ linear.T
    _require(np.max(np.abs(source - .5 - np.rint(source - .5)), initial=0.) <= 1e-9,
             "A required target texel does not map to a source texel center")
    h, w = source_rgb8.shape[:2]
    column = np.clip(np.floor(source[:, 0]).astype(int), 0, w - 1)
    bottom_row = np.clip(np.floor(source[:, 1]).astype(int), 0, h - 1)
    return source_rgb8[h - 1 - bottom_row, column]


def check_texels_and_support(source: dict, destination: dict, source_rgb8: np.ndarray,
                             actual_rgb8: np.ndarray, *, gutter_px: int = 4, padding: int = 2) -> dict:
    """Independently check frozen masks, full RGB8 retiling and filter support."""
    sw, sh = int(source["atlas_width"]), int(source["atlas_height"])
    width, height = int(destination["atlas_width"]), int(destination["atlas_height"])
    _require(source_rgb8.dtype == actual_rgb8.dtype == np.uint8 and source_rgb8.shape == (sh, sw, 3)
             and actual_rgb8.shape == (height, width, 3), "Actual source and destination must be exact RGB8 arrays")
    source_faces = sorted(source["faces"], key=lambda face: face["face"])
    target_faces = sorted(destination["faces"], key=lambda face: face["face"])
    source_pixels = np.asarray([face["uv"] for face in source_faces]) * (sw, sh)
    target_pixels = np.asarray([face["uv"] for face in target_faces]) * (width, height)
    labels = np.asarray([face["chart"] for face in target_faces], dtype=np.int64)
    records = {int(record["piece"]): record for record in destination["texture_retiling"]["pieces"]}
    exact_owner = np.full((height, width), -1, dtype=np.int32)
    constructor_owner = np.full((height, width), -1, dtype=np.int32)
    for piece, record in sorted(records.items()):
        members = np.flatnonzero(labels == piece)
        source_mask, origin = constructor_union_mask(source_pixels[members])
        _require(list(source_mask.shape) == record["source_mask_shape_px"] and np.array_equal(origin, record["source_origin_px"]),
                 "Recorded mask origin/shape differs from the immutable source-face union")
        mask = _triangle_mask(target_pixels[members], width, height, filter_support=False)
        _require(not np.any(mask & (exact_owner >= 0)), "Independent true-center masks overlap across packing pieces")
        exact_owner[mask] = piece
        # Reconstruct the actual output constructor in image coordinates, then
        # flip into this validator's bottom-left coordinates. Search masks are
        # proxies; actual geometric support is checked independently below.
        image_mask = np.zeros((height, width), dtype=np.uint8)
        for triangle in target_pixels[members]:
            image_points = np.column_stack((triangle[:, 0], height - triangle[:, 1]))
            cv2.fillConvexPoly(image_mask, np.rint((image_points - .5) * 256).astype(np.int32),
                               1, lineType=cv2.LINE_8, shift=8)
        image_mask = np.flipud(image_mask).astype(bool)
        _require(not np.any(image_mask & (constructor_owner >= 0)), "Retiling constructor piece interiors overlap")
        constructor_owner[image_mask] = piece
    gkernel = np.ones((2 * gutter_px + 1, 2 * gutter_px + 1), dtype=np.uint8)
    for piece in sorted(records):
        mask = exact_owner == piece
        neighborhood = cv2.dilate(mask.astype(np.uint8), gkernel).astype(bool)
        _require(not np.any(neighborhood & (exact_owner >= 0) & (exact_owner != piece)),
                 "Independent true-center masks violate different-piece gutter4")
    halo_owner = constructor_owner.copy()
    pkernel = np.ones((2 * padding + 1, 2 * padding + 1), dtype=np.uint8)
    for piece in sorted(records):
        mask = constructor_owner == piece
        support = cv2.dilate(mask.astype(np.uint8), pkernel).astype(bool)
        halo_owner[support & (halo_owner < 0)] = piece
    expected = np.full((height, width, 3), 20, dtype=np.uint8)
    for piece, record in sorted(records.items()):
        ys, xs = np.nonzero(halo_owner == piece)
        expected[height - 1 - ys, xs] = _source_colors(source_rgb8, xs, ys, record)
    _require(np.array_equal(actual_rgb8, expected), "Actual full RGB8 output differs from its source retiling, halo or background")
    support_count = 0
    for piece, record in sorted(records.items()):
        members = np.flatnonzero(labels == piece)
        required = _triangle_mask(target_pixels[members], width, height, filter_support=True)
        ys, xs = np.nonzero(required)
        _require(np.array_equal(actual_rgb8[height - 1 - ys, xs], _source_colors(source_rgb8, xs, ys, record)),
                 "A required bilinear-support texel differs from the piece's single source inverse map")
        support_count += len(xs)
    return {"passed": True, "source_mask_origin_shapes_exact": True, "required_gutter_px": gutter_px,
        "independent_center_mask_gutter_at_least_required": True, "actual_full_rgb8_retiling_exact": True,
        "required_bilinear_support_exact": True, "required_support_piece_texel_count": support_count,
        "true_center_covered_pixels": int(np.count_nonzero(exact_owner >= 0)),
        "source_rgb8_sha256": hashlib.sha256(source_rgb8.tobytes()).hexdigest(),
        "actual_rgb8_sha256": hashlib.sha256(actual_rgb8.tobytes()).hexdigest()}


def _intersection_area(left: np.ndarray, right: np.ndarray) -> float:
    polygon = [point.copy() for point in left]
    if _cross(right[1] - right[0], right[2] - right[0]) < 0:
        right = right[[0, 2, 1]]
    for a, b in zip(right, np.roll(right, -1, axis=0), strict=True):
        if not polygon:
            return 0.
        output = []
        previous = polygon[-1]
        old_side = _cross(b - a, previous - a)
        for current in polygon:
            side = _cross(b - a, current - a)
            if (side >= 0) != (old_side >= 0):
                denominator = old_side - side
                if denominator:
                    output.append(previous + (current - previous) * (old_side / denominator))
            if side >= 0:
                output.append(current)
            previous, old_side = current, side
        polygon = output
    if len(polygon) < 3:
        return 0.
    points = np.asarray(polygon)
    return abs(float(np.sum(points[:, 0] * np.roll(points[:, 1], -1) - points[:, 1] * np.roll(points[:, 0], -1)))) / 2


def check_global_positive_area_overlap(document: dict, *, area_epsilon: float = 1e-12) -> dict:
    """Sweep all UV triangles, including different components/piece labels."""
    entries = sorted(document["faces"], key=lambda face: face["face"])
    triangles = np.asarray([entry["uv"] for entry in entries], dtype=np.float64)
    low, high = triangles.min(axis=1), triangles.max(axis=1)
    active: list[int] = []
    tested = 0
    for current in np.lexsort((np.arange(len(entries)), low[:, 0])):
        current = int(current)
        active = [other for other in active if high[other, 0] > low[current, 0]]
        for other in active:
            if high[other, 1] <= low[current, 1] or high[current, 1] <= low[other, 1]:
                continue
            tested += 1
            area = _intersection_area(triangles[other], triangles[current])
            _require(area <= area_epsilon,
                     f"Positive-area overlap across stored UV faces {other}/{current}: {area}")
        active.append(current)
    return {"passed": True, "all_physical_faces_checked": len(entries), "candidate_pairs_tested": tested,
            "positive_area_overlap_count": 0, "normalized_uv_area_epsilon": area_epsilon,
            "scope": "all faces, including pairs in different physical components or packing pieces"}
