"""Literal frozen-constructor projection correction; all validity gates unchanged.

Version 1 and its results remain immutable.  Only constructor ownership uses
the original normalized-UV operation order before fixed-point rounding.
Independent true-center and conservative filtering-support masks do not change.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from sharedatlas import carved_lineage_qa as previous


VERSION = "immutable-carved-lineage-posthoc-qa-v2"
LINEAGE_PROTOCOL_VERSION = previous.VERSION
PREVIOUS_SHA256 = "300555bc94b01c4bfff1e05370cc2f1c2a6e96b6c9598a8267363c732a2c38a1"
if hashlib.sha256(Path(previous.__file__).read_bytes()).hexdigest() != PREVIOUS_SHA256:
    raise RuntimeError("The reviewed, immutable v1 contract changed")

ContractFailure = previous.ContractFailure
ROTATIONS = previous.ROTATIONS
# The lineage proof remains the reviewed v1 protocol; only the enclosing
# report/constructor policy is v2. Its returned version is intentionally v1.
validate_lineage = previous.validate_lineage
validate_native_certificate = previous.validate_native_certificate
constructor_union_mask = previous.constructor_union_mask
check_global_positive_area_overlap = previous.check_global_positive_area_overlap
_require = previous._require
_triangle_mask = previous._triangle_mask
_source_colors = previous._source_colors


def constructor_image_fixed(uv_triangles: np.ndarray, width: int, height: int) -> np.ndarray:
    """Match the frozen RGB8 constructor's literal IEEE operation order."""
    points = np.empty(uv_triangles.shape, dtype=np.float64)
    points[..., 0] = uv_triangles[..., 0] * width
    points[..., 1] = (1.0 - uv_triangles[..., 1]) * height
    return np.rint((points - 0.5) * 256.0).astype(np.int32)


def check_texels_and_support(source: dict, destination: dict, source_rgb8: np.ndarray,
                             actual_rgb8: np.ndarray, *, gutter_px: int = 4, padding: int = 2) -> dict:
    """V1 checks, with only the constructor's original projection parenthesization."""
    sw, sh = int(source["atlas_width"]), int(source["atlas_height"])
    width, height = int(destination["atlas_width"]), int(destination["atlas_height"])
    _require(source_rgb8.dtype == actual_rgb8.dtype == np.uint8 and source_rgb8.shape == (sh, sw, 3)
             and actual_rgb8.shape == (height, width, 3), "Actual source and destination must be exact RGB8 arrays")
    source_faces = sorted(source["faces"], key=lambda face: face["face"])
    target_faces = sorted(destination["faces"], key=lambda face: face["face"])
    source_pixels = np.asarray([face["uv"] for face in source_faces]) * (sw, sh)
    target_uv = np.asarray([face["uv"] for face in target_faces], dtype=np.float64)
    target_pixels = target_uv * (width, height)
    image_fixed_triangles = constructor_image_fixed(target_uv, width, height)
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
        image_mask = np.zeros((height, width), dtype=np.uint8)
        for fixed in image_fixed_triangles[members]:
            cv2.fillConvexPoly(image_mask, fixed, 1, lineType=cv2.LINE_8, shift=8)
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
