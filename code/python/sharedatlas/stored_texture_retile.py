"""Replay an existing integer rigid layout with a same-geometry RGB8 source."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from sharedatlas.stored_texture import geometry_sha256, geometry_sha256_from_uv, load_stored_texture


GENERATOR = "standalone_stored_texture_retile"
VERSION = "same-geometry-stored-retile-v1"
ROTATIONS = tuple(np.asarray(r, dtype=float) for r in (
    [[1, 0], [0, 1]], [[0, -1], [1, 0]],
    [[-1, 0], [0, -1]], [[0, 1], [-1, 0]],
))


def replay_stored_texture(old: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    """Keep all old packed geometry and transforms; replace only stored signal.

    Exact geometry identity precedes the floating-point transform consistency
    check. A matching density or bounding box alone is never sufficient.
    """
    retiling = old.get("texture_retiling")
    if not isinstance(retiling, dict) or "stored_texture" in old:
        raise ValueError("layout parent must contain retiling, not a direct texture override")
    if source.get("texture_retiling") is not None or not source.get("stored_texture"):
        raise ValueError("new source must be a direct stored RGB8 texture")
    source_entries = source["faces"]
    ids = [int(e["face"]) for e in source_entries]
    uv = np.asarray([e["uv"] for e in source_entries], dtype=float)
    old_ids = retiling.get("source_face_ids", list(range(len(retiling["source_uv_faces"]))))
    old_uv = np.asarray(retiling["source_uv_faces"], dtype=float)
    old_width, old_height = retiling["source_atlas_width"], retiling["source_atlas_height"]
    source_geometry = geometry_sha256(source)
    old_geometry = geometry_sha256_from_uv(old_uv, old_width, old_height, old_ids)
    if (source_geometry != old_geometry or source["atlas_width"] != old_width
            or source["atlas_height"] != old_height or set(ids) != set(old_ids)):
        raise ValueError("new source geometry does not exactly match the old retiling source")
    by_id = {face: index for index, face in enumerate(ids)}
    if not np.array_equal(uv[[by_id[face] for face in old_ids]], old_uv):
        raise ValueError("new source UV coordinates differ from the old retiling source")
    load_stored_texture(retiling["source_stored_texture"], old_uv, old_width, old_height, old_ids)
    load_stored_texture(source["stored_texture"], uv, source["atlas_width"], source["atlas_height"], ids)
    if source["stored_texture"]["geometry_sha256"] != retiling["source_stored_texture"]["geometry_sha256"]:
        raise ValueError("stored source geometry hashes differ")
    entries = old["faces"]
    if sorted(int(e["face"]) for e in entries) != sorted(ids):
        raise ValueError("packed and source face IDs must be the same unique set")
    pieces = retiling["pieces"]
    records = {int(p["piece"]): p for p in pieces}
    if len(records) != len(pieces) or set(records) != {int(e["chart"]) for e in entries}:
        raise ValueError("piece transforms are incomplete or duplicated")
    for piece, record in records.items():
        if "target_from_source_linear" not in record:
            raise ValueError("replay requires explicit integer quarter-turn transforms")
        linear = np.asarray(record["target_from_source_linear"], dtype=float)
        offset = np.asarray(record.get("target_from_source_offset_px"), dtype=float)
        if not any(np.array_equal(linear, rotation) for rotation in ROTATIONS):
            raise ValueError("retiling linear transform is not a proper quarter-turn")
        if offset.shape != (2,) or not np.all(np.isfinite(offset)) or not np.array_equal(offset, np.rint(offset)):
            raise ValueError("retiling translation must be integer")
        for entry in (e for e in entries if int(e["chart"]) == piece):
            original = uv[by_id[int(entry["face"])]] * [old_width, old_height]
            actual = np.asarray(entry["uv"]) * [old["atlas_width"], old["atlas_height"]]
            if not np.allclose(original @ linear + offset, actual, rtol=0, atol=1e-7):
                raise ValueError("packed UV coordinates do not match the recorded rigid transform")
    result = copy.deepcopy(old)
    result["texture_retiling"]["source_stored_texture"] = copy.deepcopy(source["stored_texture"])
    result["texture_reconstruction_optimization"] = copy.deepcopy(source["texture_reconstruction_optimization"])
    result["stored_texture_retile"] = {
        "version": VERSION, "source_geometry_sha256": source_geometry,
        "layout_geometry_sha256": geometry_sha256(old),
        "geometry_and_rigid_transforms_unchanged": True, "external_baseline_inputs": [],
    }
    return result


def validate_retile_replay(candidate: dict[str, Any], old: dict[str, Any], source: dict[str, Any]) -> None:
    expected = replay_stored_texture(old, source)
    if candidate != expected:
        raise ValueError("replayed candidate differs from its exact same-geometry construction")
