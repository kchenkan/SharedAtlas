"""Certified exact-repeat discovery for triangulated OBJ meshes.

The detector is deliberately conservative.  It reports only disconnected
components related by a proper rigid transform and an orientation-preserving
vertex/face bijection.  The emitted component and local index ordering matches
``extract_mesh_components`` in the C++ correspondence validator.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import itertools
import math
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Component:
    id: int
    vertices: np.ndarray
    faces: np.ndarray
    local_faces: np.ndarray


@dataclass(frozen=True)
class ComponentMatch:
    vertex_to_canonical: np.ndarray
    face_to_canonical: np.ndarray
    relative_error: float


def extract_components(faces: np.ndarray, vertex_count: int) -> list[Component]:
    """Extract components with exactly the ordering used by the C++ loader."""
    parent = np.arange(vertex_count, dtype=np.int64)

    def find(value: int) -> int:
        while int(parent[value]) != value:
            parent[value] = parent[int(parent[value])]
            value = int(parent[value])
        return value

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for face in faces:
        union(int(face[0]), int(face[1]))
        union(int(face[1]), int(face[2]))

    root_to_component: dict[int, int] = {}
    component_faces: list[list[int]] = []
    for face_index, face in enumerate(faces):
        root = find(int(face[0]))
        if root not in root_to_component:
            root_to_component[root] = len(component_faces)
            component_faces.append([])
        component_faces[root_to_component[root]].append(face_index)

    component_vertices: list[list[int]] = [[] for _ in component_faces]
    for vertex in range(vertex_count):
        component = root_to_component.get(find(vertex))
        if component is not None:
            component_vertices[component].append(vertex)

    result: list[Component] = []
    for component_id, (vertices, face_indices) in enumerate(
        zip(component_vertices, component_faces, strict=True)
    ):
        vertex_array = np.asarray(vertices, dtype=np.int64)
        face_array = np.asarray(face_indices, dtype=np.int64)
        global_to_local = {int(vertex): local for local, vertex in enumerate(vertices)}
        local_faces = np.asarray(
            [
                [global_to_local[int(vertex)] for vertex in faces[face_index]]
                for face_index in face_indices
            ],
            dtype=np.int64,
        )
        result.append(
            Component(component_id, vertex_array, face_array, local_faces)
        )
    return result


def _radius(points: np.ndarray) -> float:
    centered = points - points.mean(axis=0)
    return float(np.linalg.norm(centered, axis=1).max(initial=0.0))


def _proper_rigid_fit(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    source_zero = source - source_center
    target_zero = target - target_center
    left, _, right_t = np.linalg.svd(source_zero.T @ target_zero)
    correction = np.eye(3, dtype=np.float64)
    correction[-1, -1] = 1.0 if np.linalg.det(left @ right_t) >= 0.0 else -1.0
    rotation = left @ correction @ right_t
    translation = target_center - source_center @ rotation
    residual = source @ rotation + translation - target
    error = float(np.linalg.norm(residual, axis=1).max(initial=0.0))
    return rotation, translation, error


def _unconstrained_rigid_certificate(
    source: np.ndarray, target: np.ndarray
) -> tuple[bool, float]:
    """Mirror the C++ certificate: reject if the best raw fit is improper."""
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    source_zero = source - source_center
    target_zero = target - target_center
    left, _, right_t = np.linalg.svd(source_zero.T @ target_zero)
    rotation = left @ right_t
    if np.linalg.det(rotation) < 0.0:
        return False, math.inf
    residual = source_zero @ rotation - target_zero
    return True, float(np.linalg.norm(residual, axis=1).max(initial=0.0))


def _fingerprint(points: np.ndarray, component: Component, quantum: float) -> tuple[Any, ...]:
    radius = _radius(points)
    if not math.isfinite(radius) or radius <= 1e-15:
        return (len(component.vertices), len(component.faces), "degenerate")
    triangles = points[component.local_faces]
    squared = np.stack(
        (
            np.sum((triangles[:, 0] - triangles[:, 1]) ** 2, axis=1),
            np.sum((triangles[:, 1] - triangles[:, 2]) ** 2, axis=1),
            np.sum((triangles[:, 2] - triangles[:, 0]) ** 2, axis=1),
        ),
        axis=1,
    )
    quantized = np.rint(squared / (radius * radius * quantum)).astype(np.int64)
    quantized.sort(axis=1)
    order = np.lexsort((quantized[:, 2], quantized[:, 1], quantized[:, 0]))
    digest = hashlib.sha256(quantized[order].tobytes()).hexdigest()
    return (len(component.vertices), len(component.faces), digest)


def _candidate_rotations(source: np.ndarray, target: np.ndarray, tolerance: float):
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    source_zero = source - source_center
    target_zero = target - target_center
    source_values, source_axes = np.linalg.eigh(source_zero.T @ source_zero)
    target_values, target_axes = np.linalg.eigh(target_zero.T @ target_zero)
    scale = max(float(source_values.max()), float(target_values.max()), 1e-30)
    for permutation in itertools.permutations(range(3)):
        if any(
            abs(float(source_values[index] - target_values[permutation[index]]))
            > tolerance * scale
            for index in range(3)
        ):
            continue
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            bridge = np.zeros((3, 3), dtype=np.float64)
            for source_axis, target_axis in enumerate(permutation):
                bridge[source_axis, target_axis] = signs[source_axis]
            rotation = source_axes @ bridge @ target_axes.T
            if np.linalg.det(rotation) <= 0.0:
                continue
            translation = target_center - source_center @ rotation
            yield rotation, translation


def _coordinate_bijection(
    source: np.ndarray,
    target: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    absolute_tolerance: float,
) -> tuple[np.ndarray, float] | None:
    transformed = source @ rotation + translation
    cell = max(absolute_tolerance, 1e-14)
    buckets: dict[tuple[int, int, int], list[int]] = {}
    target_cells = np.floor(target / cell).astype(np.int64)
    for index, coordinate in enumerate(target_cells):
        buckets.setdefault(tuple(map(int, coordinate)), []).append(index)
    mapping = np.full(len(source), -1, dtype=np.int64)
    used: set[int] = set()
    worst = 0.0
    for source_index, point in enumerate(transformed):
        base = np.floor(point / cell).astype(np.int64)
        best: tuple[float, int] | None = None
        for delta in itertools.product((-1, 0, 1), repeat=3):
            key = tuple(int(base[axis] + delta[axis]) for axis in range(3))
            for target_index in buckets.get(key, ()):
                if target_index in used:
                    continue
                distance = float(np.linalg.norm(point - target[target_index]))
                if distance <= absolute_tolerance and (
                    best is None or (distance, target_index) < best
                ):
                    best = (distance, target_index)
        if best is None:
            return None
        worst = max(worst, best[0])
        mapping[source_index] = best[1]
        used.add(best[1])
    if len(used) != len(target):
        return None
    return mapping, worst


def _face_bijection(
    member_faces: np.ndarray,
    canonical_faces: np.ndarray,
    vertex_mapping: np.ndarray,
) -> np.ndarray | None:
    canonical_lookup: dict[tuple[int, int, int], int] = {}
    for face_index, face in enumerate(canonical_faces):
        key = tuple(sorted(map(int, face)))
        if key in canonical_lookup:
            return None
        canonical_lookup[key] = face_index
    result = np.full(len(member_faces), -1, dtype=np.int64)
    used: set[int] = set()
    for face_index, face in enumerate(member_faces):
        mapped = tuple(int(vertex_mapping[int(vertex)]) for vertex in face)
        canonical_index = canonical_lookup.get(tuple(sorted(mapped)))
        if canonical_index is None or canonical_index in used:
            return None
        canonical = tuple(map(int, canonical_faces[canonical_index]))
        if mapped not in (
            canonical,
            (canonical[1], canonical[2], canonical[0]),
            (canonical[2], canonical[0], canonical[1]),
        ):
            return None
        result[face_index] = canonical_index
        used.add(canonical_index)
    return result if len(used) == len(canonical_faces) else None


def match_components(
    vertices: np.ndarray,
    canonical: Component,
    member: Component,
    *,
    relative_tolerance: float,
) -> ComponentMatch | None:
    if (
        len(canonical.vertices) != len(member.vertices)
        or len(canonical.faces) != len(member.faces)
    ):
        return None
    canonical_points = vertices[canonical.vertices]
    member_points = vertices[member.vertices]
    radius = max(_radius(canonical_points), _radius(member_points), 1e-15)
    absolute_tolerance = relative_tolerance * radius + 1e-10

    transformations: list[tuple[np.ndarray, np.ndarray]] = []
    if np.array_equal(canonical.local_faces, member.local_faces):
        rotation, translation, error = _proper_rigid_fit(member_points, canonical_points)
        if error <= absolute_tolerance:
            transformations.append((rotation, translation))
    transformations.extend(
        _candidate_rotations(
            member_points,
            canonical_points,
            max(relative_tolerance * 32.0, 1e-8),
        )
    )

    for rotation, translation in transformations:
        matched = _coordinate_bijection(
            member_points,
            canonical_points,
            rotation,
            translation,
            absolute_tolerance,
        )
        if matched is None:
            continue
        vertex_mapping, error = matched
        proper, certified_error = _unconstrained_rigid_certificate(
            member_points, canonical_points[vertex_mapping]
        )
        if not proper or certified_error > absolute_tolerance:
            continue
        face_mapping = _face_bijection(
            member.local_faces, canonical.local_faces, vertex_mapping
        )
        if face_mapping is None:
            continue
        return ComponentMatch(
            vertex_mapping, face_mapping, max(error, certified_error) / radius
        )
    return None


def detect_exact_repeats(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    relative_tolerance: float = 1e-5,
    permission: str = "may_share",
) -> tuple[dict[str, Any], dict[str, Any]]:
    if permission not in {"must_share", "may_share", "must_be_unique"}:
        raise ValueError("invalid reuse permission")
    if not (0.0 < relative_tolerance <= 1e-3):
        raise ValueError("relative_tolerance must be in (0, 1e-3]")
    components = extract_components(faces, len(vertices))
    buckets: dict[tuple[Any, ...], list[Component]] = {}
    quantum = max(relative_tolerance * 8.0, 1e-9)
    for component in components:
        points = vertices[component.vertices]
        buckets.setdefault(_fingerprint(points, component, quantum), []).append(component)

    groups: list[dict[str, Any]] = []
    matched_components = 0
    attempted_pairs = 0
    for bucket in buckets.values():
        remaining = list(bucket)
        while len(remaining) >= 2:
            canonical = remaining.pop(0)
            members: list[dict[str, Any]] = []
            unmatched: list[Component] = []
            for member in remaining:
                attempted_pairs += 1
                match = match_components(
                    vertices,
                    canonical,
                    member,
                    relative_tolerance=relative_tolerance,
                )
                if match is None:
                    unmatched.append(member)
                    continue
                members.append(
                    {
                        "component": member.id,
                        "vertex_to_canonical": match.vertex_to_canonical.tolist(),
                        "face_to_canonical": match.face_to_canonical.tolist(),
                        "detector_relative_error": match.relative_error,
                    }
                )
            remaining = unmatched
            if members:
                groups.append(
                    {
                        "id": f"detected_exact_{len(groups):04d}",
                        "permission": permission,
                        "canonical_component": canonical.id,
                        "members": members,
                    }
                )
                matched_components += 1 + len(members)

    manifest = {
        "version": 1,
        "relative_tolerance": relative_tolerance,
        "detector": "source_only_proper_rigid_component_bijection_v1",
        "repeat_groups": groups,
    }
    diagnostics = {
        "component_count": len(components),
        "candidate_bucket_count": sum(1 for bucket in buckets.values() if len(bucket) >= 2),
        "attempted_pair_count": attempted_pairs,
        "repeat_group_count": len(groups),
        "repeat_component_count": matched_components,
        "reusable_face_instances": sum(
            len(components[group["canonical_component"]].faces)
            * len(group["members"])
            for group in groups
        ),
    }
    return manifest, diagnostics


def retain_source_uv_compatible_members(
    manifest: dict[str, Any],
    faces: np.ndarray,
    vertex_count: int,
    uv_faces: np.ndarray,
    *,
    tolerance: float = 1e-10,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Keep only repeats carrying exactly the canonical source UV signal.

    Equality is checked per corresponding face corner, after applying the
    certified vertex/face maps.  This is intentionally stricter than sampled
    color similarity: retained instances address the same source texture
    coordinates everywhere under piecewise-linear interpolation.
    """
    if uv_faces.shape != (len(faces), 3, 2):
        raise ValueError("source UV array does not match the triangulated mesh")
    components = extract_components(faces, vertex_count)
    retained_groups: list[dict[str, Any]] = []
    retained_members = 0
    rejected_members = 0
    for source_group in manifest.get("repeat_groups", []):
        canonical = components[int(source_group["canonical_component"])]
        members: list[dict[str, Any]] = []
        for source_member in source_group["members"]:
            member = components[int(source_member["component"])]
            vertex_map = np.asarray(
                source_member["vertex_to_canonical"], dtype=np.int64
            )
            face_map = np.asarray(source_member["face_to_canonical"], dtype=np.int64)
            worst = 0.0
            compatible = True
            for member_face_local, member_face_vertices in enumerate(
                member.local_faces
            ):
                canonical_face_local = int(face_map[member_face_local])
                canonical_face_vertices = canonical.local_faces[canonical_face_local]
                canonical_corner = {
                    int(vertex): corner
                    for corner, vertex in enumerate(canonical_face_vertices)
                }
                member_face_global = int(member.faces[member_face_local])
                canonical_face_global = int(canonical.faces[canonical_face_local])
                for member_corner, member_vertex in enumerate(member_face_vertices):
                    mapped_vertex = int(vertex_map[int(member_vertex)])
                    target_corner = canonical_corner.get(mapped_vertex)
                    if target_corner is None:
                        compatible = False
                        break
                    difference = float(
                        np.max(
                            np.abs(
                                uv_faces[member_face_global, member_corner]
                                - uv_faces[canonical_face_global, target_corner]
                            )
                        )
                    )
                    worst = max(worst, difference)
                    if difference > tolerance:
                        compatible = False
                        break
                if not compatible:
                    break
            if compatible:
                member = dict(source_member)
                member["source_uv_max_abs_error"] = worst
                members.append(member)
                retained_members += 1
            else:
                rejected_members += 1
        if members:
            group = dict(source_group)
            group["members"] = members
            group["content_certificate"] = (
                "exact_corresponding_source_face_corner_uv_v1"
            )
            group["source_uv_tolerance"] = tolerance
            retained_groups.append(group)
    filtered = dict(manifest)
    filtered["repeat_groups"] = retained_groups
    filtered["content_filter"] = (
        "retain_exact_corresponding_source_face_corner_uv_v1"
    )
    return filtered, {
        "geometry_repeat_group_count": len(manifest.get("repeat_groups", [])),
        "content_safe_repeat_group_count": len(retained_groups),
        "content_safe_repeat_member_count": retained_members,
        "content_rejected_repeat_member_count": rejected_members,
    }


def partition_source_texture_compatible_groups(
    manifest: dict[str, Any],
    faces: np.ndarray,
    vertex_count: int,
    uv_faces: np.ndarray,
    texture: np.ndarray,
    *,
    maximum_rms_rgb255: float = 0.5,
    maximum_point_rgb255: float = 2.0,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Partition geometric repeats into source-albedo-compatible classes.

    Content is sampled deterministically in corresponding barycentric
    coordinates.  Every output correspondence is rebased to its class
    representative.  This is a proposal certificate; the full SAE/FLIP guard
    remains authoritative after packing.
    """
    from sharedatlas.render_textured_model import bilinear_sample

    if uv_faces.shape != (len(faces), 3, 2):
        raise ValueError("source UV array does not match the triangulated mesh")
    if texture.ndim != 3 or texture.shape[2] != 3:
        raise ValueError("source texture must be an RGB array")
    barycentrics = np.asarray(
        (
            (1 / 3, 1 / 3, 1 / 3),
            (0.8, 0.1, 0.1), (0.1, 0.8, 0.1), (0.1, 0.1, 0.8),
            (0.6, 0.2, 0.2), (0.2, 0.6, 0.2), (0.2, 0.2, 0.6),
            (0.5, 0.4, 0.1), (0.4, 0.1, 0.5), (0.1, 0.5, 0.4),
        ),
        dtype=np.float64,
    )
    components = extract_components(faces, vertex_count)
    output_groups: list[dict[str, Any]] = []
    input_member_count = 0
    retained_component_count = 0

    def canonical_uv_signal(
        canonical: Component,
        component: Component,
        vertex_map: np.ndarray,
        face_map: np.ndarray,
    ) -> np.ndarray:
        signal = np.empty((len(canonical.faces), 3, 2), dtype=np.float64)
        assigned = np.zeros((len(canonical.faces), 3), dtype=bool)
        for physical_face_local, physical_vertices in enumerate(component.local_faces):
            canonical_face_local = int(face_map[physical_face_local])
            canonical_corner = {
                int(vertex): corner
                for corner, vertex in enumerate(
                    canonical.local_faces[canonical_face_local]
                )
            }
            physical_face_global = int(component.faces[physical_face_local])
            for physical_corner, physical_vertex in enumerate(physical_vertices):
                mapped = int(vertex_map[int(physical_vertex)])
                corner = canonical_corner[mapped]
                signal[canonical_face_local, corner] = uv_faces[
                    physical_face_global, physical_corner
                ]
                assigned[canonical_face_local, corner] = True
        if not bool(np.all(assigned)):
            raise ValueError("incomplete repeat correspondence while aligning source UV")
        return signal

    def compatible(left: np.ndarray, right: np.ndarray) -> bool:
        left_uv = np.einsum("si,fij->fsj", barycentrics, left).reshape(-1, 2)
        right_uv = np.einsum("si,fij->fsj", barycentrics, right).reshape(-1, 2)
        difference = 255.0 * (
            bilinear_sample(texture, left_uv) - bilinear_sample(texture, right_uv)
        )
        point = np.linalg.norm(difference, axis=1)
        rms = float(np.sqrt(np.mean(point * point)))
        return rms <= maximum_rms_rgb255 and float(point.max(initial=0.0)) <= maximum_point_rgb255

    for source_group in manifest.get("repeat_groups", []):
        canonical_id = int(source_group["canonical_component"])
        canonical = components[canonical_id]
        identity_vertices = np.arange(len(canonical.vertices), dtype=np.int64)
        identity_faces = np.arange(len(canonical.faces), dtype=np.int64)
        records: list[dict[str, Any]] = [
            {
                "component": canonical_id,
                "vertex_to_original": identity_vertices,
                "face_to_original": identity_faces,
            }
        ]
        for member in source_group["members"]:
            records.append(
                {
                    "component": int(member["component"]),
                    "vertex_to_original": np.asarray(
                        member["vertex_to_canonical"], dtype=np.int64
                    ),
                    "face_to_original": np.asarray(
                        member["face_to_canonical"], dtype=np.int64
                    ),
                }
            )
        input_member_count += len(records) - 1
        for record in records:
            component = components[record["component"]]
            record["signal"] = canonical_uv_signal(
                canonical,
                component,
                record["vertex_to_original"],
                record["face_to_original"],
            )

        classes: list[list[dict[str, Any]]] = []
        for record in records:
            for content_class in classes:
                if compatible(record["signal"], content_class[0]["signal"]):
                    content_class.append(record)
                    break
            else:
                classes.append([record])

        for class_index, content_class in enumerate(classes):
            if len(content_class) < 2:
                continue
            representative = content_class[0]
            inverse_vertices = np.empty(len(canonical.vertices), dtype=np.int64)
            inverse_vertices[representative["vertex_to_original"]] = np.arange(
                len(canonical.vertices), dtype=np.int64
            )
            inverse_faces = np.empty(len(canonical.faces), dtype=np.int64)
            inverse_faces[representative["face_to_original"]] = np.arange(
                len(canonical.faces), dtype=np.int64
            )
            members = []
            for record in content_class[1:]:
                members.append(
                    {
                        "component": record["component"],
                        "vertex_to_canonical": inverse_vertices[
                            record["vertex_to_original"]
                        ].tolist(),
                        "face_to_canonical": inverse_faces[
                            record["face_to_original"]
                        ].tolist(),
                        "source_texture_content_class": class_index,
                    }
                )
            output_groups.append(
                {
                    "id": f"{source_group['id']}_content_{class_index}",
                    "permission": source_group.get("permission", "may_share"),
                    "canonical_component": representative["component"],
                    "members": members,
                    "content_certificate": (
                        "deterministic_corresponding_source_albedo_samples_v1"
                    ),
                    "maximum_rms_rgb255": maximum_rms_rgb255,
                    "maximum_point_rgb255": maximum_point_rgb255,
                    "samples_per_face": len(barycentrics),
                }
            )
            retained_component_count += len(content_class)

    filtered = dict(manifest)
    filtered["repeat_groups"] = output_groups
    filtered["content_filter"] = (
        "partition_deterministic_corresponding_source_albedo_samples_v1"
    )
    return filtered, {
        "geometry_repeat_group_count": len(manifest.get("repeat_groups", [])),
        "content_safe_repeat_group_count": len(output_groups),
        "content_safe_repeat_component_count": retained_component_count,
        "content_safe_repeat_member_count": retained_component_count - len(output_groups),
        "content_rejected_repeat_member_count": max(
            0, input_member_count + len(manifest.get("repeat_groups", []))
            - retained_component_count
        ),
    }
