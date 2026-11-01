"""Flatten a textured glTF scene into SharedAtlas-compatible triangle OBJ.

glTF commonly duplicates position records at normal or UV seams.  SharedAtlas
stores position and texture indices separately, so this converter welds exact
position duplicates within each scene node while preserving the source UV at
every face corner.  Different scene nodes remain disconnected components.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh


def weld_exact_positions(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    unique: list[np.ndarray] = []
    lookup: dict[tuple[float, float, float], int] = {}
    remap = np.empty(len(vertices), dtype=np.int64)
    for index, vertex in enumerate(vertices):
        key = tuple(float(value) for value in vertex)
        mapped = lookup.get(key)
        if mapped is None:
            mapped = len(unique)
            lookup[key] = mapped
            unique.append(vertex)
        remap[index] = mapped
    return np.asarray(unique, dtype=np.float64), remap


def split_nonmanifold_edges(
    positions: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    """Cut every edge with more than two incident faces.

    Each incident face receives private copies of the offending edge's end
    points.  This mirrors the seam-based handling used by recent unwrappers and
    keeps unrelated manifold adjacency intact.
    """

    counts: Counter[tuple[int, int]] = Counter()
    for face in faces:
        for corner in range(3):
            left = int(face[corner])
            right = int(face[(corner + 1) % 3])
            counts[tuple(sorted((left, right)))] += 1
    nonmanifold = {edge for edge, count in counts.items() if count > 2}
    if not nonmanifold:
        return positions, faces, 0

    result_positions = [position.copy() for position in positions]
    result_faces = faces.copy()
    for face_index, face in enumerate(faces):
        split_vertices: set[int] = set()
        for corner in range(3):
            edge = tuple(
                sorted((int(face[corner]), int(face[(corner + 1) % 3])))
            )
            if edge in nonmanifold:
                split_vertices.update(edge)
        for corner, vertex in enumerate(face):
            source = int(vertex)
            if source in split_vertices:
                result_faces[face_index, corner] = len(result_positions)
                result_positions.append(positions[source].copy())
    return np.asarray(result_positions), result_faces, len(nonmanifold)


def connected_components(faces: np.ndarray, vertex_count: int):
    parent = list(range(vertex_count))

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: int, right: int) -> None:
        left = find(left)
        right = find(right)
        if left != right:
            parent[right] = left

    for face in faces:
        union(int(face[0]), int(face[1]))
        union(int(face[1]), int(face[2]))

    grouped_faces: dict[int, list[int]] = {}
    grouped_vertices: dict[int, set[int]] = {}
    for face_index, face in enumerate(faces):
        root = find(int(face[0]))
        grouped_faces.setdefault(root, []).append(face_index)
        grouped_vertices.setdefault(root, set()).update(int(value) for value in face)
    roots = sorted(grouped_faces, key=lambda root: grouped_faces[root][0])
    return [
        (sorted(grouped_vertices[root]), grouped_faces[root]) for root in roots
    ]


def proper_rigid_error(canonical: np.ndarray, member: np.ndarray) -> tuple[float, float]:
    canonical_centered = canonical - canonical.mean(axis=0)
    member_centered = member - member.mean(axis=0)
    left, _, right = np.linalg.svd(member_centered.T @ canonical_centered)
    rotation = right.T @ left.T
    if np.linalg.det(rotation) < 0.0:
        return float("inf"), float("inf")
    predicted = member_centered @ rotation.T
    error = float(np.linalg.norm(predicted - canonical_centered, axis=1).max())
    radius = float(np.linalg.norm(canonical_centered, axis=1).max())
    return error, radius


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--repeat-manifest", type=Path)
    args = parser.parse_args()

    scene = trimesh.load(args.input, force="scene", process=False)
    nodes = list(scene.graph.nodes_geometry)
    if not nodes:
        raise ValueError(f"No triangle geometry in {args.input}")

    position_blocks: list[np.ndarray] = []
    uv_blocks: list[np.ndarray] = []
    face_blocks: list[dict[str, object]] = []
    dropped_degenerate = 0
    nonmanifold_edges_split = 0
    position_offset = 0
    uv_offset = 0

    for node in nodes:
        transform, geometry_name = scene.graph[node]
        geometry = scene.geometry[geometry_name]
        if len(geometry.faces) == 0:
            continue
        uv = getattr(geometry.visual, "uv", None)
        if uv is None or len(uv) != len(geometry.vertices):
            raise ValueError(f"Geometry {geometry_name!r} has no per-vertex TEXCOORD_0")

        unique, remap = weld_exact_positions(np.asarray(geometry.vertices))
        world = trimesh.transform_points(unique, transform)
        source_faces = np.asarray(geometry.faces, dtype=np.int64)
        welded_faces = remap[source_faces]
        keep = np.logical_and.reduce(
            (
                welded_faces[:, 0] != welded_faces[:, 1],
                welded_faces[:, 1] != welded_faces[:, 2],
                welded_faces[:, 2] != welded_faces[:, 0],
            )
        )
        dropped_degenerate += int((~keep).sum())
        source_faces = source_faces[keep]
        welded_faces = welded_faces[keep]
        world, welded_faces, split_count = split_nonmanifold_edges(
            world, welded_faces
        )
        nonmanifold_edges_split += split_count

        position_blocks.append(world)
        uv_blocks.append(np.asarray(uv, dtype=np.float64))
        face_blocks.append(
            {
                "node": str(node),
                "shape_hash": geometry.identifier_hash,
                "world": world,
                "faces": welded_faces,
                "face_pairs": np.stack((welded_faces, source_faces), axis=-1),
                "position_offset": position_offset,
                "uv_offset": uv_offset,
                "components": connected_components(welded_faces, len(world)),
            }
        )
        position_offset += len(world)
        uv_offset += len(uv)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(f"# Flattened from {args.input.name}\n")
        stream.write("# Source dataset: PartObjaverse-Tiny (CC BY-NC 4.0)\n")
        for positions in position_blocks:
            for x, y, z in positions:
                stream.write(f"v {x:.9g} {y:.9g} {z:.9g}\n")
        for texcoords in uv_blocks:
            for u, v in texcoords:
                stream.write(f"vt {u:.9g} {v:.9g}\n")
        for block in face_blocks:
            node = str(block["node"])
            face_pairs = block["face_pairs"]
            vertex_base = int(block["position_offset"])
            uv_base = int(block["uv_offset"])
            safe_node = node.replace(" ", "_").replace("#", "_")
            stream.write(f"g {safe_node}\n")
            for face_pair in face_pairs:
                corners = [
                    f"{vertex_base + int(pair[0]) + 1}/{uv_base + int(pair[1]) + 1}"
                    for pair in face_pair
                ]
                stream.write("f " + " ".join(corners) + "\n")

    metadata = {
        "source": str(args.input.resolve()),
        "output": str(args.output.resolve()),
        "scene_nodes": len(face_blocks),
        "positions": position_offset,
        "texcoords": uv_offset,
        "faces": sum(len(block["face_pairs"]) for block in face_blocks),
        "dropped_degenerate_faces": dropped_degenerate,
        "nonmanifold_edges_split": nonmanifold_edges_split,
    }
    component_base: dict[int, int] = {}
    component_cursor = 0
    for block_index, block in enumerate(face_blocks):
        component_base[block_index] = component_cursor
        component_cursor += len(block["components"])

    repeat_groups = []
    shape_groups: dict[str, list[int]] = {}
    for block_index, block in enumerate(face_blocks):
        shape_groups.setdefault(str(block["shape_hash"]), []).append(block_index)
    for block_indices in shape_groups.values():
        if len(block_indices) < 2:
            continue
        canonical_index = block_indices[0]
        canonical = face_blocks[canonical_index]
        members = []
        for member_index in block_indices[1:]:
            member = face_blocks[member_index]
            if not np.array_equal(canonical["faces"], member["faces"]):
                continue
            if [
                (vertices, faces)
                for vertices, faces in canonical["components"]
            ] != [
                (vertices, faces) for vertices, faces in member["components"]
            ]:
                continue
            error, radius = proper_rigid_error(canonical["world"], member["world"])
            if not np.isfinite(error) or radius <= 1e-12 or error > 1e-5 * radius + 1e-10:
                continue
            members.append(member_index)
        if not members:
            continue
        for local_component, (vertices, faces) in enumerate(canonical["components"]):
            repeat_groups.append(
                {
                    "id": f"exact_shape_{len(repeat_groups):03d}",
                    "permission": "may_share",
                    "canonical_component": component_base[canonical_index]
                    + local_component,
                    "members": [
                        {
                            "component": component_base[member_index]
                            + local_component,
                            "vertex_to_canonical": list(range(len(vertices))),
                            "face_to_canonical": list(range(len(faces))),
                        }
                        for member_index in members
                    ],
                }
            )
    metadata["connected_components"] = component_cursor
    metadata["repeat_groups"] = len(repeat_groups)
    metadata["repeat_components"] = sum(
        1 + len(group["members"]) for group in repeat_groups
    )
    if args.repeat_manifest is not None:
        args.repeat_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.repeat_manifest.write_text(
            json.dumps(
                {
                    "version": 1,
                    "relative_tolerance": 1e-5,
                    "repeat_groups": repeat_groups,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    if args.metadata is not None:
        args.metadata.parent.mkdir(parents=True, exist_ok=True)
        args.metadata.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
