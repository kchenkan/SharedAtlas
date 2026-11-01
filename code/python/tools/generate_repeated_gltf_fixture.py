"""Convert one UV-mapped glTF triangle mesh into an exact-repeat OBJ fixture."""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path


COMPONENT_FORMATS = {5123: "H", 5125: "I", 5126: "f"}
TYPE_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}


def read_accessor(document: dict, binary: bytes, accessor_id: int):
    accessor = document["accessors"][accessor_id]
    view = document["bufferViews"][accessor["bufferView"]]
    component_format = COMPONENT_FORMATS[accessor["componentType"]]
    width = TYPE_WIDTHS[accessor["type"]]
    component_size = struct.calcsize("<" + component_format)
    stride = view.get("byteStride", component_size * width)
    offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    unpack = struct.Struct("<" + component_format * width).unpack_from
    return [unpack(binary, offset + index * stride) for index in range(accessor["count"])]


def deduplicate(values):
    unique = []
    lookup = {}
    indices = []
    for value in values:
        key = tuple(float(component) for component in value)
        if key not in lookup:
            lookup[key] = len(unique)
            unique.append(key)
        indices.append(lookup[key])
    return unique, indices


def deduplicate_texcoords(texcoords, position_index):
    unique = []
    lookup = {}
    indices = []
    for source_index, value in enumerate(texcoords):
        uv = tuple(float(component) for component in value)
        key = (position_index[source_index], uv)
        if key not in lookup:
            lookup[key] = len(unique)
            unique.append(uv)
        indices.append(lookup[key])
    return unique, indices


def connected_components(faces, position_index):
    vertex_count = max(position_index) + 1
    parent = list(range(vertex_count))

    def find(vertex):
        while parent[vertex] != vertex:
            parent[vertex] = parent[parent[vertex]]
            vertex = parent[vertex]
        return vertex

    def union(left, right):
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for face in faces:
        vertices = [position_index[source_index] for source_index in face]
        union(vertices[0], vertices[1])
        union(vertices[1], vertices[2])

    grouped_faces = {}
    grouped_vertices = {}
    for face_index, face in enumerate(faces):
        root = find(position_index[face[0]])
        grouped_faces.setdefault(root, []).append(face_index)
        grouped_vertices.setdefault(root, set()).update(position_index[index] for index in face)

    roots = sorted(grouped_faces, key=lambda root: grouped_faces[root][0])
    return [
        (sorted(grouped_vertices[root]), grouped_faces[root])
        for root in roots
    ]


def triangle_area2_2d(a, b, c):
    return abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def triangle_area2_3d(a, b, c):
    ab = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    ac = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
    cross = (
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    )
    return math.sqrt(sum(component * component for component in cross))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("gltf", type=Path)
    parser.add_argument("--copies", type=int, default=4)
    parser.add_argument("--spacing", type=float, default=4.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    document = json.loads(args.gltf.read_text(encoding="utf-8"))
    primitive = document["meshes"][0]["primitives"][0]
    binary_path = args.gltf.parent / document["buffers"][0]["uri"]
    binary = binary_path.read_bytes()

    positions = read_accessor(document, binary, primitive["attributes"]["POSITION"])
    texcoords = read_accessor(document, binary, primitive["attributes"]["TEXCOORD_0"])
    indices = [int(value[0]) for value in read_accessor(document, binary, primitive["indices"])]
    if len(indices) % 3:
        raise ValueError("Only triangle-list primitives are supported")

    unique_positions, position_index = deduplicate(positions)
    unique_texcoords, texcoord_index = deduplicate_texcoords(texcoords, position_index)
    source_faces = [indices[index : index + 3] for index in range(0, len(indices), 3)]
    faces = [
        face
        for face in source_faces
        if triangle_area2_3d(*(positions[index] for index in face)) > 1e-12
        and triangle_area2_2d(*(texcoords[index] for index in face)) > 1e-12
    ]
    dropped_faces = len(source_faces) - len(faces)
    components = connected_components(faces, position_index)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("# Repeated Suzanne development fixture; source and license in README.md\n")
        for copy in range(args.copies):
            x_offset = (copy % 2) * args.spacing
            y_offset = (copy // 2) * args.spacing
            for x, y, z in unique_positions:
                stream.write(f"v {x + x_offset:.9g} {y + y_offset:.9g} {z:.9g}\n")
        for u, v in unique_texcoords:
            stream.write(f"vt {u:.9g} {v:.9g}\n")

        vertex_count = len(unique_positions)
        for copy in range(args.copies):
            vertex_offset = copy * vertex_count
            stream.write(f"g suzanne_{copy}\n")
            for face in faces:
                corners = []
                for source_index in face:
                    vertex = vertex_offset + position_index[source_index] + 1
                    texcoord = texcoord_index[source_index] + 1
                    corners.append(f"{vertex}/{texcoord}")
                stream.write("f " + " ".join(corners) + "\n")

    manifest = {
        "version": 1,
        "relative_tolerance": 1e-6,
        "repeat_groups": [],
    }
    component_count = len(components)
    for component, (component_vertices, component_faces) in enumerate(components):
        manifest["repeat_groups"].append(
            {
                "id": f"suzanne_part_{component:02d}",
                "permission": "may_share",
                "canonical_component": component,
                "members": [
                    {
                        "component": copy * component_count + component,
                        "vertex_to_canonical": list(range(len(component_vertices))),
                        "face_to_canonical": list(range(len(component_faces))),
                    }
                    for copy in range(1, args.copies)
                ],
            }
        )
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"wrote {args.output}: {args.copies} components, "
        f"{len(unique_positions) * args.copies} vertices, {len(faces) * args.copies} faces, "
        f"{len(unique_texcoords)} UV vertices, {component_count} connected parts per copy, "
        f"{dropped_faces} degenerate source faces removed"
    )


if __name__ == "__main__":
    main()
