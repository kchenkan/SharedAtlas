"""Rank glTF/GLB assets by mesh and instancing complexity.

This is intentionally a read-only dataset inspection tool.  It reports both
unique glTF geometries and scene-node instances because repeated node use is a
useful signal for SharedAtlas's exact-reuse benchmark.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import trimesh


def inspect(path: Path) -> dict[str, object]:
    scene = trimesh.load(path, force="scene", process=False)
    geometry_instances = Counter()
    instance_faces = 0
    instance_vertices = 0
    for node in scene.graph.nodes_geometry:
        _, geometry_name = scene.graph[node]
        geometry = scene.geometry[geometry_name]
        geometry_instances[geometry_name] += 1
        instance_faces += len(geometry.faces)
        instance_vertices += len(geometry.vertices)

    geometries = list(scene.geometry.values())
    shape_groups: dict[str, list[trimesh.Trimesh]] = {}
    for geometry in geometries:
        shape_groups.setdefault(geometry.identifier_hash, []).append(geometry)
    repeated_shape_groups = [group for group in shape_groups.values() if len(group) > 1]
    repeated_instances = sum(
        count for count in geometry_instances.values() if count > 1
    )
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "geometry_count": len(geometries),
        "instance_count": len(scene.graph.nodes_geometry),
        "instanced_geometry_count": sum(
            count > 1 for count in geometry_instances.values()
        ),
        "repeated_instance_count": repeated_instances,
        "shape_repeat_group_count": len(repeated_shape_groups),
        "shape_repeat_instance_count": sum(len(group) for group in repeated_shape_groups),
        "shape_repeat_saved_faces": sum(
            (len(group) - 1) * len(group[0].faces)
            for group in repeated_shape_groups
        ),
        "unique_vertices": sum(len(geometry.vertices) for geometry in geometries),
        "unique_faces": sum(len(geometry.faces) for geometry in geometries),
        "instance_vertices": instance_vertices,
        "instance_faces": instance_faces,
        "uv_geometry_count": sum(
            getattr(geometry.visual, "uv", None) is not None
            for geometry in geometries
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--pattern", default="*.glb")
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    rows = [inspect(path) for path in sorted(args.root.rglob(args.pattern))]
    rows.sort(
        key=lambda row: (
            int(row["shape_repeat_saved_faces"]),
            int(row["repeated_instance_count"]),
            int(row["instance_faces"]),
            int(row["instance_count"]),
        ),
        reverse=True,
    )
    document = {
        "asset_count": len(rows),
        "sort": [
            "shape_repeat_saved_faces",
            "repeated_instance_count",
            "instance_faces",
            "instance_count",
        ],
        "assets": rows,
    }
    text = json.dumps(document, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(json.dumps(rows[: args.top], indent=2))


if __name__ == "__main__":
    main()
