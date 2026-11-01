"""Transfer face-corner UVs from a remeshed OBJ to its source topology.

UV unwrappers such as UVAtlas duplicate position vertices at chart seams.  For
controlled comparisons we need the generated chart layout while retaining the
source mesh's physical position indices, seam lengths, and connected parts.
This tool assumes face order is preserved and matches the three corners of
each output face to the corresponding source face geometrically.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def load_obj(path: Path):
    positions: list[tuple[float, float, float]] = []
    texcoords: list[tuple[float, float]] = []
    faces: list[list[tuple[int, int]]] = []
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        fields = raw_line.split()
        if not fields or fields[0].startswith("#"):
            continue
        if fields[0] == "v":
            positions.append(tuple(float(value) for value in fields[1:4]))
        elif fields[0] == "vt":
            texcoords.append(tuple(float(value) for value in fields[1:3]))
        elif fields[0] == "f":
            if len(fields) != 4:
                raise ValueError(f"{path}:{line_number}: expected a triangle")
            face = []
            for token in fields[1:]:
                parts = token.split("/")
                if len(parts) < 2 or not parts[1]:
                    raise ValueError(f"{path}:{line_number}: missing UV index")
                face.append((int(parts[0]) - 1, int(parts[1]) - 1))
            faces.append(face)
    return np.asarray(positions), np.asarray(texcoords), faces


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("uv_mesh", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--relative-tolerance", type=float, default=1e-6)
    args = parser.parse_args()

    source_positions, _, source_faces = load_obj(args.source)
    output_positions, output_uvs, output_faces = load_obj(args.uv_mesh)
    if len(source_faces) != len(output_faces):
        raise ValueError(
            f"Face count changed: source={len(source_faces)}, output={len(output_faces)}"
        )
    extent = np.ptp(source_positions, axis=0)
    tolerance = max(float(np.linalg.norm(extent)) * args.relative_tolerance, 1e-9)

    transferred: list[list[tuple[int, int]]] = []
    maximum_error = 0.0
    for face_index, (source_face, output_face) in enumerate(
        zip(source_faces, output_faces)
    ):
        source_points = source_positions[[corner[0] for corner in source_face]]
        output_points = output_positions[[corner[0] for corner in output_face]]
        distances = np.linalg.norm(
            source_points[:, None, :] - output_points[None, :, :], axis=2
        )
        choices: list[int] = []
        used: set[int] = set()
        for source_corner in range(3):
            candidates = np.argsort(distances[source_corner])
            matched = next(
                (int(candidate) for candidate in candidates if int(candidate) not in used),
                None,
            )
            if matched is None or distances[source_corner, matched] > tolerance:
                raise ValueError(
                    f"Face {face_index} cannot be matched within tolerance {tolerance:g}"
                )
            used.add(matched)
            choices.append(matched)
            maximum_error = max(maximum_error, float(distances[source_corner, matched]))
        transferred.append(
            [
                (source_face[source_corner][0], output_face[choices[source_corner]][1])
                for source_corner in range(3)
            ]
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(f"# Physical topology from {args.source.name}\n")
        stream.write(f"# UV chart layout from {args.uv_mesh.name}\n")
        for x, y, z in source_positions:
            stream.write(f"v {x:.9g} {y:.9g} {z:.9g}\n")
        for u, v in output_uvs:
            stream.write(f"vt {u:.9g} {v:.9g}\n")
        for face in transferred:
            stream.write(
                "f " + " ".join(f"{vertex + 1}/{uv + 1}" for vertex, uv in face) + "\n"
            )
    print(
        f"wrote {args.output}: {len(source_positions)} physical vertices, "
        f"{len(transferred)} faces, max corner error {maximum_error:.3g}"
    )


if __name__ == "__main__":
    main()
