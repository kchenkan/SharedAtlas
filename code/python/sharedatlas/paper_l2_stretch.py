"""Compute Sander L2 and Linf stretch for atlas downscaling.

This implements Sander et al.'s triangle L2 norm for the affine mapping from
each packed triangle to its input-chart counterpart, followed by their
input-area-weighted mesh L2 norm.  Linf is the largest singular value over all
evaluated triangles.  The input and packed coordinates are both converted to
texel units before evaluation.  Consequently, a rigid mapping at unchanged
size has stretch 1, while uniform downscaling by s has stretch 1/s.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def load_obj_face_uvs(path: Path) -> list[list[tuple[float, float]]]:
    texcoords: list[tuple[float, float]] = []
    faces: list[list[tuple[float, float]]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        fields = raw_line.split()
        if not fields:
            continue
        if fields[0] == "vt":
            texcoords.append((float(fields[1]), float(fields[2])))
        elif fields[0] == "f":
            if len(fields) != 4:
                raise ValueError("The L2 evaluator requires triangulated OBJ faces")
            face = []
            for corner in fields[1:]:
                indices = corner.split("/")
                if len(indices) < 2 or not indices[1]:
                    raise ValueError("Every OBJ face corner must have a texture index")
                index = int(indices[1])
                if index < 0:
                    index = len(texcoords) + index
                else:
                    index -= 1
                face.append(texcoords[index])
            faces.append(face)
    return faces


def determinant(a: tuple[float, float], b: tuple[float, float]) -> float:
    return a[0] * b[1] - a[1] * b[0]


def subtract(
    left: tuple[float, float], right: tuple[float, float]
) -> tuple[float, float]:
    return left[0] - right[0], left[1] - right[1]


def l2_stretch(
    input_faces: list[list[tuple[float, float]]],
    packed_document: dict,
    input_resolution: int,
) -> dict:
    packed_by_face = {
        int(face["face"]): [tuple(map(float, uv)) for uv in face["uv"]]
        for face in packed_document["faces"]
    }
    atlas_width = int(packed_document["atlas_width"])
    atlas_height = int(packed_document["atlas_height"])
    weighted_squared_stretch = 0.0
    total_input_area = 0.0
    maximum_stretch = 0.0
    degenerate_count = 0
    flip_count = 0

    for face_index, input_uv in enumerate(input_faces):
        packed_uv = packed_by_face.get(face_index)
        if packed_uv is None:
            raise ValueError(f"Packed artifact is missing face {face_index}")
        input_texels = [
            (uv[0] * input_resolution, uv[1] * input_resolution)
            for uv in input_uv
        ]
        packed_texels = [
            (uv[0] * atlas_width, uv[1] * atlas_height) for uv in packed_uv
        ]
        u1 = subtract(input_texels[1], input_texels[0])
        u2 = subtract(input_texels[2], input_texels[0])
        p1 = subtract(packed_texels[1], packed_texels[0])
        p2 = subtract(packed_texels[2], packed_texels[0])
        input_det = determinant(u1, u2)
        packed_det = determinant(p1, p2)
        input_area = 0.5 * abs(input_det)
        if input_area <= 1e-14 or abs(packed_det) <= 1e-14:
            degenerate_count += 1
            continue
        if input_det * packed_det < 0.0:
            flip_count += 1

        # J = U * inverse(P), where U and P have triangle edge vectors as
        # columns.  J maps packed texel-space directions to input texel space.
        inverse_p00 = p2[1] / packed_det
        inverse_p01 = -p2[0] / packed_det
        inverse_p10 = -p1[1] / packed_det
        inverse_p11 = p1[0] / packed_det
        j00 = u1[0] * inverse_p00 + u2[0] * inverse_p10
        j01 = u1[0] * inverse_p01 + u2[0] * inverse_p11
        j10 = u1[1] * inverse_p00 + u2[1] * inverse_p10
        j11 = u1[1] * inverse_p01 + u2[1] * inverse_p11
        triangle_l2_squared = 0.5 * (
            j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11
        )
        # The squared singular values are the eigenvalues of J^T J.  Sander's
        # per-triangle Linf stretch is the larger singular value, and the mesh
        # Linf norm is its maximum over the surface.
        frobenius_squared = (
            j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11
        )
        determinant_squared = (j00 * j11 - j01 * j10) ** 2
        discriminant = max(
            0.0,
            frobenius_squared * frobenius_squared
            - 4.0 * determinant_squared,
        )
        sigma_max = math.sqrt(
            max(0.0, 0.5 * (frobenius_squared + math.sqrt(discriminant)))
        )
        maximum_stretch = max(maximum_stretch, sigma_max)
        weighted_squared_stretch += triangle_l2_squared * input_area
        total_input_area += input_area

    if total_input_area <= 0.0:
        raise ValueError("No non-degenerate input triangles were evaluated")
    value = math.sqrt(weighted_squared_stretch / total_input_area)
    return {
        "metric": "Sander stretch between packed and input chart triangles",
        "reference": "Sander et al. 2001; used by FastAtlas and TABI",
        "lower_is_better": True,
        "ideal": 1.0,
        "l2_stretch": value,
        "linf_stretch": maximum_stretch,
        "input_resolution": input_resolution,
        "packed_atlas_width": atlas_width,
        "packed_atlas_height": atlas_height,
        "input_face_count": len(input_faces),
        "evaluated_face_count": len(input_faces) - degenerate_count,
        "degenerate_face_count": degenerate_count,
        "flip_count": flip_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_obj", type=Path)
    parser.add_argument("packed_uv", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--input-resolution", type=int, required=True)
    args = parser.parse_args()
    input_faces = load_obj_face_uvs(args.input_obj)
    packed = json.loads(args.packed_uv.read_text(encoding="utf-8"))
    result = l2_stretch(input_faces, packed, args.input_resolution)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f'wrote {args.output}: L2 {result["l2_stretch"]:.6f}, '
        f'Linf {result["linf_stretch"]:.6f}'
    )


if __name__ == "__main__":
    main()
