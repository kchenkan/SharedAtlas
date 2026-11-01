"""Affinely transform and recrop an exported UV atlas in pixel space.

This is a deterministic candidate generator for small global rotation and
axis-density probes. Rotation preserves triangle shapes and distances;
anisotropic scale intentionally changes directional sampling and therefore must
be judged by the normal Sander/SAE/FLIP and validity gates.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--degrees", type=float, required=True)
    parser.add_argument("--scale-x", type=float, default=1.0)
    parser.add_argument("--scale-y", type=float, default=1.0)
    parser.add_argument("--padding", type=float, default=4.0)
    parser.add_argument("--phase-x", type=float, default=0.0)
    parser.add_argument("--phase-y", type=float, default=0.0)
    args = parser.parse_args()
    if args.padding < 0.0 or not math.isfinite(args.padding):
        parser.error("--padding must be finite and nonnegative")
    if min(args.scale_x, args.scale_y) <= 0.0 or not all(
        math.isfinite(value) for value in (args.scale_x, args.scale_y)
    ):
        parser.error("axis scales must be finite and positive")
    if min(args.phase_x, args.phase_y) < 0.0 or not all(
        math.isfinite(value) for value in (args.phase_x, args.phase_y)
    ):
        parser.error("phase offsets must be finite and nonnegative")

    document = json.loads(args.input.read_text(encoding="utf-8"))
    width = int(document["atlas_width"])
    height = int(document["atlas_height"])
    if width <= 0 or height <= 0:
        raise ValueError("input atlas dimensions must be positive")

    angle = math.radians(args.degrees)
    cosine = math.cos(angle)
    sine = math.sin(angle)
    rotated: list[list[tuple[float, float]]] = []
    all_points: list[tuple[float, float]] = []
    for face in document["faces"]:
        face_points = []
        for u, v in face["uv"]:
            x = float(u) * width
            y = float(v) * height
            scaled_x = args.scale_x * x
            scaled_y = args.scale_y * y
            point = (
                cosine * scaled_x - sine * scaled_y,
                sine * scaled_x + cosine * scaled_y,
            )
            face_points.append(point)
            all_points.append(point)
        rotated.append(face_points)
    if not all_points:
        raise ValueError("input layout has no UV points")

    minimum_x = min(point[0] for point in all_points)
    minimum_y = min(point[1] for point in all_points)
    maximum_x = max(point[0] for point in all_points)
    maximum_y = max(point[1] for point in all_points)
    output_width = max(1, math.ceil(maximum_x - minimum_x + 2.0 * args.padding))
    output_height = max(1, math.ceil(maximum_y - minimum_y + 2.0 * args.padding))
    slack_x = output_width - (maximum_x - minimum_x + 2.0 * args.padding)
    slack_y = output_height - (maximum_y - minimum_y + 2.0 * args.padding)
    if args.phase_x > slack_x + 1e-9 or args.phase_y > slack_y + 1e-9:
        parser.error(
            "phase offset exceeds recrop slack "
            f"({slack_x:.9f}, {slack_y:.9f})"
        )
    offset_x = args.padding + args.phase_x - minimum_x
    offset_y = args.padding + args.phase_y - minimum_y

    for face, face_points in zip(document["faces"], rotated, strict=True):
        face["uv"] = [
            [
                (point[0] + offset_x) / output_width,
                (point[1] + offset_y) / output_height,
            ]
            for point in face_points
        ]
    document["atlas_width"] = output_width
    document["atlas_height"] = output_height
    document["rotation_probe"] = {
        "source": str(args.input.resolve()),
        "degrees": args.degrees,
        "scale_x": args.scale_x,
        "scale_y": args.scale_y,
        "outer_padding_px": args.padding,
        "phase_x_px": args.phase_x,
        "phase_y_px": args.phase_y,
        "available_phase_slack_px": [slack_x, slack_y],
        "rigid_pixel_space_transform": (
            abs(args.scale_x - 1.0) < 1e-15
            and abs(args.scale_y - 1.0) < 1e-15
        ),
        "requires_independent_validation": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}: {output_width}x{output_height}")


if __name__ == "__main__":
    main()
