"""Render a SharedAtlas final-UV JSON artifact as a standalone atlas PNG."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

from PIL import Image, ImageDraw


PALETTE = [
    (75, 126, 224),
    (65, 174, 139),
    (151, 103, 214),
    (221, 139, 68),
    (52, 160, 191),
    (210, 86, 112),
]


def vertex_key(vertex):
    return tuple(round(float(value), 9) for value in vertex)


def edge_key(left, right):
    return tuple(sorted((vertex_key(left), vertex_key(right))))


def triangle_key(vertices):
    return tuple(sorted(vertex_key(vertex) for vertex in vertices))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--supersample", type=int, default=2)
    args = parser.parse_args()

    artifact = json.loads(args.input.read_text(encoding="utf-8"))
    unique = {}
    for face in artifact["faces"]:
        vertices = face["uv"]
        unique.setdefault(triangle_key(vertices), vertices)
    triangles = list(unique.values())

    edge_faces = defaultdict(list)
    for face_index, vertices in enumerate(triangles):
        for corner in range(3):
            edge_faces[edge_key(vertices[corner], vertices[(corner + 1) % 3])].append(face_index)

    neighbors = defaultdict(set)
    for incident in edge_faces.values():
        if len(incident) == 2:
            neighbors[incident[0]].add(incident[1])
            neighbors[incident[1]].add(incident[0])

    chart_ids = [-1] * len(triangles)
    chart = 0
    for seed in range(len(triangles)):
        if chart_ids[seed] >= 0:
            continue
        chart_ids[seed] = chart
        queue = deque([seed])
        while queue:
            face = queue.popleft()
            for neighbor in neighbors[face]:
                if chart_ids[neighbor] < 0:
                    chart_ids[neighbor] = chart
                    queue.append(neighbor)
        chart += 1

    scale = args.size * args.supersample
    image = Image.new("RGB", (scale, scale), (247, 248, 251))
    draw = ImageDraw.Draw(image)

    def pixel(vertex):
        u, v = vertex
        return (round(u * scale), round((1.0 - v) * scale))

    for face_index, vertices in enumerate(triangles):
        color = PALETTE[chart_ids[face_index] % len(PALETTE)]
        fill = tuple(round(channel * 0.78 + 255 * 0.22) for channel in color)
        draw.polygon([pixel(vertex) for vertex in vertices], fill=fill)

    interior = (218, 223, 232)
    boundary = (35, 47, 68)
    for edge, incident in edge_faces.items():
        left, right = edge
        if len(incident) == 1:
            draw.line([pixel(left), pixel(right)], fill=boundary, width=3 * args.supersample)
        else:
            draw.line([pixel(left), pixel(right)], fill=interior, width=args.supersample)

    draw.rectangle(
        (0, 0, scale - 1, scale - 1),
        outline=(90, 99, 116),
        width=args.supersample,
    )
    image.resize((args.size, args.size), Image.Resampling.LANCZOS).save(args.output)
    print(f"wrote {args.output}: {len(triangles)} unique triangles, {chart} UV charts")


if __name__ == "__main__":
    main()
