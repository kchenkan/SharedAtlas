"""Export the first physical instance and final SharedAtlas UVs for MeshLab."""

from __future__ import annotations

import argparse
import colorsys
import json
from pathlib import Path

from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_obj", type=Path)
    parser.add_argument("uv_json", type=Path)
    parser.add_argument("output_obj", type=Path)
    parser.add_argument("--faces", type=int, required=True)
    parser.add_argument("--vertices", type=int, required=True)
    parser.add_argument("--source-size", type=int, default=1024)
    parser.add_argument("--padding", type=int, default=4)
    args = parser.parse_args()

    vertices = []
    faces = []
    for line in args.source_obj.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "v" and len(vertices) < args.vertices:
            vertices.append(tuple(float(value) for value in fields[1:4]))
        elif fields[0] == "f" and len(faces) < args.faces:
            faces.append(tuple(int(corner.split("/")[0]) for corner in fields[1:4]))

    artifact = json.loads(args.uv_json.read_text(encoding="utf-8"))
    uv_faces = [entry["uv"] for entry in artifact["faces"][: args.faces]]
    all_uv = [point for face in uv_faces for point in face]
    x0 = max(0, int(min(point[0] for point in all_uv) * args.source_size))
    x1 = min(args.source_size, int(max(point[0] for point in all_uv) * args.source_size + 0.999999))
    y0 = max(0, int(min(1.0 - point[1] for point in all_uv) * args.source_size))
    y1 = min(args.source_size, int(max(1.0 - point[1] for point in all_uv) * args.source_size + 0.999999))
    width = x1 - x0 + 2 * args.padding
    height = y1 - y0 + 2 * args.padding

    args.output_obj.parent.mkdir(parents=True, exist_ok=True)
    stem = args.output_obj.stem
    mtl_path = args.output_obj.with_suffix(".mtl")
    texture_path = args.output_obj.with_name(stem + "_texture.png")

    with args.output_obj.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(f"mtllib {mtl_path.name}\n")
        stream.write("o Suzanne_SharedAtlas_Canonical\n")
        for x, y, z in vertices:
            stream.write(f"v {x:.9g} {y:.9g} {z:.9g}\n")
        for face in uv_faces:
            for u, v in face:
                new_u = (u * args.source_size - x0 + args.padding) / width
                screen_y = (1.0 - v) * args.source_size
                new_v = 1.0 - (screen_y - y0 + args.padding) / height
                stream.write(f"vt {new_u:.12g} {new_v:.12g}\n")
        stream.write("usemtl SharedAtlasDiagnostic\n")
        for face_index, face in enumerate(faces):
            texture_base = face_index * 3 + 1
            stream.write(
                "f " + " ".join(
                    f"{vertex}/{texture_base + corner}"
                    for corner, vertex in enumerate(face)
                ) + "\n"
            )

    mtl_path.write_text(
        "newmtl SharedAtlasDiagnostic\n"
        "Ka 1.0 1.0 1.0\n"
        "Kd 1.0 1.0 1.0\n"
        "Ks 0.0 0.0 0.0\n"
        "d 1.0\n"
        "illum 1\n"
        f"map_Kd {texture_path.name}\n",
        encoding="utf-8",
    )

    image = Image.new("RGB", (width, height))
    pixels = image.load()
    for y in range(height):
        old_v = 1.0 - (y - args.padding + y0 + 0.5) / args.source_size
        for x in range(width):
            old_u = (x - args.padding + x0 + 0.5) / args.source_size
            checker = (int(old_u * 24) + int(old_v * 24)) & 1
            value = 0.94 if checker else 0.72
            hue = (0.62 + 0.42 * old_u + 0.18 * old_v) % 1.0
            rgb = colorsys.hsv_to_rgb(hue, 0.58, value)
            pixels[x, y] = tuple(round(channel * 255) for channel in rgb)
    image.save(texture_path)

    print(
        f"wrote {args.output_obj} with {len(vertices)} vertices, {len(faces)} faces, "
        f"and {width}x{height} texture"
    )


if __name__ == "__main__":
    main()
