"""Render a packed atlas beside its final face-corner mapping on the OBJ mesh."""

from __future__ import annotations

import argparse
import colorsys
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image, ImageDraw


REUSE_COLORS = [
    (0.12, 0.67, 0.53),
    (0.94, 0.49, 0.20),
    (0.45, 0.35, 0.86),
    (0.10, 0.58, 0.78),
    (0.88, 0.25, 0.43),
    (0.72, 0.64, 0.12),
]


def diagnostic_color(u: float, v: float) -> tuple[float, float, float]:
    checker = (int(u * 24) + int(v * 24)) & 1
    value = 0.94 if checker else 0.72
    hue = (0.62 + 0.42 * u + 0.18 * v) % 1.0
    return colorsys.hsv_to_rgb(hue, 0.58, value)


def load_obj(path: Path):
    vertices = []
    faces = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        fields = raw_line.split()
        if not fields:
            continue
        if fields[0] == "v":
            vertices.append(tuple(float(value) for value in fields[1:4]))
        elif fields[0] == "f":
            faces.append(tuple(int(corner.split("/")[0]) - 1 for corner in fields[1:4]))
    return np.asarray(vertices, dtype=float), np.asarray(faces, dtype=int)


def face_component_ids(faces: np.ndarray, vertex_count: int) -> np.ndarray:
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

    roots: dict[int, int] = {}
    result = np.empty(len(faces), dtype=int)
    for face_index, face in enumerate(faces):
        root = find(int(face[0]))
        result[face_index] = roots.setdefault(root, len(roots))
    return result


def render_atlas_mask(
    uv_faces, face_components: np.ndarray, component_groups: dict[int, int], size: int
) -> np.ndarray:
    image = Image.new("RGB", (size, size), (246, 247, 250))
    draw = ImageDraw.Draw(image)
    seen = set()
    unique_faces = []
    for face_index, uv in enumerate(uv_faces):
        key = tuple(sorted((round(float(u), 9), round(float(v), 9)) for u, v in uv))
        if key in seen:
            continue
        seen.add(key)
        group = component_groups.get(int(face_components[face_index]), -1)
        unique_faces.append((uv, group))
        if group >= 0:
            color = REUSE_COLORS[group % len(REUSE_COLORS)]
            fill = tuple(round(255 * (0.82 * channel + 0.18)) for channel in color)
        else:
            fill = (205, 214, 226)
        draw.polygon(
            [(round(u * size), round((1.0 - v) * size)) for u, v in uv],
            fill=fill,
        )
    for uv, group in unique_faces:
        color = (43, 53, 70) if group >= 0 else (92, 104, 122)
        draw.line(
            [(round(u * size), round((1.0 - v) * size)) for u, v in (*uv, uv[0])],
            fill=color,
            width=1,
        )
    return np.asarray(image, dtype=float) / 255.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("obj", type=Path)
    parser.add_argument("uv_json", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--atlas-size", type=int, default=1024)
    parser.add_argument("--orbits-json", type=Path)
    args = parser.parse_args()

    vertices, faces = load_obj(args.obj)
    artifact = json.loads(args.uv_json.read_text(encoding="utf-8"))
    uv_faces = [face["uv"] for face in artifact["faces"]]
    if len(faces) != len(uv_faces):
        raise ValueError("OBJ and final UV artifact have different face counts")

    components = face_component_ids(faces, len(vertices))
    shared_groups = [
        group for group in artifact.get("repeat_groups", []) if group.get("shared")
    ]
    component_groups: dict[int, int] = {}
    component_labels: dict[int, str] = {}
    for group_index, group in enumerate(shared_groups):
        canonical = int(group["canonical_component"])
        members = [int(value) for value in group.get("member_components", [])]
        component_groups[canonical] = group_index
        component_labels[canonical] = f"R{group_index + 1} C"
        for member_index, component in enumerate(members, start=1):
            component_groups[component] = group_index
            component_labels[component] = f"R{group_index + 1} M{member_index}"

    atlas = render_atlas_mask(
        uv_faces, components, component_groups, args.atlas_size
    )
    all_uv = np.asarray(uv_faces, dtype=float).reshape(-1, 2)
    padding = 4
    x0 = max(0, int(np.floor(all_uv[:, 0].min() * args.atlas_size)))
    x1 = min(args.atlas_size, int(np.ceil(all_uv[:, 0].max() * args.atlas_size)))
    y0 = max(0, int(np.floor((1.0 - all_uv[:, 1].max()) * args.atlas_size)))
    y1 = min(args.atlas_size, int(np.ceil((1.0 - all_uv[:, 1].min()) * args.atlas_size)))
    content = atlas[y0:y1, x0:x1]
    atlas = np.full(
        (content.shape[0] + 2 * padding, content.shape[1] + 2 * padding, 3),
        (0.965, 0.969, 0.98),
        dtype=float,
    )
    atlas[padding : padding + content.shape[0], padding : padding + content.shape[1]] = content
    triangles = vertices[faces]
    face_colors = []
    for face_index, uv in enumerate(uv_faces):
        group = component_groups.get(int(components[face_index]), -1)
        if group >= 0:
            face_colors.append(REUSE_COLORS[group % len(REUSE_COLORS)])
        else:
            u = sum(vertex[0] for vertex in uv) / 3.0
            v = sum(vertex[1] for vertex in uv) / 3.0
            base = diagnostic_color(u, v)
            face_colors.append(tuple(0.35 * channel + 0.62 for channel in base))

    figure = plt.figure(figsize=(16, 8), dpi=160, facecolor="white")
    atlas_axis = figure.add_subplot(1, 2, 1)
    atlas_axis.imshow(atlas, interpolation="nearest")
    atlas_axis.set_title(
        f"Tight atlas · {atlas.shape[1]} × {atlas.shape[0]} · {padding}px outer padding",
        fontsize=15,
        pad=12,
    )
    atlas_axis.set_xticks([])
    atlas_axis.set_yticks([])
    for spine in atlas_axis.spines.values():
        spine.set_color("#5c6678")
        spine.set_linewidth(0.8)

    mapping_axis = figure.add_subplot(1, 2, 2)
    azimuth = np.deg2rad(-58.0)
    elevation = np.deg2rad(34.0)
    screen_x = np.cos(azimuth) * vertices[:, 0] - np.sin(azimuth) * vertices[:, 1]
    depth = np.sin(azimuth) * vertices[:, 0] + np.cos(azimuth) * vertices[:, 1]
    screen_y = np.cos(elevation) * vertices[:, 2] - np.sin(elevation) * depth
    projected = np.column_stack((screen_x, screen_y))
    collection = PolyCollection(
        projected[faces],
        facecolors=face_colors,
        edgecolors=(0.16, 0.19, 0.26, 0.18),
        linewidths=0.08,
    )
    mapping_axis.add_collection(collection)

    merged_orbits = [int(value) for value in artifact.get("merged_boundary_orbits", [])]
    if merged_orbits and args.orbits_json is not None:
        orbit_artifact = json.loads(args.orbits_json.read_text(encoding="utf-8"))
        selected = set(merged_orbits)
        for orbit in orbit_artifact.get("boundary_orbits", []):
            if int(orbit["orbit_id"]) not in selected:
                continue
            for boundary in orbit.get("boundaries", []):
                for left, right in boundary.get("physical_edges", []):
                    segment = projected[[int(left), int(right)]]
                    mapping_axis.plot(
                        segment[:, 0], segment[:, 1], color="#00d4ff",
                        linewidth=1.5, solid_capstyle="round", zorder=4
                    )
    mapping_axis.autoscale_view()
    mapping_axis.margins(0.015)
    mapping_axis.set_aspect("equal", adjustable="box")
    mapping_axis.set_axis_off()
    shared_instances = sum(
        1 + len(group.get("member_components", [])) for group in shared_groups
    )
    mapping_label = (
        f"Final mapping · {shared_instances} components in "
        f"{len(shared_groups)} shared groups"
        if shared_groups
        else "Final mapping · unique charts"
    )
    if merged_orbits:
        mapping_label += f" · {len(merged_orbits)} merged seam orbits"
    mapping_axis.set_title(mapping_label, fontsize=15, pad=12)

    for component, label in component_labels.items():
        face_indices = np.flatnonzero(components == component)
        if len(face_indices) == 0:
            continue
        vertex_indices = np.unique(faces[face_indices].reshape(-1))
        center = projected[vertex_indices].mean(axis=0)
        group = component_groups[component]
        mapping_axis.text(
            center[0], center[1], label, ha="center", va="center", fontsize=7,
            color="white", weight="bold", zorder=5,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": REUSE_COLORS[group % len(REUSE_COLORS)], "edgecolor": "white", "linewidth": 0.7, "alpha": 0.95},
        )

    legend_handles = [
        Patch(
            facecolor=REUSE_COLORS[index % len(REUSE_COLORS)],
            edgecolor="none",
            label=f"R{index + 1}: canonical + {len(group.get('member_components', []))} members",
        )
        for index, group in enumerate(shared_groups)
    ]
    if merged_orbits:
        legend_handles.append(
            Line2D([0], [0], color="#00d4ff", linewidth=2.2, label="removed synchronized seam")
        )
    if legend_handles:
        mapping_axis.legend(
            handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.02),
            frameon=False, fontsize=8, ncol=min(3, len(legend_handles))
        )

    figure.subplots_adjust(left=0.025, right=0.985, top=0.93, bottom=0.025, wspace=0.07)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
