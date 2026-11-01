"""Render an operation-level audit of exact reuse and synchronized merging."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import FancyArrowPatch, Patch

from sharedatlas.render_atlas_mapping import face_component_ids, load_obj


GROUP_COLORS = ["#21a783", "#ef7c33"]
BEFORE_COLORS = ["#7c83e8", "#ef7187"]
MERGED_COLOR = "#34a7c1"
INK = "#253044"
MUTED = "#667085"
SEAM = "#f04438"


def uv_key(point) -> tuple[float, float]:
    return round(float(point[0]), 9), round(float(point[1]), 9)


def uv_edge_key(left, right):
    return tuple(sorted((uv_key(left), uv_key(right))))


def chart_ids(uv_faces) -> np.ndarray:
    edge_faces: dict[object, list[int]] = defaultdict(list)
    for face_index, uv in enumerate(uv_faces):
        for corner in range(3):
            edge_faces[uv_edge_key(uv[corner], uv[(corner + 1) % 3])].append(
                face_index
            )
    neighbors: dict[int, set[int]] = defaultdict(set)
    for incident in edge_faces.values():
        if len(incident) == 2:
            left, right = incident
            neighbors[left].add(right)
            neighbors[right].add(left)
    result = np.full(len(uv_faces), -1, dtype=int)
    chart = 0
    for seed in range(len(uv_faces)):
        if result[seed] >= 0:
            continue
        result[seed] = chart
        queue = deque([seed])
        while queue:
            face = queue.popleft()
            for neighbor in neighbors[face]:
                if result[neighbor] < 0:
                    result[neighbor] = chart
                    queue.append(neighbor)
        chart += 1
    return result


def chart_ids_for_subset(uv_faces, face_indices) -> np.ndarray:
    indices = [int(value) for value in face_indices]
    local = chart_ids([uv_faces[index] for index in indices])
    result = np.full(len(uv_faces), -1, dtype=int)
    for local_index, face_index in enumerate(indices):
        result[face_index] = int(local[local_index])
    return result


def normalize(points: np.ndarray, target=(0.0, 0.0, 1.0, 1.0)) -> np.ndarray:
    x, y, width, height = target
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    extent = np.maximum(maximum - minimum, 1e-12)
    scale = min(width / extent[0], height / extent[1])
    centered = (points - 0.5 * (minimum + maximum)) * scale
    centered += np.array([x + 0.5 * width, y + 0.5 * height])
    return centered


def project(vertices: np.ndarray) -> np.ndarray:
    azimuth = np.deg2rad(-58.0)
    elevation = np.deg2rad(34.0)
    screen_x = np.cos(azimuth) * vertices[:, 0] - np.sin(azimuth) * vertices[:, 1]
    depth = np.sin(azimuth) * vertices[:, 0] + np.cos(azimuth) * vertices[:, 1]
    screen_y = np.cos(elevation) * vertices[:, 2] - np.sin(elevation) * depth
    return np.column_stack((screen_x, screen_y))


def draw_component(axis, projected, faces, face_indices, box, color, label):
    used_vertices = np.unique(faces[face_indices].reshape(-1))
    remap = {int(vertex): index for index, vertex in enumerate(used_vertices)}
    local_points = normalize(projected[used_vertices], box)
    local_faces = np.vectorize(remap.get)(faces[face_indices])
    axis.add_collection(
        PolyCollection(
            local_points[local_faces],
            facecolors=color,
            edgecolors=(1, 1, 1, 0.45),
            linewidths=0.15,
        )
    )
    x, y, width, _ = box
    axis.text(x + 0.5 * width, y - 0.035, label, ha="center", va="top",
              color=INK, fontsize=8, weight="bold")


def draw_uv_faces(axis, uv_faces, face_indices, box, color, edge=INK, linewidth=0.25):
    triangles = np.asarray([uv_faces[index] for index in face_indices], dtype=float)
    flat = triangles.reshape(-1, 2)
    transformed = normalize(flat, box).reshape(-1, 3, 2)
    axis.add_collection(
        PolyCollection(
            transformed,
            facecolors=color,
            edgecolors=edge,
            linewidths=linewidth,
        )
    )
    return transformed


def draw_uv_chart_grid(axis, uv_faces, face_indices, box, color):
    global_chart_ids = chart_ids_for_subset(uv_faces, face_indices)
    chart_faces: dict[int, list[int]] = defaultdict(list)
    for face_index in face_indices:
        chart_faces[int(global_chart_ids[face_index])].append(int(face_index))
    charts = sorted(chart_faces.values(), key=lambda values: (-len(values), values[0]))
    columns = min(5, max(1, len(charts)))
    rows = (len(charts) + columns - 1) // columns
    x, y, width, height = box
    cell_width = width / columns
    cell_height = height / rows
    for index, indices in enumerate(charts):
        column = index % columns
        row = rows - 1 - index // columns
        inset = 0.06
        draw_uv_faces(
            axis,
            uv_faces,
            indices,
            (
                x + column * cell_width + inset * cell_width,
                y + row * cell_height + inset * cell_height,
                cell_width * (1.0 - 2.0 * inset),
                cell_height * (1.0 - 2.0 * inset),
            ),
            color,
            linewidth=0.12,
        )
    return len(charts)


def edge_adjacent_faces(faces: np.ndarray):
    result: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for face_index, face in enumerate(faces):
        for corner in range(3):
            left = int(face[corner])
            right = int(face[(corner + 1) % 3])
            result[tuple(sorted((left, right)))].append((face_index, corner))
    return result


def draw_seam(axis, uv_faces, edge_map, physical_edges, face_filter, box, color):
    selected_faces = sorted(face_filter)
    triangles = np.asarray([uv_faces[index] for index in selected_faces], dtype=float)
    flat = triangles.reshape(-1, 2)
    minimum = flat.min(axis=0)
    maximum = flat.max(axis=0)
    extent = np.maximum(maximum - minimum, 1e-12)
    x, y, width, height = box
    scale = min(width / extent[0], height / extent[1])
    offset = np.array([x + 0.5 * width, y + 0.5 * height]) - 0.5 * (
        minimum + maximum
    ) * scale
    for physical_edge in physical_edges:
        for face_index, corner in edge_map[tuple(sorted(map(int, physical_edge)))]:
            if face_index not in face_filter:
                continue
            uv = uv_faces[face_index]
            segment = np.asarray([uv[corner], uv[(corner + 1) % 3]], dtype=float)
            segment = segment * scale + offset
            axis.plot(segment[:, 0], segment[:, 1], color=color, linewidth=2.3,
                      solid_capstyle="round", zorder=5)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("obj", type=Path)
    parser.add_argument("reuse_uv", type=Path)
    parser.add_argument("merged_uv", type=Path)
    parser.add_argument("orbits_json", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--orbit", type=int, default=17)
    args = parser.parse_args()

    vertices, faces = load_obj(args.obj)
    components = face_component_ids(faces, len(vertices))
    projected = project(vertices)
    reuse = json.loads(args.reuse_uv.read_text(encoding="utf-8"))
    merged = json.loads(args.merged_uv.read_text(encoding="utf-8"))
    orbits = json.loads(args.orbits_json.read_text(encoding="utf-8"))
    reuse_uv = [face["uv"] for face in reuse["faces"]]
    merged_uv = [face["uv"] for face in merged["faces"]]
    if len(faces) != len(reuse_uv) or len(faces) != len(merged_uv):
        raise ValueError("OBJ and UV artifacts have different face counts")

    groups = [group for group in merged.get("repeat_groups", []) if group.get("shared")]
    selected_orbit = next(
        orbit for orbit in orbits["boundary_orbits"]
        if int(orbit["orbit_id"]) == args.orbit
    )
    canonical_boundary = selected_orbit["boundaries"][0]
    physical_edges = canonical_boundary["physical_edges"]
    edge_map = edge_adjacent_faces(faces)
    incident_faces = {
        face_index
        for physical_edge in physical_edges
        for face_index, _ in edge_map[tuple(sorted(map(int, physical_edge)))]
    }

    canonical_component = int(canonical_boundary["component_id"])
    canonical_component_faces = np.flatnonzero(components == canonical_component)
    before_charts = chart_ids_for_subset(reuse_uv, canonical_component_faces)
    after_charts = chart_ids_for_subset(merged_uv, canonical_component_faces)
    before_chart_set = {int(before_charts[index]) for index in incident_faces}
    after_chart_set = {int(after_charts[index]) for index in incident_faces}
    before_faces = {
        index for index, chart in enumerate(before_charts) if int(chart) in before_chart_set
    }
    after_faces = {
        index for index, chart in enumerate(after_charts) if int(chart) in after_chart_set
    }

    figure = plt.figure(figsize=(18, 10), dpi=170, facecolor="white")
    reuse_axis = figure.add_axes((0.035, 0.53, 0.93, 0.40))
    merge_axis = figure.add_axes((0.035, 0.06, 0.93, 0.38))
    for axis in (reuse_axis, merge_axis):
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_axis_off()

    reuse_axis.text(0, 1.03, "A. Exact canonical reuse: geometry is repeated; atlas storage is not",
                    fontsize=16, weight="bold", color=INK, va="bottom")
    y_rows = [0.62, 0.12]
    for group_index, group in enumerate(groups):
        canonical = int(group["canonical_component"])
        members = [int(value) for value in group.get("member_components", [])]
        physical = [canonical, *members]
        y = y_rows[group_index]
        count = len(physical)
        cell_width = 0.072
        gap = 0.025
        start_x = 0.015
        for index, component in enumerate(physical):
            x = start_x + index * (cell_width + gap)
            face_indices = np.flatnonzero(components == component)
            role = "C" if index == 0 else f"M{index}"
            draw_component(
                reuse_axis, projected, faces, face_indices,
                (x, y, cell_width, 0.25), GROUP_COLORS[group_index],
                f"{role} (comp {component})",
            )
        arrow_start = start_x + count * (cell_width + gap) - gap + 0.015
        reuse_axis.add_patch(
            FancyArrowPatch(
                (arrow_start, y + 0.13), (0.64, y + 0.13),
                arrowstyle="-|>", mutation_scale=18, linewidth=2,
                color=GROUP_COLORS[group_index],
            )
        )
        canonical_faces = np.flatnonzero(components == canonical)
        canonical_chart_count = draw_uv_chart_grid(
            reuse_axis, reuse_uv, canonical_faces,
            (0.67, y - 0.01, 0.29, 0.30), GROUP_COLORS[group_index],
        )
        reuse_axis.text(
            0.815, y + 0.30,
            f"one stored {canonical_chart_count}-chart UV allocation for {count} components",
            ha="center", va="bottom", fontsize=10, color=INK, weight="bold",
        )
        reuse_axis.text(
            0.815, y - 0.035,
            "Members reference these exact canonical atlas coordinates",
            ha="center", va="top", fontsize=8.5, color=MUTED,
        )

    reuse_axis.text(
        0.50, 0.00,
        "Measured effect on turtle: 85 physical chart instances -> 52 stored canonical charts",
        ha="center", va="bottom", fontsize=11, color=INK, weight="bold",
    )

    merge_axis.text(0, 1.04, "B. Synchronized merge: the same seam decision is removed on every repeat",
                    fontsize=16, weight="bold", color=INK, va="bottom")
    before_box = (0.02, 0.15, 0.34, 0.65)
    after_box = (0.64, 0.15, 0.34, 0.65)
    before_indices = sorted(before_faces)
    before_triangles = np.asarray([reuse_uv[index] for index in before_indices], dtype=float)
    before_transformed = normalize(before_triangles.reshape(-1, 2), before_box).reshape(-1, 3, 2)
    ordered_before_charts = sorted(before_chart_set)
    before_palette = {
        chart: BEFORE_COLORS[index % len(BEFORE_COLORS)]
        for index, chart in enumerate(ordered_before_charts)
    }
    merge_axis.add_collection(
        PolyCollection(
            before_transformed,
            facecolors=[before_palette[int(before_charts[index])] for index in before_indices],
            edgecolors=INK,
            linewidths=0.20,
        )
    )
    draw_seam(merge_axis, reuse_uv, edge_map, physical_edges, before_faces,
              before_box, SEAM)
    draw_uv_faces(
        merge_axis, merged_uv, sorted(after_faces), after_box,
        MERGED_COLOR, linewidth=0.20,
    )
    draw_seam(merge_axis, merged_uv, edge_map, physical_edges, after_faces,
              after_box, "#00b8d9")
    merge_axis.text(0.19, 0.89, "BEFORE: two UV charts + retained seam", ha="center",
                    fontsize=11, color=INK, weight="bold")
    merge_axis.text(0.81, 0.89, "AFTER: one connected UV chart", ha="center",
                    fontsize=11, color=INK, weight="bold")
    merge_axis.add_patch(
        FancyArrowPatch(
            (0.39, 0.50), (0.61, 0.50), arrowstyle="simple",
            mutation_scale=24, linewidth=0, color="#98a2b3",
        )
    )
    components_text = ", ".join(
        str(boundary["component_id"]) for boundary in selected_orbit["boundaries"]
    )
    edge_counts = [int(boundary["edge_count"]) for boundary in selected_orbit["boundaries"]]
    merge_axis.text(
        0.50, 0.69,
        f"orbit {args.orbit}: one decision applied to components {components_text}",
        ha="center", va="bottom", fontsize=10, color=INK, weight="bold",
    )
    merge_axis.text(
        0.50, 0.38,
        f"{edge_counts[0]} corresponding seam edges removed on each of {len(edge_counts)} copies",
        ha="center", va="top", fontsize=9, color=MUTED,
    )
    merge_axis.text(
        0.50, 0.02,
        "All 11 accepted boundary orbits: stored charts 52 -> 41; physical charts 85 -> 54; reuse-state seam -32.36%",
        ha="center", va="bottom", fontsize=11, color=INK, weight="bold",
    )
    merge_axis.legend(
        handles=[
            Patch(facecolor=BEFORE_COLORS[0], label="pre-merge chart A"),
            Patch(facecolor=BEFORE_COLORS[1], label="pre-merge chart B"),
            Patch(facecolor=MERGED_COLOR, label="merged chart"),
            Patch(facecolor=SEAM, label="selected synchronized seam"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=4,
        frameon=False, fontsize=8,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
