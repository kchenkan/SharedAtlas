"""Bake a continuous object-space diagnostic texture and render final UVs.

The clean views reveal actual sampling discontinuities. The lower views draw
the UV seam edges in red, so a reviewer can distinguish an existing chart seam
from a visible texture crack. The optional OBJ/MTL export opens directly in
MeshLab with the same baked texture.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        fields = raw_line.split()
        if not fields:
            continue
        if fields[0] == "v":
            vertices.append(tuple(float(value) for value in fields[1:4]))
        elif fields[0] == "f":
            if len(fields) != 4:
                raise ValueError("Only triangulated OBJ input is supported")
            indices = []
            for corner in fields[1:4]:
                index = int(corner.split("/")[0])
                indices.append(index - 1 if index > 0 else len(vertices) + index)
            faces.append(tuple(indices))
    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def load_uv_layout(
    path: Path, face_count: int
) -> tuple[np.ndarray, int, int, dict]:
    artifact = json.loads(path.read_text(encoding="utf-8"))
    entries = artifact["faces"]
    if len(entries) != face_count:
        raise ValueError(
            f"UV layout has {len(entries)} faces but OBJ has {face_count}"
        )
    for expected, entry in enumerate(entries):
        if int(entry["face"]) != expected:
            raise ValueError("UV layout face order is not contiguous")
    uv = np.asarray([entry["uv"] for entry in entries], dtype=np.float64)
    return (
        uv,
        int(artifact["atlas_width"]),
        int(artifact["atlas_height"]),
        artifact,
    )


def mesh_components(faces: np.ndarray, vertex_count: int) -> list[np.ndarray]:
    """Match the C++ component IDs and local-vertex ordering exactly."""
    parent = np.arange(vertex_count, dtype=np.int32)

    def find(value: int) -> int:
        while int(parent[value]) != value:
            parent[value] = parent[int(parent[value])]
            value = int(parent[value])
        return value

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for face in faces:
        union(int(face[0]), int(face[1]))
        union(int(face[1]), int(face[2]))

    root_to_component: dict[int, int] = {}
    for face in faces:
        root = find(int(face[0]))
        root_to_component.setdefault(root, len(root_to_component))

    grouped: list[list[int]] = [[] for _ in root_to_component]
    for vertex in range(vertex_count):
        root = find(vertex)
        component = root_to_component.get(root)
        if component is not None:
            grouped[component].append(vertex)
    return [np.asarray(vertices, dtype=np.int32) for vertices in grouped]


def canonical_diagnostic_vertices(
    vertices: np.ndarray,
    faces: np.ndarray,
    uv_artifact: dict,
    repeat_manifest_path: Path | None,
) -> tuple[np.ndarray, int]:
    """Map shared instances to canonical coordinates before diagnostic baking.

    A global object-space field assigns translated copies different colors. That
    is wrong for intentional UV reuse. The manifest correspondence makes each
    shared member evaluate the same field as its canonical component.
    """
    shared_groups = {
        str(group["id"]): group
        for group in uv_artifact.get("repeat_groups", [])
        if bool(group.get("shared"))
    }
    if not shared_groups:
        return vertices.copy(), 0
    if repeat_manifest_path is None:
        raise ValueError(
            "The UV layout contains shared repeat groups; --repeat-manifest is "
            "required for a reuse-aware diagnostic bake"
        )

    manifest = json.loads(repeat_manifest_path.read_text(encoding="utf-8"))
    manifest_groups = {
        str(group["id"]): group for group in manifest.get("repeat_groups", [])
    }
    components = mesh_components(faces, len(vertices))
    result = vertices.copy()
    mapped_components = 0
    for group_id, selected in shared_groups.items():
        if group_id not in manifest_groups:
            raise ValueError(f"Shared repeat group {group_id!r} is absent from manifest")
        group = manifest_groups[group_id]
        canonical_id = int(group["canonical_component"])
        if canonical_id != int(selected["canonical_component"]):
            raise ValueError(f"Canonical component mismatch for repeat group {group_id!r}")
        canonical_vertices = components[canonical_id]
        selected_members = {int(value) for value in selected.get("member_components", [])}
        for member in group.get("members", []):
            member_id = int(member["component"])
            if member_id not in selected_members:
                continue
            physical_vertices = components[member_id]
            correspondence = np.asarray(member["vertex_to_canonical"], dtype=np.int32)
            if len(correspondence) != len(physical_vertices):
                raise ValueError(f"Vertex correspondence size mismatch for {group_id!r}")
            if np.any(correspondence < 0) or np.any(correspondence >= len(canonical_vertices)):
                raise ValueError(f"Vertex correspondence is out of range for {group_id!r}")
            result[physical_vertices] = vertices[canonical_vertices[correspondence]]
            mapped_components += 1
    return result, mapped_components


def barycentric_grid(points: np.ndarray, width: int, height: int):
    minimum = np.maximum(np.floor(points.min(axis=0)).astype(int), 0)
    maximum = np.minimum(
        np.ceil(points.max(axis=0)).astype(int), [width - 1, height - 1]
    )
    if np.any(maximum < minimum):
        return None
    xs = np.arange(minimum[0], maximum[0] + 1)
    ys = np.arange(minimum[1], maximum[1] + 1)
    grid_x, grid_y = np.meshgrid(xs, ys)
    sample_x = grid_x + 0.5
    sample_y = grid_y + 0.5
    a, b, c = points
    denominator = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (
        a[1] - c[1]
    )
    if abs(denominator) <= 1e-14:
        return None
    first = (
        (b[1] - c[1]) * (sample_x - c[0])
        + (c[0] - b[0]) * (sample_y - c[1])
    ) / denominator
    second = (
        (c[1] - a[1]) * (sample_x - c[0])
        + (a[0] - c[0]) * (sample_y - c[1])
    ) / denominator
    third = 1.0 - first - second
    inside = (first >= -1e-8) & (second >= -1e-8) & (third >= -1e-8)
    if not np.any(inside):
        return None
    return grid_x, grid_y, np.stack((first, second, third), axis=-1), inside


def diagnostic_color(points: np.ndarray, bounds_min: np.ndarray, span: np.ndarray):
    normalized = np.clip((points - bounds_min) / span, 0.0, 1.0)
    base = 0.28 + 0.68 * np.stack(
        (
            0.25 + 0.75 * normalized[..., 0],
            0.30 + 0.70 * normalized[..., 1],
            0.35 + 0.65 * normalized[..., 2],
        ),
        axis=-1,
    )
    phase = (
        5.0 * normalized[..., 0]
        + 4.0 * normalized[..., 1]
        + 3.0 * normalized[..., 2]
    )
    contour = 0.82 + 0.18 * np.cos(2.0 * math.pi * phase)
    return np.clip(base * contour[..., None], 0.0, 1.0)


def dilate_texture(texture: np.ndarray, covered: np.ndarray, steps: int) -> None:
    for _ in range(steps):
        accumulated = np.zeros_like(texture)
        count = np.zeros(covered.shape, dtype=np.int16)
        for dy, dx in (
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1), (0, 1),
            (1, -1), (1, 0), (1, 1),
        ):
            source_y = slice(max(0, -dy), covered.shape[0] - max(0, dy))
            source_x = slice(max(0, -dx), covered.shape[1] - max(0, dx))
            target_y = slice(max(0, dy), covered.shape[0] - max(0, -dy))
            target_x = slice(max(0, dx), covered.shape[1] - max(0, -dx))
            valid = covered[source_y, source_x]
            accumulated[target_y, target_x] += texture[source_y, source_x] * valid[..., None]
            count[target_y, target_x] += valid
        grow = (~covered) & (count > 0)
        texture[grow] = accumulated[grow] / count[grow, None]
        covered[grow] = True


def bake_texture(
    vertices: np.ndarray,
    faces: np.ndarray,
    uv_faces: np.ndarray,
    width: int,
    height: int,
    padding: int,
) -> np.ndarray:
    texture = np.full((height, width, 3), 0.08, dtype=np.float64)
    covered = np.zeros((height, width), dtype=bool)
    bounds_min = vertices.min(axis=0)
    span = np.maximum(vertices.max(axis=0) - bounds_min, 1e-12)
    for face_index, face in enumerate(faces):
        uv = uv_faces[face_index]
        pixels = np.column_stack(
            (uv[:, 0] * width, (1.0 - uv[:, 1]) * height)
        )
        raster = barycentric_grid(pixels, width, height)
        if raster is None:
            continue
        grid_x, grid_y, weights, inside = raster
        positions = weights @ vertices[face]
        colors = diagnostic_color(positions, bounds_min, span)
        selected_y = grid_y[inside]
        selected_x = grid_x[inside]
        texture[selected_y, selected_x] = colors[inside]
        covered[selected_y, selected_x] = True
    dilate_texture(texture, covered, padding)
    return np.clip(texture, 0.0, 1.0)


def project(vertices: np.ndarray, azimuth_degrees: float, elevation_degrees: float):
    azimuth = math.radians(azimuth_degrees)
    elevation = math.radians(elevation_degrees)
    screen_x = math.cos(azimuth) * vertices[:, 0] - math.sin(azimuth) * vertices[:, 1]
    radial = math.sin(azimuth) * vertices[:, 0] + math.cos(azimuth) * vertices[:, 1]
    screen_y = math.cos(elevation) * vertices[:, 2] - math.sin(elevation) * radial
    depth = math.sin(elevation) * vertices[:, 2] + math.cos(elevation) * radial
    return np.column_stack((screen_x, screen_y)), depth


def bilinear_sample(texture: np.ndarray, uv: np.ndarray) -> np.ndarray:
    # Standard normalized texture coordinates place texel centers at
    # (i + 0.5) / size.  Converting with ``uv * size - 0.5`` keeps sampling,
    # the C++ packer's pixel-edge coordinates, Sander stretch, and the raster
    # validator in the same coordinate system.  The previous align-corners
    # ``size - 1`` mapping made visual quality change when a fixed-budget
    # layout was merely embedded in a taller canvas.
    x = np.clip(
        np.clip(uv[..., 0], 0.0, 1.0) * texture.shape[1] - 0.5,
        0.0,
        texture.shape[1] - 1,
    )
    y = np.clip(
        (1.0 - np.clip(uv[..., 1], 0.0, 1.0)) * texture.shape[0] - 0.5,
        0.0,
        texture.shape[0] - 1,
    )
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = np.minimum(x0 + 1, texture.shape[1] - 1)
    y1 = np.minimum(y0 + 1, texture.shape[0] - 1)
    fx = x - x0
    fy = y - y0
    return (
        texture[y0, x0] * (1.0 - fx)[..., None] * (1.0 - fy)[..., None]
        + texture[y0, x1] * fx[..., None] * (1.0 - fy)[..., None]
        + texture[y1, x0] * (1.0 - fx)[..., None] * fy[..., None]
        + texture[y1, x1] * fx[..., None] * fy[..., None]
    )


def seam_correspondences(faces: np.ndarray, uv_faces: np.ndarray):
    incident: dict[tuple[int, int], list[dict[int, np.ndarray]]] = {}
    for face_index, face in enumerate(faces):
        for corner in range(3):
            left = int(face[corner])
            right = int(face[(corner + 1) % 3])
            key = tuple(sorted((left, right)))
            incident.setdefault(key, []).append(
                {
                    left: uv_faces[face_index, corner],
                    right: uv_faces[face_index, (corner + 1) % 3],
                }
            )
    result = []
    for edge, mappings in incident.items():
        if len(mappings) < 2:
            continue
        reference = mappings[0]
        if any(
            np.linalg.norm(reference[edge[0]] - mapping[edge[0]]) > 1e-9
            or np.linalg.norm(reference[edge[1]] - mapping[edge[1]]) > 1e-9
            for mapping in mappings[1:]
        ):
            result.append((edge, reference, mappings[1:]))
    return result


def seam_sampling_metrics(texture: np.ndarray, correspondences):
    differences: list[float] = []
    edge_errors: dict[tuple[int, int], float] = {}
    parameters = np.linspace(0.05, 0.95, 19)
    for edge, reference, alternatives in correspondences:
        left, right = edge
        reference_uv = (
            (1.0 - parameters[:, None]) * reference[left]
            + parameters[:, None] * reference[right]
        )
        reference_color = bilinear_sample(texture, reference_uv)
        current_edge_differences: list[float] = []
        for alternative in alternatives:
            alternative_uv = (
                (1.0 - parameters[:, None]) * alternative[left]
                + parameters[:, None] * alternative[right]
            )
            alternative_color = bilinear_sample(texture, alternative_uv)
            current = np.sqrt(
                np.mean((reference_color - alternative_color) ** 2, axis=1)
            )
            differences.extend(current)
            current_edge_differences.extend(current)
        edge_errors[edge] = max(current_edge_differences, default=0.0)
    values = np.asarray(differences, dtype=np.float64)
    metrics = {
        "seam_edge_count": len(correspondences),
        "seam_sample_count": int(values.size),
        "mean_seam_rgb_rmse": float(values.mean()) if values.size else 0.0,
        "p95_seam_rgb_rmse": float(np.quantile(values, 0.95)) if values.size else 0.0,
        "p99_seam_rgb_rmse": float(np.quantile(values, 0.99)) if values.size else 0.0,
        "maximum_seam_rgb_rmse": float(values.max()) if values.size else 0.0,
        "samples_over_0_05": int(np.count_nonzero(values > 0.05)),
        "samples_over_0_10": int(np.count_nonzero(values > 0.10)),
        "edges_over_0_05": int(sum(value > 0.05 for value in edge_errors.values())),
        "edges_over_0_10": int(sum(value > 0.10 for value in edge_errors.values())),
    }
    return metrics, edge_errors


def mip_seam_sampling_metrics(
    texture: np.ndarray, correspondences, maximum_level: int
) -> list[dict]:
    """Measure the same seam samples after ordinary box-filter mip generation."""
    current = texture
    results = []
    for level in range(maximum_level + 1):
        metrics, _ = seam_sampling_metrics(current, correspondences)
        results.append(
            {
                "level": level,
                "width": int(current.shape[1]),
                "height": int(current.shape[0]),
                **metrics,
            }
        )
        if level == maximum_level or min(current.shape[:2]) <= 1:
            break
        next_width = max(1, current.shape[1] // 2)
        next_height = max(1, current.shape[0] // 2)
        image = Image.fromarray(np.uint8(np.clip(current * 255.0, 0, 255)))
        current = np.asarray(
            image.resize((next_width, next_height), Image.Resampling.BOX),
            dtype=np.float64,
        ) / 255.0
    return results


def render_view(
    vertices: np.ndarray,
    faces: np.ndarray,
    uv_faces: np.ndarray,
    texture: np.ndarray,
    size: int,
    azimuth: float,
    elevation: float,
):
    projected, depth = project(vertices, azimuth, elevation)
    minimum = projected.min(axis=0)
    span = np.maximum(projected.max(axis=0) - minimum, 1e-12)
    scale = 0.90 * (size - 1) / max(span)
    offset = 0.5 * np.array([size - 1, size - 1]) - scale * (
        minimum + 0.5 * span
    )
    pixels = projected * scale + offset
    pixels[:, 1] = size - 1 - pixels[:, 1]
    image = np.full((size, size, 3), [0.94, 0.95, 0.97], dtype=np.float64)
    z_buffer = np.full((size, size), -np.inf, dtype=np.float64)
    light = np.asarray([0.35, -0.42, 0.84], dtype=np.float64)
    light /= np.linalg.norm(light)
    for face_index, face in enumerate(faces):
        raster = barycentric_grid(pixels[face], size, size)
        if raster is None:
            continue
        grid_x, grid_y, weights, inside = raster
        candidate_depth = weights @ depth[face]
        visible = inside & (candidate_depth > z_buffer[grid_y, grid_x])
        if not np.any(visible):
            continue
        uv = weights @ uv_faces[face_index]
        colors = bilinear_sample(texture, uv)
        a, b, c = vertices[face]
        normal = np.cross(b - a, c - a)
        normal_length = np.linalg.norm(normal)
        lighting = 0.45 if normal_length <= 1e-14 else 0.42 + 0.58 * abs(
            float(np.dot(normal / normal_length, light))
        )
        colors = np.clip(colors * lighting, 0.0, 1.0)
        selected_y = grid_y[visible]
        selected_x = grid_x[visible]
        image[selected_y, selected_x] = colors[visible]
        z_buffer[selected_y, selected_x] = candidate_depth[visible]
    return image, pixels, depth, z_buffer


def render_signal_view(
    geometry_vertices: np.ndarray,
    signal_vertices: np.ndarray,
    faces: np.ndarray,
    size: int,
    azimuth: float,
    elevation: float,
) -> np.ndarray:
    """Render the analytic diagnostic surface signal without atlas sampling."""
    projected, depth = project(geometry_vertices, azimuth, elevation)
    minimum = projected.min(axis=0)
    span_2d = np.maximum(projected.max(axis=0) - minimum, 1e-12)
    scale = 0.90 * (size - 1) / max(span_2d)
    offset = 0.5 * np.array([size - 1, size - 1]) - scale * (
        minimum + 0.5 * span_2d
    )
    pixels = projected * scale + offset
    pixels[:, 1] = size - 1 - pixels[:, 1]
    image = np.full((size, size, 3), [0.94, 0.95, 0.97], dtype=np.float64)
    z_buffer = np.full((size, size), -np.inf, dtype=np.float64)
    light = np.asarray([0.35, -0.42, 0.84], dtype=np.float64)
    light /= np.linalg.norm(light)
    signal_minimum = signal_vertices.min(axis=0)
    signal_span = np.maximum(signal_vertices.max(axis=0) - signal_minimum, 1e-12)
    for face in faces:
        raster = barycentric_grid(pixels[face], size, size)
        if raster is None:
            continue
        grid_x, grid_y, weights, inside = raster
        candidate_depth = weights @ depth[face]
        visible = inside & (candidate_depth > z_buffer[grid_y, grid_x])
        if not np.any(visible):
            continue
        signal_positions = weights @ signal_vertices[face]
        colors = diagnostic_color(signal_positions, signal_minimum, signal_span)
        a, b, c = geometry_vertices[face]
        normal = np.cross(b - a, c - a)
        normal_length = np.linalg.norm(normal)
        lighting = 0.45 if normal_length <= 1e-14 else 0.42 + 0.58 * abs(
            float(np.dot(normal / normal_length, light))
        )
        colors = np.clip(colors * lighting, 0.0, 1.0)
        selected_y = grid_y[visible]
        selected_x = grid_x[visible]
        image[selected_y, selected_x] = colors[visible]
        z_buffer[selected_y, selected_x] = candidate_depth[visible]
    return image


def overlay_seams(
    image: np.ndarray,
    seams: list[tuple[int, int]],
    pixels: np.ndarray,
    depth: np.ndarray,
    z_buffer: np.ndarray,
    edge_errors: dict[tuple[int, int], float],
) -> np.ndarray:
    canvas = Image.fromarray(np.uint8(np.clip(image * 255.0, 0, 255)))
    draw = ImageDraw.Draw(canvas)
    tolerance = max(1e-6, 0.01 * (float(depth.max()) - float(depth.min())))
    for left, right in seams:
        midpoint = 0.5 * (pixels[left] + pixels[right])
        x = int(np.clip(round(midpoint[0]), 0, z_buffer.shape[1] - 1))
        y = int(np.clip(round(midpoint[1]), 0, z_buffer.shape[0] - 1))
        midpoint_depth = 0.5 * (depth[left] + depth[right])
        if midpoint_depth + tolerance < z_buffer[y, x]:
            continue
        high_error = edge_errors.get((left, right), 0.0) > 0.05
        draw.line(
            [tuple(pixels[left]), tuple(pixels[right])],
            fill=(255, 196, 0) if high_error else (245, 38, 58),
            width=4 if high_error else 2,
        )
    return np.asarray(canvas, dtype=np.float64) / 255.0


def add_panel(canvas: Image.Image, panel: np.ndarray, x: int, y: int, label: str):
    panel_image = Image.fromarray(np.uint8(np.clip(panel * 255.0, 0, 255)))
    canvas.paste(panel_image, (x, y + 34))
    draw = ImageDraw.Draw(canvas)
    draw.text((x + 8, y + 8), label, fill=(25, 35, 55), font=ImageFont.load_default())


def export_meshlab(
    path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    uv_faces: np.ndarray,
    texture_path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    material_path = path.with_suffix(".mtl")
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(f"mtllib {material_path.name}\n")
        stream.write("o SharedAtlas_TexturedReview\n")
        for vertex in vertices:
            stream.write(f"v {vertex[0]:.12g} {vertex[1]:.12g} {vertex[2]:.12g}\n")
        for uv in uv_faces.reshape(-1, 2):
            stream.write(f"vt {uv[0]:.12g} {uv[1]:.12g}\n")
        stream.write("usemtl SharedAtlasDiagnosticBake\n")
        for face_index, face in enumerate(faces):
            texture_base = 3 * face_index + 1
            stream.write(
                "f "
                + " ".join(
                    f"{int(vertex) + 1}/{texture_base + corner}"
                    for corner, vertex in enumerate(face)
                )
                + "\n"
            )
    material_path.write_text(
        "newmtl SharedAtlasDiagnosticBake\n"
        "Ka 1.0 1.0 1.0\nKd 1.0 1.0 1.0\nKs 0.0 0.0 0.0\n"
        "d 1.0\nillum 1\n"
        f"map_Kd {texture_path.name}\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mesh", type=Path)
    parser.add_argument("uv_json", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--texture-output", type=Path, required=True)
    parser.add_argument("--obj-output", type=Path)
    parser.add_argument("--metrics-output", type=Path)
    parser.add_argument("--repeat-manifest", type=Path)
    parser.add_argument("--size", type=int, default=720)
    parser.add_argument("--padding", type=int, default=2)
    parser.add_argument("--mip-levels", type=int, default=3)
    args = parser.parse_args()

    vertices, faces = load_obj(args.mesh)
    uv_faces, atlas_width, atlas_height, uv_artifact = load_uv_layout(
        args.uv_json, len(faces)
    )
    diagnostic_vertices, mapped_components = canonical_diagnostic_vertices(
        vertices, faces, uv_artifact, args.repeat_manifest
    )
    texture = bake_texture(
        diagnostic_vertices, faces, uv_faces, atlas_width, atlas_height, args.padding
    )
    args.texture_output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.uint8(texture * 255.0)).save(args.texture_output)

    correspondences = seam_correspondences(faces, uv_faces)
    seams = [edge for edge, _, _ in correspondences]
    sampling_metrics, edge_errors = seam_sampling_metrics(texture, correspondences)
    sampling_metrics["reuse_mapped_member_components"] = mapped_components
    sampling_metrics["mip_levels"] = mip_seam_sampling_metrics(
        texture, correspondences, max(0, args.mip_levels)
    )
    views = []
    overlays = []
    for azimuth in (-58.0, 122.0):
        image, pixels, depth, z_buffer = render_view(
            vertices, faces, uv_faces, texture, args.size, azimuth, 34.0
        )
        views.append(image)
        overlays.append(
            overlay_seams(image, seams, pixels, depth, z_buffer, edge_errors)
        )

    margin = 18
    header = 50
    canvas = Image.new(
        "RGB",
        (2 * args.size + 3 * margin, 2 * (args.size + 34) + header + 3 * margin),
        (244, 246, 249),
    )
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin, 16),
        f"SharedAtlas textured-model seam review | {len(seams)} internal UV seam edges",
        fill=(20, 30, 50),
        font=ImageFont.load_default(),
    )
    first_y = header + margin
    second_y = first_y + args.size + 34 + margin
    add_panel(canvas, views[0], margin, first_y, "Clean diagnostic bake - view A")
    add_panel(canvas, views[1], 2 * margin + args.size, first_y, "Clean diagnostic bake - view B")
    add_panel(canvas, overlays[0], margin, second_y, "UV seams: red; >0.05 RGB RMSE: yellow")
    add_panel(
        canvas, overlays[1], 2 * margin + args.size, second_y,
        "UV seams: red; >0.05 RGB RMSE: yellow",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)

    if args.obj_output is not None:
        export_meshlab(
            args.obj_output, vertices, faces, uv_faces, args.texture_output
        )
    if args.metrics_output is not None:
        args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_output.write_text(
            json.dumps(sampling_metrics, indent=2) + "\n", encoding="utf-8"
        )
    print(
        f"wrote {args.output}: {len(faces)} faces, {len(seams)} UV seam edges, "
        f"{atlas_width}x{atlas_height} baked texture, "
        f"{mapped_components} reuse-mapped members, "
        f"mean seam RGB RMSE {sampling_metrics['mean_seam_rgb_rmse']:.6f}"
    )


if __name__ == "__main__":
    main()
