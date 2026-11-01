"""Fast topology-preserving shelf repacking for large microchart sets."""

from __future__ import annotations

import copy
import math
from typing import Any, Iterable

import numpy as np

from sharedatlas.packing_aware_carving import _chart_face_groups


def microchart_shelf_repack_document(
    source_document: dict[str, Any],
    *,
    gutter_px: int,
    maximum_dimension: int,
    container_widths: Iterable[int],
) -> dict[str, Any]:
    """Repack fixed charts by integer translation using a width portfolio.

    Chart shapes, orientations, scales, and fractional texel phases remain
    unchanged.  Non-overlapping padded integer rectangles provide a simple
    atlas-valid certificate, while first- and best-fit decreasing shelves
    avoid the quadratic silhouette search on thousands of microcharts.
    """
    if gutter_px < 0 or maximum_dimension <= 0:
        raise ValueError("invalid shelf packing limits")
    widths = sorted(
        {
            int(width)
            for width in container_widths
            if 0 < int(width) <= maximum_dimension
        }
    )
    if not widths:
        raise ValueError("container-width portfolio is empty")
    source_width = int(source_document["atlas_width"])
    source_height = int(source_document["atlas_height"])
    entries = sorted(source_document["faces"], key=lambda face: int(face["face"]))
    if any(int(entry["face"]) != index for index, entry in enumerate(entries)):
        raise ValueError("UV face order must be contiguous")
    uv_faces = np.asarray([entry["uv"] for entry in entries], dtype=np.float64)
    pixel_faces = uv_faces * np.asarray(
        (source_width, source_height), dtype=np.float64
    )
    groups = _chart_face_groups(uv_faces)
    # ``gutter_px`` is the required distance between two chart geometries,
    # not a per-chart margin.  Store one trailing gutter in each shelf item;
    # adding a full gutter around the final packed extent then provides the
    # same clearance at the atlas boundary without doubling every internal
    # gap.
    boxes: list[tuple[int, int, int, int, int, np.ndarray]] = []
    for chart, group in enumerate(groups):
        points = pixel_faces[np.asarray(group, dtype=np.int32)].reshape(-1, 2)
        minimum = np.floor(points.min(axis=0)).astype(np.int64)
        maximum = np.ceil(points.max(axis=0)).astype(np.int64)
        content_width = int(maximum[0] - minimum[0])
        content_height = int(maximum[1] - minimum[1])
        boxes.append(
            (
                chart,
                content_width + gutter_px,
                content_height + gutter_px,
                content_width,
                content_height,
                minimum,
            )
        )
    padded_box_area = sum(
        width * height for _, width, height, _, _, _ in boxes
    )
    order = sorted(boxes, key=lambda box: (-box[2], -box[1], box[0]))
    best: tuple[
        tuple[int, int, int, int],
        int,
        str,
        int,
        int,
        dict[int, tuple[int, int, int, int, np.ndarray]],
    ] | None = None
    for container_width in widths:
        for mode in ("first", "best"):
            rows: list[dict[str, int]] = []
            placements: dict[
                int, tuple[int, int, int, int, np.ndarray]
            ] = {}
            total_height = 0
            used_width = 0
            feasible = True
            usable_width = container_width - gutter_px
            usable_height = maximum_dimension - gutter_px
            if usable_width <= 0 or usable_height <= 0:
                continue
            for (
                chart,
                box_width,
                box_height,
                content_width,
                content_height,
                minimum,
            ) in order:
                choices: list[tuple[tuple[int, int], int]] = []
                for row_index, row in enumerate(rows):
                    if (
                        box_height <= row["height"]
                        and row["x"] + box_width <= usable_width
                    ):
                        score = (
                            0
                            if mode == "first"
                            else usable_width - row["x"] - box_width,
                            row_index,
                        )
                        choices.append((score, row_index))
                        if mode == "first":
                            break
                if choices:
                    row_index = min(choices)[1]
                    row = rows[row_index]
                else:
                    if total_height + box_height > usable_height:
                        feasible = False
                        break
                    row = {"y": total_height, "height": box_height, "x": 0}
                    rows.append(row)
                    total_height += box_height
                placements[chart] = (
                    row["x"],
                    row["y"],
                    content_width,
                    content_height,
                    minimum,
                )
                row["x"] += box_width
                used_width = max(used_width, row["x"])
            if not feasible or used_width > usable_width:
                continue
            maximum_content_x = max(
                x + content_width
                for x, _, content_width, _, _ in placements.values()
            )
            maximum_content_y = max(
                y + content_height
                for _, y, _, content_height, _ in placements.values()
            )
            output_width = maximum_content_x + 2 * gutter_px
            output_height = maximum_content_y + 2 * gutter_px
            if (
                output_width > maximum_dimension
                or output_height > maximum_dimension
            ):
                continue
            area = output_width * output_height
            score = (
                area,
                max(output_width, output_height),
                output_width,
                0 if mode == "first" else 1,
            )
            record = (
                score,
                container_width,
                mode,
                output_width,
                output_height,
                placements,
            )
            if best is None or record[0] < best[0]:
                best = record
    if best is None:
        raise ValueError("shelf portfolio could not fit every chart")

    _, container_width, mode, output_width, output_height, placements = best
    result = copy.deepcopy(source_document)
    by_face = {int(entry["face"]): entry for entry in result["faces"]}
    output_scale = np.asarray((output_width, output_height), dtype=np.float64)
    for chart, group in enumerate(groups):
        x, y, _, _, minimum = placements[chart]
        translation = np.asarray(
            (x + gutter_px - minimum[0], y + gutter_px - minimum[1]),
            dtype=np.float64,
        )
        for face in group:
            by_face[face]["uv"] = (
                (pixel_faces[face] + translation) / output_scale
            ).tolist()
    result["atlas_width"] = output_width
    result["atlas_height"] = output_height
    result["microchart_shelf_repack"] = {
        "source_atlas_width": source_width,
        "source_atlas_height": source_height,
        "container_width": container_width,
        "placement_mode": mode,
        "padded_box_area": padded_box_area,
        "chart_count": len(groups),
        "gutter_px": gutter_px,
        "gutter_semantics": "exact_pairwise_with_full_atlas_boundary",
        "integer_translation_only": True,
        "topology_preserving": True,
        "density_preserving": True,
        "external_baseline_inputs": [],
    }
    return result
