"""Packing-aware UV carving with rigid per-piece repacking.

Oversized concave charts are partitioned along existing triangle boundaries on
a deterministic pixel grid.  Each piece is translated and optionally rotated
by an integer quarter turn; parameterization, texel density, winding, and the
sampling lattice are preserved.  The caller must run the independent C++ geometry/raster validator on
the exported document before admitting it to a paper result.
"""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Iterable

import cv2
import numpy as np


@dataclass(frozen=True)
class CarvingPacking:
    document: dict[str, Any]
    output_texels: int
    occupancy_proxy: float
    source_chart_count: int
    carved_chart_count: int
    introduced_cut_edge_count: int
    quarter_turned_piece_count: int
    tile_size_px: int
    order_index: int


def attach_inferred_texture_retiling(
    source_document: dict[str, Any], packed_document: dict[str, Any]
) -> dict[str, Any]:
    """Attach exact rigid source-to-packed lineage to an existing carving.

    This also upgrades carving artifacts produced before lineage was embedded.
    Face IDs and declared piece IDs must match, and each fitted transform must
    be one of the four positive-determinant integer quarter turns.
    """
    source_faces = sorted(
        source_document["faces"], key=lambda face: int(face["face"])
    )
    packed_faces = sorted(
        packed_document["faces"], key=lambda face: int(face["face"])
    )
    if len(source_faces) != len(packed_faces) or any(
        int(source["face"]) != int(packed["face"])
        for source, packed in zip(source_faces, packed_faces)
    ):
        raise ValueError("source and packed carving face IDs do not match")
    source_width = int(source_document["atlas_width"])
    source_height = int(source_document["atlas_height"])
    packed_width = int(packed_document["atlas_width"])
    packed_height = int(packed_document["atlas_height"])
    source_uv = np.asarray(
        [face["uv"] for face in source_faces], dtype=np.float64
    )
    packed_uv = np.asarray(
        [face["uv"] for face in packed_faces], dtype=np.float64
    )
    face_piece = np.asarray(
        [int(face["chart"]) for face in packed_faces], dtype=np.int32
    )
    proper_quarter_turns = (
        np.asarray(((1.0, 0.0), (0.0, 1.0))),
        np.asarray(((0.0, -1.0), (1.0, 0.0))),
        np.asarray(((-1.0, 0.0), (0.0, -1.0))),
        np.asarray(((0.0, 1.0), (-1.0, 0.0))),
    )
    pieces = []
    for piece in sorted(int(value) for value in np.unique(face_piece)):
        indices = np.flatnonzero(face_piece == piece)
        source_points = (
            source_uv[indices] * np.asarray((source_width, source_height))
        ).reshape(-1, 2)
        packed_points = (
            packed_uv[indices] * np.asarray((packed_width, packed_height))
        ).reshape(-1, 2)
        system = np.column_stack(
            (source_points, np.ones(len(source_points), dtype=np.float64))
        )
        fitted = np.linalg.lstsq(system, packed_points, rcond=None)[0]
        linear = fitted[:2]
        nearest = min(
            proper_quarter_turns,
            key=lambda candidate: float(np.max(np.abs(linear - candidate))),
        )
        offset = np.mean(packed_points - source_points @ nearest, axis=0)
        residual = float(
            np.max(
                np.abs(source_points @ nearest + offset - packed_points)
            )
        )
        if residual > 1e-6:
            raise ValueError(
                f"piece {piece} is not an exact rigid quarter-turn retiling"
            )
        pieces.append(
            {
                "piece": piece,
                "target_from_source_linear": nearest.tolist(),
                "target_from_source_offset_px": offset.tolist(),
                "fit_max_residual_px": residual,
            }
        )
    upgraded = copy.deepcopy(packed_document)
    upgraded["texture_retiling"] = {
        "source_atlas_width": source_width,
        "source_atlas_height": source_height,
        "source_uv_faces": source_uv.tolist(),
        "source_representation": "RGB8 texels",
        "gutter_policy": (
            "copy source-atlas texels through each rigid piece transform"
        ),
        "pieces": pieces,
        "lineage_inferred_from_face_correspondence": True,
    }
    if "stored_texture" in source_document:
        upgraded.pop("stored_texture", None)
        upgraded["texture_retiling"]["source_stored_texture"] = copy.deepcopy(source_document["stored_texture"])
        upgraded["texture_retiling"]["source_face_ids"] = [int(face["face"]) for face in source_faces]
    return upgraded


def _vertex_key(vertex: Iterable[float]) -> tuple[float, float]:
    return tuple(round(float(value), 9) for value in vertex)  # type: ignore[return-value]


def _chart_face_groups(faces: np.ndarray) -> list[list[int]]:
    edge_faces: dict[
        tuple[tuple[float, float], tuple[float, float]], list[int]
    ] = defaultdict(list)
    for face_index, triangle in enumerate(faces):
        for corner in range(3):
            edge = tuple(
                sorted(
                    (
                        _vertex_key(triangle[corner]),
                        _vertex_key(triangle[(corner + 1) % 3]),
                    )
                )
            )
            edge_faces[edge].append(face_index)
    neighbors: dict[int, set[int]] = defaultdict(set)
    for incident in edge_faces.values():
        if len(incident) < 2:
            continue
        # Canonically reused surface instances contribute more than two
        # coincident face corners to the same UV edge.  They must remain one
        # synchronized texture chart.  Connecting every incident face through
        # one deterministic anchor recovers that quotient-chart adjacency in
        # linear space; the former ``len == 2`` rule split reused charts into
        # thousands of isolated triangles.
        anchor = incident[0]
        for neighbor in incident[1:]:
            neighbors[anchor].add(neighbor)
            neighbors[neighbor].add(anchor)
    chart_ids = np.full(len(faces), -1, dtype=np.int32)
    groups: list[list[int]] = []
    for seed in range(len(faces)):
        if chart_ids[seed] >= 0:
            continue
        chart = len(groups)
        chart_ids[seed] = chart
        queue = deque([seed])
        group: list[int] = []
        while queue:
            face = queue.popleft()
            group.append(face)
            for neighbor in neighbors[face]:
                if chart_ids[neighbor] < 0:
                    chart_ids[neighbor] = chart
                    queue.append(neighbor)
        groups.append(group)
    return groups


def _carve_groups(
    groups: list[list[int]],
    normalized_faces: np.ndarray,
    pixel_faces: np.ndarray,
    tile_size_px: int,
) -> list[list[int]]:
    def connected_components(face_indices: list[int]) -> list[list[int]]:
        edge_faces: dict[
            tuple[tuple[float, float], tuple[float, float]], list[int]
        ] = defaultdict(list)
        for face in face_indices:
            triangle = normalized_faces[face]
            for corner in range(3):
                edge = tuple(
                    sorted(
                        (
                            _vertex_key(triangle[corner]),
                            _vertex_key(triangle[(corner + 1) % 3]),
                        )
                    )
                )
                edge_faces[edge].append(face)
        neighbors: dict[int, set[int]] = defaultdict(set)
        for incident in edge_faces.values():
            if len(incident) == 2:
                left, right = incident
                neighbors[left].add(right)
                neighbors[right].add(left)
        components: list[list[int]] = []
        unseen = set(face_indices)
        while unseen:
            seed = min(unseen)
            unseen.remove(seed)
            queue = deque([seed])
            component: list[int] = []
            while queue:
                face = queue.popleft()
                component.append(face)
                for neighbor in sorted(neighbors[face]):
                    if neighbor in unseen:
                        unseen.remove(neighbor)
                        queue.append(neighbor)
            components.append(sorted(component))
        return components

    carved: list[list[int]] = []
    for group in groups:
        buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
        for face in group:
            center = pixel_faces[face].mean(axis=0)
            bucket = (
                int(math.floor(float(center[0]) / tile_size_px)),
                int(math.floor(float(center[1]) / tile_size_px)),
            )
            buckets[bucket].append(face)
        for key in sorted(buckets):
            carved.extend(connected_components(buckets[key]))
    return carved


def _introduced_cut_edge_count(
    faces: np.ndarray, face_piece: np.ndarray
) -> int:
    edge_faces: dict[
        tuple[tuple[float, float], tuple[float, float]], list[int]
    ] = defaultdict(list)
    for face_index, triangle in enumerate(faces):
        for corner in range(3):
            edge = tuple(
                sorted(
                    (
                        _vertex_key(triangle[corner]),
                        _vertex_key(triangle[(corner + 1) % 3]),
                    )
                )
            )
            edge_faces[edge].append(face_index)
    return sum(
        1
        for incident in edge_faces.values()
        if len(incident) == 2
        and face_piece[incident[0]] != face_piece[incident[1]]
    )


def _raster_mask(triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    minimum = np.floor(
        triangles.reshape(-1, 2).min(axis=0) - 0.5
    ).astype(np.int32)
    maximum = np.ceil(
        triangles.reshape(-1, 2).max(axis=0) + 0.5
    ).astype(np.int32)
    span = np.maximum(1, maximum - minimum + 1)
    covered = np.zeros((int(span[1]), int(span[0])), dtype=np.uint8)
    for triangle in triangles:
        fixed = np.rint((triangle - minimum - 0.5) * 256.0).astype(
            np.int32
        )
        cv2.fillConvexPoly(
            covered, fixed, 1, lineType=cv2.LINE_8, shift=8
        )
    rows, columns = np.nonzero(covered)
    if len(columns) == 0:
        raise ValueError("carved chart has no covered pixel centers")
    crop_min = np.asarray(
        (int(columns.min()), int(rows.min())), dtype=np.int32
    )
    crop_max = np.asarray(
        (int(columns.max()) + 1, int(rows.max()) + 1), dtype=np.int32
    )
    return (
        covered[
            crop_min[1] : crop_max[1], crop_min[0] : crop_max[0]
        ].astype(bool),
        minimum + crop_min,
    )


def _candidate_orders(
    masks: list[np.ndarray], maximum_orders: int
) -> list[list[int]]:
    identity = list(range(len(masks)))
    orders: list[list[int]] = []

    def add(order: list[int]) -> None:
        if order not in orders and len(orders) < maximum_orders:
            orders.append(order)

    add(sorted(identity, key=lambda chart: (-int(masks[chart].sum()), chart)))
    add(sorted(identity, key=lambda chart: (-max(masks[chart].shape), chart)))
    add(sorted(identity, key=lambda chart: (-masks[chart].shape[0], chart)))
    add(sorted(identity, key=lambda chart: (-masks[chart].shape[1], chart)))
    add(identity)
    seeds = list(orders)
    for seed in seeds:
        for distance in range(1, len(seed)):
            for first in range(len(seed) - distance):
                order = list(seed)
                second = first + distance
                order[first], order[second] = order[second], order[first]
                add(order)
                if len(orders) >= maximum_orders:
                    return orders
    return orders


def _mask_orientations(
    mask: np.ndarray, allow_quarter_turns: bool
) -> list[tuple[int, np.ndarray]]:
    """Enumerate distinct silhouettes, including asymmetric square masks.

    Bounding-box dimensions alone cannot identify rotational symmetry: even
    a square mask can expose a different cavity after every quarter turn.
    Keep the lowest turn count when the actual raster masks are identical.
    """

    orientations: list[tuple[int, np.ndarray]] = []
    for turns in range(4 if allow_quarter_turns else 1):
        rotated = np.ascontiguousarray(np.rot90(mask, k=turns), dtype=np.uint8)
        if not any(np.array_equal(rotated, previous) for _, previous in orientations):
            orientations.append((turns, rotated))
    return orientations


def _quarter_turn_transform(
    mask_shape: tuple[int, int], quarter_turns: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the row-vector pixel transform paired with ``np.rot90``.

    Coordinates describe continuous texel positions, so the offset is the
    full width/height, not width/height minus one.  This maps texel centers
    exactly onto texel centers.  Legacy boolean placements remain turns 0/1.
    """

    height, width = mask_shape
    turns = int(quarter_turns) % 4
    transforms = (
        (((1.0, 0.0), (0.0, 1.0)), (0.0, 0.0)),
        (((0.0, -1.0), (1.0, 0.0)), (0.0, float(width))),
        (((-1.0, 0.0), (0.0, -1.0)), (float(width), float(height))),
        (((0.0, 1.0), (-1.0, 0.0)), (float(height), 0.0)),
    )
    linear, offset = transforms[turns]
    return np.asarray(linear, dtype=np.float64), np.asarray(offset, dtype=np.float64)


def _pack_order(
    masks: list[np.ndarray],
    order: list[int],
    container_width: int,
    container_height: int,
    gutter_px: int,
    allow_quarter_turns: bool,
    area_upper_bound: int | None = None,
) -> tuple[list[tuple[int, int, int]], int, int, int] | None:
    occupied = np.zeros(
        (container_height, container_width), dtype=np.uint8
    )
    placements: list[tuple[int, int, int] | None] = [None] * len(masks)
    used_width = gutter_px
    used_height = gutter_px
    dilation_kernel = np.ones(
        (2 * gutter_px + 1, 2 * gutter_px + 1), dtype=np.uint8
    )
    for chart in order:
        blocked = cv2.dilate(occupied, dilation_kernel)
        orientation_candidates: list[
            tuple[
                tuple[int, int, int, int, int],
                int,
                int,
                int,
                np.ndarray,
                int,
                int,
            ]
        ] = []
        for quarter_turns, mask in _mask_orientations(masks[chart], allow_quarter_turns):
            mask_height, mask_width = mask.shape
            if (
                mask_width + 2 * gutter_px > container_width
                or mask_height + 2 * gutter_px > container_height
            ):
                continue
            overlap = cv2.matchTemplate(blocked, mask, cv2.TM_CCORR)
            feasible = overlap < 0.25
            feasible[:gutter_px, :] = False
            feasible[:, :gutter_px] = False
            feasible[
                container_height - mask_height - gutter_px + 1 :, :
            ] = False
            feasible[
                :, container_width - mask_width - gutter_px + 1 :
            ] = False
            y_values, x_values = np.nonzero(feasible)
            if len(x_values) == 0:
                continue
            new_widths = np.maximum(
                used_width, x_values + mask_width + gutter_px
            )
            new_heights = np.maximum(
                used_height, y_values + mask_height + gutter_px
            )
            areas = new_widths.astype(np.int64) * new_heights.astype(np.int64)
            longest = np.maximum(new_widths, new_heights)
            indices = np.arange(len(areas))
            if area_upper_bound is not None:
                indices = indices[areas < area_upper_bound]
            if len(indices) == 0:
                continue
            selected = int(
                indices[
                    np.lexsort(
                        (
                            x_values[indices],
                            y_values[indices],
                            longest[indices],
                            areas[indices],
                        )
                    )[0]
                ]
            )
            x = int(x_values[selected])
            y = int(y_values[selected])
            orientation_candidates.append(
                (
                    (
                        int(areas[selected]),
                        int(longest[selected]),
                        quarter_turns,
                        y,
                        x,
                    ),
                    x,
                    y,
                    quarter_turns,
                    mask,
                    int(new_widths[selected]),
                    int(new_heights[selected]),
                )
            )
        if not orientation_candidates:
            return None
        (
            _,
            x,
            y,
            quarter_turns,
            mask,
            used_width,
            used_height,
        ) = min(orientation_candidates, key=lambda candidate: candidate[0])
        mask_height, mask_width = mask.shape
        placements[chart] = (x, y, quarter_turns)
        occupied[y : y + mask_height, x : x + mask_width] |= mask
    if any(placement is None for placement in placements):
        return None
    return (
        [placement for placement in placements if placement is not None],
        used_width,
        used_height,
        int(np.count_nonzero(occupied)),
    )


def _pack_order_beam(
    masks: list[np.ndarray],
    order: list[int],
    container_width: int,
    container_height: int,
    gutter_px: int,
    allow_quarter_turns: bool,
    *,
    beam_width: int,
    placement_branching: int,
    area_upper_bound: int | None = None,
) -> tuple[list[tuple[int, int, int]], int, int, int] | None:
    """Pack one order while retaining deterministic cavity alternatives.

    The greedy packer keeps only the locally smallest bounding rectangle.  That
    can permanently close a useful cavity.  This bounded beam keeps a few
    equally compact alternatives and favors placements with more silhouette
    contact at exactly one pixel beyond the required gutter.
    """

    if beam_width <= 0 or placement_branching <= 0:
        raise ValueError("beam width and placement branching must be positive")
    dilation_kernel = np.ones(
        (2 * gutter_px + 1, 2 * gutter_px + 1), dtype=np.uint8
    )
    near_kernel = np.ones(
        (2 * (gutter_px + 1) + 1, 2 * (gutter_px + 1) + 1),
        dtype=np.uint8,
    )
    # occupied, placements, used width, used height, accumulated contact
    states: list[
        tuple[
            np.ndarray,
            list[tuple[int, int, int] | None],
            int,
            int,
            int,
        ]
    ] = [
        (
            np.zeros((container_height, container_width), dtype=np.uint8),
            [None] * len(masks),
            gutter_px,
            gutter_px,
            0,
        )
    ]
    for chart in order:
        expanded: list[
            tuple[
                tuple[int, int, int, int, int, int, int],
                np.ndarray,
                list[tuple[int, int, int] | None],
                int,
                int,
                int,
            ]
        ] = []
        for occupied, placements, used_width, used_height, contact_total in states:
            blocked = cv2.dilate(occupied, dilation_kernel)
            near = cv2.dilate(occupied, near_kernel)
            options: list[
                tuple[
                    tuple[int, int, int, int, int, int],
                    int,
                    int,
                    int,
                    np.ndarray,
                    int,
                    int,
                    int,
                ]
            ] = []
            for quarter_turns, mask in _mask_orientations(masks[chart], allow_quarter_turns):
                mask_height, mask_width = mask.shape
                if (
                    mask_width + 2 * gutter_px > container_width
                    or mask_height + 2 * gutter_px > container_height
                ):
                    continue
                overlap = cv2.matchTemplate(blocked, mask, cv2.TM_CCORR)
                feasible = overlap < 0.25
                feasible[:gutter_px, :] = False
                feasible[:, :gutter_px] = False
                feasible[
                    container_height - mask_height - gutter_px + 1 :, :
                ] = False
                feasible[
                    :, container_width - mask_width - gutter_px + 1 :
                ] = False
                y_values, x_values = np.nonzero(feasible)
                if len(x_values) == 0:
                    continue
                new_widths = np.maximum(
                    used_width, x_values + mask_width + gutter_px
                )
                new_heights = np.maximum(
                    used_height, y_values + mask_height + gutter_px
                )
                areas = new_widths.astype(np.int64) * new_heights.astype(np.int64)
                indices = np.arange(len(areas))
                if area_upper_bound is not None:
                    indices = indices[areas < area_upper_bound]
                if len(indices) == 0:
                    continue
                longest = np.maximum(new_widths, new_heights)
                contact_map = cv2.matchTemplate(near, mask, cv2.TM_CCORR)
                contacts = np.rint(contact_map[y_values, x_values]).astype(np.int64)
                ranked = indices[
                    np.lexsort(
                        (
                            x_values[indices],
                            y_values[indices],
                            np.full(len(indices), quarter_turns),
                            -contacts[indices],
                            longest[indices],
                            areas[indices],
                        )
                    )
                ]
                for selected in ranked[:placement_branching]:
                    x = int(x_values[selected])
                    y = int(y_values[selected])
                    contact = int(contacts[selected])
                    options.append(
                        (
                            (
                                int(areas[selected]),
                                int(longest[selected]),
                                -contact,
                                quarter_turns,
                                y,
                                x,
                            ),
                            x,
                            y,
                            quarter_turns,
                            mask,
                            int(new_widths[selected]),
                            int(new_heights[selected]),
                            contact,
                        )
                    )
            for (
                option_score,
                x,
                y,
                quarter_turns,
                mask,
                new_width,
                new_height,
                contact,
            ) in sorted(options, key=lambda item: item[0])[:placement_branching]:
                next_occupied = occupied.copy()
                mask_height, mask_width = mask.shape
                next_occupied[y : y + mask_height, x : x + mask_width] |= mask
                next_placements = list(placements)
                next_placements[chart] = (x, y, quarter_turns)
                next_contact = contact_total + contact
                state_score = (
                    new_width * new_height,
                    max(new_width, new_height),
                    -next_contact,
                    new_height,
                    new_width,
                    y,
                    x,
                )
                expanded.append(
                    (
                        state_score,
                        next_occupied,
                        next_placements,
                        new_width,
                        new_height,
                        next_contact,
                    )
                )
        if not expanded:
            return None
        expanded.sort(key=lambda item: item[0])
        states = [
            (occupied, placements, width, height, contact)
            for _, occupied, placements, width, height, contact in expanded[:beam_width]
        ]

    occupied, placements, used_width, used_height, _ = min(
        states,
        key=lambda state: (
            state[2] * state[3],
            max(state[2], state[3]),
            -state[4],
            state[3],
            state[2],
        ),
    )
    if any(placement is None for placement in placements):
        return None
    return (
        [placement for placement in placements if placement is not None],
        used_width,
        used_height,
        int(np.count_nonzero(occupied)),
    )


def _carving_layout_signature(
    groups: list[list[int]],
    transforms: list[tuple[np.ndarray, np.ndarray]],
    output_width: int,
    output_height: int,
) -> bytes:
    """Identify geometry/partition, independently of tile and search order.

    Identical placements reached through different tilings or chart orders
    must not fill the validation frontier with repeated copies.  Piece labels
    are immaterial; face membership and exact rigid pixel maps are not.
    """

    digest = hashlib.sha256()
    digest.update(np.asarray((output_width, output_height), dtype="<i8").tobytes())
    for piece in sorted(range(len(groups)), key=lambda index: tuple(groups[index])):
        group = groups[piece]
        linear, offset = transforms[piece]
        digest.update(np.asarray((len(group), *group), dtype="<i8").tobytes())
        digest.update(np.asarray(linear, dtype="<f8").tobytes())
        digest.update(np.asarray(offset, dtype="<f8").tobytes())
    return digest.digest()


def _carving_candidate_score(candidate: CarvingPacking) -> tuple[int, float, int, int, int]:
    return (
        candidate.output_texels,
        -candidate.occupancy_proxy,
        candidate.carved_chart_count,
        candidate.tile_size_px,
        candidate.order_index,
    )


def packing_aware_carve_frontier(
    source_document: dict[str, Any],
    *,
    maximum_texels: int,
    maximum_dimension: int,
    gutter_px: int,
    tile_sizes_px: Iterable[int],
    container_widths: Iterable[int],
    maximum_orders: int = 20,
    allow_quarter_turns: bool = True,
    packing_workers: int = 1,
    stop_after_first_feasible: bool = False,
    maximum_carved_pieces: int | None = None,
    placement_beam_width: int = 1,
    placement_branching: int = 2,
    maximum_candidates: int = 1,
) -> list[CarvingPacking]:
    """Return the smallest distinct provisional layouts for validation.

    OpenCV masks are used for search speed, so each returned candidate still
    requires the independent C++ top-left raster and geometric validator.
    Keeping alternatives avoids discarding an entire search when its smallest
    raster proxy fails that certification.  The incumbent area bound becomes
    active only after the frontier is full, and retains same-area alternatives.
    """
    if (
        maximum_texels <= 0
        or maximum_dimension <= 0
        or gutter_px < 0
        or packing_workers <= 0
        or (maximum_carved_pieces is not None and maximum_carved_pieces <= 0)
        or placement_beam_width <= 0
        or placement_branching <= 0
        or maximum_candidates <= 0
    ):
        raise ValueError("invalid packing-aware carving limits")
    faces_by_id = sorted(
        source_document["faces"], key=lambda face: int(face["face"])
    )
    normalized = np.asarray(
        [face["uv"] for face in faces_by_id], dtype=np.float64
    )
    source_width = int(source_document["atlas_width"])
    source_height = int(source_document["atlas_height"])
    pixel_faces = normalized.copy()
    pixel_faces[:, :, 0] *= source_width
    pixel_faces[:, :, 1] *= source_height
    source_groups = _chart_face_groups(normalized)
    frontier: dict[bytes, CarvingPacking] = {}

    for tile_size_px in dict.fromkeys(int(value) for value in tile_sizes_px):
        if tile_size_px <= 0:
            continue
        groups = _carve_groups(
            source_groups, normalized, pixel_faces, tile_size_px
        )
        # Centroid-tile partitioning can fragment a highly disconnected or
        # thin chart into almost one piece per triangle.  Such a candidate is
        # neither a coherent atlas topology nor a useful packing search.  The
        # optional cap is checked before mask rasterization, so standalone
        # searches can reject pathological seam counts without weakening the
        # exact legacy frontier used by previously frozen experiments.
        if maximum_carved_pieces is not None and len(groups) > maximum_carved_pieces:
            continue
        masks: list[np.ndarray] = []
        origins: list[np.ndarray] = []
        for group in groups:
            mask, origin = _raster_mask(pixel_faces[np.asarray(group)])
            masks.append(mask)
            origins.append(origin)
        orders = _candidate_orders(masks, maximum_orders)
        for container_width in dict.fromkeys(
            int(value) for value in container_widths
        ):
            if container_width <= 0 or container_width > maximum_dimension:
                continue
            container_height = min(
                maximum_dimension, maximum_texels // container_width
            )
            if container_height <= 0:
                continue
            area_upper_bound = (
                max(candidate.output_texels for candidate in frontier.values()) + 1
                if len(frontier) >= maximum_candidates
                else maximum_texels + 1
            )

            def pack_indexed(
                indexed_order: tuple[int, list[int]],
            ) -> tuple[
                int,
                tuple[list[tuple[int, int, int]], int, int, int] | None,
            ]:
                order_index, order = indexed_order
                greedy = _pack_order(
                    masks,
                    order,
                    container_width,
                    container_height,
                    gutter_px,
                    allow_quarter_turns,
                    area_upper_bound,
                )
                if placement_beam_width <= 1:
                    return order_index, greedy
                beam = _pack_order_beam(
                    masks,
                    order,
                    container_width,
                    container_height,
                    gutter_px,
                    allow_quarter_turns,
                    beam_width=placement_beam_width,
                    placement_branching=placement_branching,
                    area_upper_bound=area_upper_bound,
                )
                feasible = [packed for packed in (greedy, beam) if packed is not None]
                return (
                    order_index,
                    min(
                        feasible,
                        key=lambda packed: (
                            packed[1] * packed[2],
                            max(packed[1], packed[2]),
                            packed[2],
                            packed[1],
                        ),
                    )
                    if feasible
                    else None,
                )

            indexed_orders = list(enumerate(orders))
            if packing_workers > 1 and not stop_after_first_feasible:
                with ThreadPoolExecutor(max_workers=packing_workers) as executor:
                    packed_orders = list(executor.map(pack_indexed, indexed_orders))
            else:
                packed_orders = map(pack_indexed, indexed_orders)
            for order_index, packed in packed_orders:
                if packed is None:
                    continue
                placements, output_width, output_height, covered = packed
                output_texels = output_width * output_height
                if output_texels > maximum_texels:
                    continue
                face_piece = np.empty(len(normalized), dtype=np.int32)
                for piece, group in enumerate(groups):
                    face_piece[np.asarray(group)] = piece
                transformed = copy.deepcopy(source_document)
                transformed_faces = sorted(
                    transformed["faces"],
                    key=lambda face: int(face["face"]),
                )
                piece_transforms: list[tuple[np.ndarray, np.ndarray]] = []
                for piece, (placement_x, placement_y, turns) in enumerate(placements):
                    linear, local_offset = _quarter_turn_transform(masks[piece].shape, turns)
                    offset = (
                        np.asarray((placement_x, placement_y), dtype=np.float64)
                        + local_offset
                        - origins[piece] @ linear
                    )
                    piece_transforms.append((linear, offset))
                for face_index, face in enumerate(transformed_faces):
                    piece = int(face_piece[face_index])
                    linear, offset = piece_transforms[piece]
                    target = pixel_faces[face_index] @ linear + offset
                    face["uv"] = [
                        [
                            float(point[0] / output_width),
                            float(point[1] / output_height),
                        ]
                        for point in target
                    ]
                    face["chart"] = piece
                transformed["faces"] = transformed_faces
                transformed["atlas_width"] = output_width
                transformed["atlas_height"] = output_height
                introduced = _introduced_cut_edge_count(
                    normalized, face_piece
                )
                quarter_turned_piece_count = sum(
                    int(int(placement[2]) % 4 != 0) for placement in placements
                )
                transformed["packing_aware_carving"] = {
                    "source_atlas_width": source_width,
                    "source_atlas_height": source_height,
                    "source_chart_count": len(source_groups),
                    "carved_chart_count": len(groups),
                    "introduced_piece_count": len(groups)
                    - len(source_groups),
                    "introduced_cut_edge_count": introduced,
                    "allow_quarter_turns": allow_quarter_turns,
                    "quarter_turned_piece_count": quarter_turned_piece_count,
                    "rotation_piece_counts": {
                        str(90 * turns): sum(
                            int(int(placement[2]) % 4 == turns)
                            for placement in placements
                        )
                        for turns in range(4)
                    },
                    "tile_size_px": tile_size_px,
                    "order_index": order_index,
                    "packing_workers": packing_workers,
                    "placement_beam_width": placement_beam_width,
                    "placement_branching": placement_branching,
                    "rigid_translation_only": quarter_turned_piece_count == 0,
                    "rigid_quarter_turn_or_translation_only": True,
                    "density_preserved": True,
                    "orientation_preserved": True,
                    "integer_sampling_phase_preserved": True,
                    "independent_validation_required": True,
                }
                # Texture carving is a retiling operation, not a fresh bake.
                # Keep the exact source sampling lattice and the per-piece
                # rigid transforms in the artifact so the texture constructor
                # can copy the source RGB8 texels (including seam-continuation
                # gutters) into the packed layout.  This prevents a new cut
                # from changing finite-resolution filtering at the surface.
                transformed["texture_retiling"] = {
                    "source_atlas_width": source_width,
                    "source_atlas_height": source_height,
                    "source_uv_faces": normalized.tolist(),
                    "source_representation": "RGB8 texels",
                    "gutter_policy": (
                        "copy source-atlas texels through each rigid piece "
                        "transform"
                    ),
                    "pieces": [
                        {
                            "piece": piece,
                            "source_origin_px": origins[piece].tolist(),
                            "source_mask_shape_px": list(masks[piece].shape),
                            "placement_px": [
                                int(placements[piece][0]),
                                int(placements[piece][1]),
                            ],
                            "rotation_quarter_turns": int(placements[piece][2]) % 4,
                            # Legacy flag reports that the piece is rotated.
                            # The explicit matrix below is authoritative for
                            # all four orientations, including 180/270 deg.
                            "quarter_turned": bool(placements[piece][2]),
                            "target_from_source_linear": piece_transforms[piece][0].tolist(),
                            "target_from_source_offset_px": piece_transforms[piece][1].tolist(),
                        }
                        for piece in range(len(groups))
                    ],
                }
                if "stored_texture" in source_document:
                    transformed.pop("stored_texture", None)
                    transformed["texture_retiling"]["source_stored_texture"] = copy.deepcopy(source_document["stored_texture"])
                    transformed["texture_retiling"]["source_face_ids"] = [int(face["face"]) for face in faces_by_id]
                candidate = CarvingPacking(
                    document=transformed,
                    output_texels=output_texels,
                    occupancy_proxy=covered / output_texels,
                    source_chart_count=len(source_groups),
                    carved_chart_count=len(groups),
                    introduced_cut_edge_count=introduced,
                    quarter_turned_piece_count=quarter_turned_piece_count,
                    tile_size_px=tile_size_px,
                    order_index=order_index,
                )
                if stop_after_first_feasible:
                    return [candidate]
                signature = _carving_layout_signature(
                    groups, piece_transforms, output_width, output_height
                )
                incumbent = frontier.get(signature)
                if incumbent is None or _carving_candidate_score(candidate) < _carving_candidate_score(incumbent):
                    frontier[signature] = candidate
                    if len(frontier) > maximum_candidates:
                        worst = max(
                            frontier,
                            key=lambda key: _carving_candidate_score(frontier[key]),
                        )
                        del frontier[worst]
    return sorted(frontier.values(), key=_carving_candidate_score)


def packing_aware_carve(
    source_document: dict[str, Any],
    *,
    maximum_texels: int,
    maximum_dimension: int,
    gutter_px: int,
    tile_sizes_px: Iterable[int],
    container_widths: Iterable[int],
    maximum_orders: int = 20,
    allow_quarter_turns: bool = True,
    packing_workers: int = 1,
    stop_after_first_feasible: bool = False,
    maximum_carved_pieces: int | None = None,
    placement_beam_width: int = 1,
    placement_branching: int = 2,
) -> CarvingPacking | None:
    """Backward-compatible single-candidate entry point.

    Call :func:`packing_aware_carve_frontier` when the caller can certify
    multiple alternatives after a provisional candidate fails validation.
    """

    candidates = packing_aware_carve_frontier(
        source_document,
        maximum_texels=maximum_texels,
        maximum_dimension=maximum_dimension,
        gutter_px=gutter_px,
        tile_sizes_px=tile_sizes_px,
        container_widths=container_widths,
        maximum_orders=maximum_orders,
        allow_quarter_turns=allow_quarter_turns,
        packing_workers=packing_workers,
        stop_after_first_feasible=stop_after_first_feasible,
        maximum_carved_pieces=maximum_carved_pieces,
        placement_beam_width=placement_beam_width,
        placement_branching=placement_branching,
        maximum_candidates=1,
    )
    return candidates[0] if candidates else None
