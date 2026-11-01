"""Exact, isolated acceleration of the frozen silhouette-carving search.

The original module is never patched.  Its frontier enumerator is instantiated
with a private globals dictionary and compatible accelerated packing functions.
All tilings, widths, orders, transforms, frontier ties and certification rules
therefore remain those of the pinned original implementation.

For greedy placement, only the leftmost feasible origin in each row can win:
within one row, the resulting height is constant and resulting width is
nondecreasing in x.  Thus (area, longest side, y, x) is never improved by moving
right.  The full original correlation is retained to preserve floating-point
overlap semantics; only position selection is reduced.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
import hashlib
import inspect
from pathlib import Path
import threading
from types import FunctionType
from typing import Any

import cv2
import numpy as np

from sharedatlas import packing_aware_carving as original


VERSION = "exact-row-dominance-carving-v1"
PINNED_ORIGINAL_SHA256 = "b1bafe28ad403bda6b83d0698bb2a4fabc6504396c38306ecda992b21ef5354c"
ProgressCallback = Callable[[dict[str, Any]], None]
CarvingPacking = original.CarvingPacking
# A fresh conditional-generator process may temporarily replace the original
# public export so its late imports reach this provider.  Capture the genuine
# implementation now: reading that public name dynamically would clone this
# wrapper recursively after such process-local routing.
_ORIGINAL_FRONTIER = original.packing_aware_carve_frontier


def assert_original_implementation() -> None:
    path = Path(inspect.getsourcefile(original) or "")
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != PINNED_ORIGINAL_SHA256:
        raise RuntimeError("Frozen carving implementation changed; revalidate the isolated provider before use")


def greedy_row_minimum(
    feasible: np.ndarray, *, used_width: int, used_height: int,
    mask_width: int, mask_height: int, gutter_px: int,
    area_upper_bound: int | None = None,
) -> tuple[int, int, int, int, int, int] | None:
    """Return x,y,newW,newH,area,longest, identical to the old full sort.

    ``feasible`` already has the unchanged correlation threshold and boundary
    exclusions applied.  All-false rows must be discarded: their argmax is 0,
    which is not a feasible origin.  Nonzero row IDs are in ascending y order;
    after minimum area and longest-side filtering, the first row therefore
    supplies exactly the old final (y,x) tie break.
    """
    feasible = np.asarray(feasible)
    if feasible.ndim != 2 or feasible.dtype != np.bool_:
        raise ValueError("A two-dimensional Boolean feasible-origin map is required")
    if not feasible.shape[0] or not feasible.shape[1]:
        return None
    x_by_row = np.argmax(feasible, axis=1)
    rows = np.arange(feasible.shape[0], dtype=np.intp)
    y_values = rows[feasible[rows, x_by_row]]
    if not len(y_values):
        return None
    x_values = x_by_row[y_values]
    widths = np.maximum(used_width, x_values + mask_width + gutter_px)
    heights = np.maximum(used_height, y_values + mask_height + gutter_px)
    areas = widths.astype(np.int64) * heights.astype(np.int64)
    minimum_area = areas.min()
    if area_upper_bound is not None and minimum_area >= area_upper_bound:
        return None
    indices = np.flatnonzero(areas == minimum_area)
    longest = np.maximum(widths[indices], heights[indices])
    selected = int(indices[np.flatnonzero(longest == longest.min())[0]])
    return (int(x_values[selected]), int(y_values[selected]), int(widths[selected]),
            int(heights[selected]), int(areas[selected]), int(max(widths[selected], heights[selected])))


def _pack_order(
    masks: list[np.ndarray], order: list[int], container_width: int,
    container_height: int, gutter_px: int, allow_quarter_turns: bool,
    area_upper_bound: int | None = None, *, progress: ProgressCallback | None = None,
    progress_piece_interval: int = 32,
) -> tuple[list[tuple[int, int, int]], int, int, int] | None:
    """Original greedy placement with exact row-dominance position selection."""
    occupied = np.zeros((container_height, container_width), dtype=np.uint8)
    placements: list[tuple[int, int, int] | None] = [None] * len(masks)
    used_width, used_height = gutter_px, gutter_px
    dilation_kernel = np.ones((2 * gutter_px + 1, 2 * gutter_px + 1), dtype=np.uint8)
    # The pinned caller uses <=2048 dimensions.  If a larger generic caller
    # could overflow int64 area arithmetic, retain the original implementation
    # rather than relying on a mathematical monotonicity invalidated by wrap.
    if container_width * container_height > np.iinfo(np.int64).max:
        return original._pack_order(masks, order, container_width, container_height,
                                    gutter_px, allow_quarter_turns, area_upper_bound)
    for piece_index, chart in enumerate(order):
        if progress is not None and piece_index % progress_piece_interval == 0:
            progress({"event": "piece_start", "piece_index": piece_index,
                      "piece_count": len(order), "chart": int(chart)})
        blocked = cv2.dilate(occupied, dilation_kernel)
        orientation_candidates = []
        for quarter_turns, mask in original._mask_orientations(masks[chart], allow_quarter_turns):
            mask_height, mask_width = mask.shape
            if (mask_width + 2 * gutter_px > container_width
                    or mask_height + 2 * gutter_px > container_height):
                continue
            # This is only a necessary bound, not a new packing heuristic.
            # x,y are at least g, so every admissible final box is at least
            # max(usedW,w+2g) * max(usedH,h+2g).  Strict U cannot admit any
            # orientation whose minimum box already reaches U.
            minimum_width = max(used_width, mask_width + 2 * gutter_px)
            minimum_height = max(used_height, mask_height + 2 * gutter_px)
            if area_upper_bound is not None and minimum_width * minimum_height >= area_upper_bound:
                continue
            # Do not crop/recompute this correlation: its floating-point
            # threshold must be identical to the frozen full-canvas call.
            overlap = cv2.matchTemplate(blocked, mask, cv2.TM_CCORR)
            feasible = overlap < .25
            feasible[:gutter_px, :] = False
            feasible[:, :gutter_px] = False
            feasible[container_height - mask_height - gutter_px + 1:, :] = False
            feasible[:, container_width - mask_width - gutter_px + 1:] = False
            selected = greedy_row_minimum(feasible, used_width=used_width, used_height=used_height,
                mask_width=mask_width, mask_height=mask_height, gutter_px=gutter_px,
                area_upper_bound=area_upper_bound)
            if selected is None:
                continue
            x, y, new_width, new_height, area, longest = selected
            orientation_candidates.append(((area, longest, quarter_turns, y, x), x, y,
                                           quarter_turns, mask, new_width, new_height))
        if not orientation_candidates:
            return None
        _, x, y, quarter_turns, mask, used_width, used_height = min(
            orientation_candidates, key=lambda candidate: candidate[0])
        mask_height, mask_width = mask.shape
        placements[chart] = x, y, quarter_turns
        occupied[y:y + mask_height, x:x + mask_width] |= mask
    if any(placement is None for placement in placements):
        return None
    return ([placement for placement in placements if placement is not None],
            used_width, used_height, int(np.count_nonzero(occupied)))


def _clone(function: Callable, replacements: dict[str, Any]) -> Callable:
    namespace = {**function.__globals__, **replacements}
    result = FunctionType(function.__code__, namespace, function.__name__,
                          function.__defaults__, function.__closure__)
    result.__kwdefaults__ = dict(function.__kwdefaults__ or {})
    result.__annotations__ = dict(function.__annotations__)
    return result


def _pack_order_beam(
    masks: list[np.ndarray], order: list[int], container_width: int,
    container_height: int, gutter_px: int, allow_quarter_turns: bool, *,
    beam_width: int, placement_branching: int, area_upper_bound: int | None = None,
) -> tuple[list[tuple[int, int, int]], int, int, int] | None:
    # Contact-sensitive beam ranking is outside this targeted optimization.
    # Retain the exact original implementation, including complete lexsort.
    return original._pack_order_beam(masks, order, container_width, container_height, gutter_px,
        allow_quarter_turns, beam_width=beam_width, placement_branching=placement_branching,
        area_upper_bound=area_upper_bound)


class _Progress:
    def __init__(self, callback: ProgressCallback | None, piece_interval: int, maximum_pieces: int | None):
        self.callback, self.piece_interval, self.maximum_pieces = callback, piece_interval, maximum_pieces
        self.lock = threading.RLock()
        self.tile: int | None = None
        self.orders: dict[tuple[int, ...], int] = {}
        self.order_count = 0
        self.widths_seen: set[tuple[int | None, int, int]] = set()
        self.completed: dict[tuple[int | None, int, int], set[int]] = {}

    def emit(self, event: dict) -> None:
        if self.callback is not None:
            with self.lock:
                self.callback(event)

    def carve(self, groups: list, normalized: np.ndarray, pixels: np.ndarray, tile: int) -> list:
        self.tile = tile
        self.emit({"event": "tile_start", "tile_size_px": tile, "source_chart_count": len(groups)})
        result = original._carve_groups(groups, normalized, pixels, tile)
        self.emit({"event": "tile_carved", "tile_size_px": tile, "piece_count": len(result)})
        if self.maximum_pieces is not None and len(result) > self.maximum_pieces:
            self.emit({"event": "tile_skipped_piece_cap", "tile_size_px": tile,
                       "piece_count": len(result), "maximum_carved_pieces": self.maximum_pieces})
        return result

    def candidate_orders(self, masks: list, maximum_orders: int) -> list:
        orders = original._candidate_orders(masks, maximum_orders)
        self.orders = {tuple(order): index for index, order in enumerate(orders)}
        self.order_count = len(orders)
        self.emit({"event": "orders_ready", "tile_size_px": self.tile,
                   "piece_count": len(masks), "order_count": len(orders)})
        return orders

    def pack(self, masks: list, order: list, width: int, height: int, gutter: int,
             rotations: bool, upper_bound: int | None = None) -> Any:
        context = {"tile_size_px": self.tile, "container_width": width,
            "container_height": height, "order_index": self.orders.get(tuple(order)),
            "order_count": self.order_count, "piece_count": len(order)}
        key = self.tile, width, height
        with self.lock:
            if key not in self.widths_seen:
                self.widths_seen.add(key)
                self.emit({"event": "width_start", **context})
        self.emit({"event": "order_start", **context})
        result = _pack_order(masks, order, width, height, gutter, rotations, upper_bound,
            progress=(lambda event: self.emit({**context, **event})) if self.callback is not None else None,
            progress_piece_interval=self.piece_interval)
        self.emit({"event": "order_done", **context, "status": "feasible" if result is not None else "infeasible"})
        with self.lock:
            completed = self.completed.setdefault(key, set())
            completed.add(int(context["order_index"]))
            if len(completed) == self.order_count:
                self.emit({"event": "width_done", **context, "completed_orders": len(completed)})
        return result


def packing_aware_carve_frontier(
    source_document: dict[str, Any], *, maximum_texels: int, maximum_dimension: int,
    gutter_px: int, tile_sizes_px: Iterable[int], container_widths: Iterable[int],
    maximum_orders: int = 20, allow_quarter_turns: bool = True, packing_workers: int = 1,
    stop_after_first_feasible: bool = False, maximum_carved_pieces: int | None = None,
    placement_beam_width: int = 1, placement_branching: int = 2, maximum_candidates: int = 1,
    progress: ProgressCallback | None = None, progress_piece_interval: int = 32,
) -> list[CarvingPacking]:
    """Drop-in original frontier, with optional serialized progress events.

    No callback means no piece-event allocation or callback locking in the
    greedy inner loop. Beam states call the unchanged original implementation;
    their order-level events currently describe the preceding greedy proposal.
    """
    assert_original_implementation()
    if progress_piece_interval <= 0:
        raise ValueError("Progress piece interval must be positive")
    reporter = _Progress(progress, int(progress_piece_interval), maximum_carved_pieces)
    frontier = _clone(_ORIGINAL_FRONTIER, {
        "_pack_order": reporter.pack, "_pack_order_beam": _pack_order_beam,
        "_carve_groups": reporter.carve, "_candidate_orders": reporter.candidate_orders})
    reporter.emit({"event": "frontier_start", "source_width": int(source_document["atlas_width"]),
        "source_height": int(source_document["atlas_height"]), "source_face_count": len(source_document["faces"]),
        "acceleration_version": VERSION})
    result = frontier(source_document, maximum_texels=maximum_texels, maximum_dimension=maximum_dimension,
        gutter_px=gutter_px, tile_sizes_px=tile_sizes_px, container_widths=container_widths,
        maximum_orders=maximum_orders, allow_quarter_turns=allow_quarter_turns, packing_workers=packing_workers,
        stop_after_first_feasible=stop_after_first_feasible, maximum_carved_pieces=maximum_carved_pieces,
        placement_beam_width=placement_beam_width, placement_branching=placement_branching,
        maximum_candidates=maximum_candidates)
    reporter.emit({"event": "frontier_done", "candidate_count": len(result)})
    return result


def packing_aware_carve(source_document: dict[str, Any], **options: Any) -> CarvingPacking | None:
    """Return the first certified-candidate proposal, mirroring the old helper."""
    candidates = packing_aware_carve_frontier(source_document, **options)
    return candidates[0] if candidates else None
