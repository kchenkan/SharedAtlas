"""Post-stop differential checks using existing uncarved corpus sources only.

This is validation, not a new atlas experiment or a paper runtime measurement.
Run only in the root-coordinated clean CPU window, before the new cohort starts.
Archive mode checks the complete accelerated frontier against legacy artifacts;
prefix mode compares old/new greedy placements on predeclared real-mask subsets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from sharedatlas import packing_aware_carving as old
from sharedatlas import packing_aware_carving_accelerated as fast
from sharedatlas.paper_surface_metrics import bake_layout_texture
from sharedatlas.stored_texture import geometry_sha256


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def widths(document: dict, covered: int) -> list[int]:
    roots = math.sqrt(covered), math.sqrt(document["atlas_width"] * document["atlas_height"])
    result = {int(document["atlas_width"]), int(document["atlas_height"])}
    result.update(max(1, math.ceil(value * ratio / 4) * 4)
                  for value in roots for ratio in (.75, 1, 1.25, 1.5, 2))
    return sorted(value for value in result if value <= 2048)


def rgb8(document: dict) -> np.ndarray:
    uv = np.asarray([face["uv"] for face in document["faces"]])
    pixels, _ = bake_layout_texture(None, uv, document["atlas_width"], document["atlas_height"], 2, document)
    return np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8)


def archived_frontier(source: Path, configuration: dict) -> dict:
    document, record = load(source / "input" / "uv.json"), load(source / "input" / "record.json")
    outcome = load(source / "packing_outcome.json")
    options = {"maximum_texels": record["texture_texels"] - 1,
        "maximum_dimension": configuration["maximum_dimension"], "gutter_px": configuration["gutter_px"],
        "container_widths": widths(document, record["unique_covered_pixels"]),
        "stop_after_first_feasible": False, **configuration["packing"]}
    started = time.perf_counter()
    candidates = fast.packing_aware_carve_frontier(document, **options)
    elapsed = time.perf_counter() - started
    if len(candidates) != outcome["candidate_count"]:
        raise ValueError("Accelerated frontier length differs from frozen legacy frontier")
    proofs = []
    for index, candidate in enumerate(candidates):
        old_path = source / f"c{index:02d}" / "uv.json"
        expected = load(old_path)
        proxy = outcome["candidates"][index]
        if candidate.document != expected:
            raise ValueError(f"Complete UV document differs from archive: {old_path}")
        if geometry_sha256(candidate.document) != geometry_sha256(expected):
            raise ValueError("Bit-exact geometry binding differs despite equal numeric document values")
        if (candidate.output_texels != proxy["texels"] or candidate.carved_chart_count != proxy["pieces"]
                or candidate.tile_size_px != proxy["tile_size"] or candidate.order_index != proxy["order_index"]):
            raise ValueError("Frontier score, piece count, tiling or order differs")
        if not np.array_equal(rgb8(candidate.document), rgb8(expected)):
            raise ValueError("Actual retiled RGB8 pixels differ")
        proofs.append({"candidate_index": index, "complete_document_equal": True, "actual_rgb8_equal": True,
            "geometry_sha256": geometry_sha256(candidate.document), "reference": str(old_path),
            "reference_sha256": digest(old_path)})
    return {"source": str(source), "source_uv_sha256": digest(source / "input" / "uv.json"),
        "outcome_sha256": digest(source / "packing_outcome.json"), "accelerated_frontier_seconds": elapsed,
        "original_frontier_reexecuted": False, "options": options, "proofs": proofs}


def occupied_bitmap(masks: list[np.ndarray], packed: tuple | None, width: int, height: int) -> np.ndarray | None:
    if packed is None:
        return None
    bitmap = np.zeros((height, width), dtype=np.uint8)
    for mask, (x, y, turns) in zip(masks, packed[0], strict=True):
        rotated = np.rot90(mask, k=turns).astype(np.uint8)
        h, w = rotated.shape
        bitmap[y:y + h, x:x + w] |= rotated
    return bitmap


def original_origin_selection(feasible: np.ndarray, used_width: int, used_height: int,
                              mask_width: int, mask_height: int, gutter: int, bound: int) -> tuple | None:
    """The pinned greedy's exact nonzero/full-lexsort selection, in isolation."""
    y, x = np.nonzero(feasible)
    widths, heights = np.maximum(used_width, x + mask_width + gutter), np.maximum(used_height, y + mask_height + gutter)
    areas = widths.astype(np.int64) * heights.astype(np.int64)
    longest = np.maximum(widths, heights)
    indices = np.arange(len(areas))
    indices = indices[areas < bound]
    if not len(indices):
        return None
    selected = int(indices[np.lexsort((x[indices], y[indices], longest[indices], areas[indices]))[0]])
    return (int(x[selected]), int(y[selected]), int(widths[selected]), int(heights[selected]),
            int(areas[selected]), int(longest[selected]))


def timed_pair(original_call, accelerated_call, *, accelerated_first: bool) -> tuple:
    results = {}
    calls = (("accelerated", accelerated_call), ("original", original_call)) if accelerated_first else (
             ("original", original_call), ("accelerated", accelerated_call))
    for name, call in calls:
        begun = time.perf_counter()
        value = call()
        results[name] = value, time.perf_counter() - begun
    return results["original"], results["accelerated"]


def prefix_positions(source: Path, configuration: dict, lengths: list[int], width_count: int) -> dict:
    document, record = load(source / "input" / "uv.json"), load(source / "input" / "record.json")
    normalized = np.asarray([face["uv"] for face in sorted(document["faces"], key=lambda face: face["face"])])
    pixels = normalized * np.asarray((document["atlas_width"], document["atlas_height"]))
    groups = old._chart_face_groups(normalized)
    source_widths = widths(document, record["unique_covered_pixels"])
    sampled = sorted({source_widths[int(index)] for index in np.linspace(0, len(source_widths) - 1, width_count)})
    proofs = []
    for tile in configuration["packing"]["tile_sizes_px"]:
        pieces = old._carve_groups(groups, normalized, pixels, tile)
        if len(pieces) > configuration["packing"]["maximum_carved_pieces"]:
            proofs.append({"tile_size_px": tile, "status": "skipped_by_original_piece_cap", "piece_count": len(pieces)})
            continue
        masks = [old._raster_mask(pixels[np.asarray(piece)])[0] for piece in pieces]
        order = old._candidate_orders(masks, configuration["packing"]["maximum_orders"])[0]
        for length in lengths:
            selected_ids = order[:length]
            subset = [masks[index] for index in selected_ids]
            subset_order = list(range(len(subset)))
            for width in sampled:
                height = min(configuration["maximum_dimension"], (record["texture_texels"] - 1) // width)
                arguments = (subset, subset_order, width, height, configuration["gutter_px"],
                             configuration["packing"]["allow_quarter_turns"], record["texture_texels"])
                accelerated_first = len(proofs) % 2 == 1
                (expected, old_seconds), (actual, fast_seconds) = timed_pair(
                    lambda: old._pack_order(*arguments), lambda: fast._pack_order(*arguments),
                    accelerated_first=accelerated_first)
                if expected != actual:
                    raise ValueError("Real-source prefix placements/dimensions differ")
                old_bitmap = occupied_bitmap(subset, expected, width, height)
                new_bitmap = occupied_bitmap(subset, actual, width, height)
                if not np.array_equal(old_bitmap, new_bitmap):
                    raise ValueError("Real-source occupied bitmap differs")
                proof = {"tile_size_px": tile, "order_index": 0, "prefix_length": len(subset),
                    "piece_ids": selected_ids, "container_width": width, "container_height": height,
                    "original_seconds": old_seconds, "accelerated_seconds": fast_seconds,
                    "placements_dimensions_covered_equal": True, "occupied_bitmap_equal": True,
                    "timing_scope": "greedy prefix including dilation and full correlation; not whole method",
                    "timing_order": "accelerated,original" if accelerated_first else "original,accelerated",
                    "feasible": expected is not None, "packed_result": actual}
                if expected is not None and len(selected_ids) < len(order):
                    next_chart = order[len(selected_ids)]
                    turns, mask = old._mask_orientations(masks[next_chart], configuration["packing"]["allow_quarter_turns"])[0]
                    h, w = mask.shape
                    gutter = configuration["gutter_px"]
                    if w + 2 * gutter <= width and h + 2 * gutter <= height:
                        blocked = cv2.dilate(old_bitmap, np.ones((2 * gutter + 1, 2 * gutter + 1), dtype=np.uint8))
                        feasible = cv2.matchTemplate(blocked, mask, cv2.TM_CCORR) < .25
                        feasible[:gutter, :] = False
                        feasible[:, :gutter] = False
                        feasible[height - h - gutter + 1:, :] = False
                        feasible[:, width - w - gutter + 1:] = False
                        def original_call():
                            return original_origin_selection(feasible, expected[1], expected[2], w, h,
                                                             gutter, record["texture_texels"])

                        def accelerated_call():
                            return fast.greedy_row_minimum(feasible, used_width=expected[1],
                                used_height=expected[2], mask_width=w, mask_height=h, gutter_px=gutter,
                                area_upper_bound=record["texture_texels"])
                        (old_selection, old_select_seconds), (new_selection, fast_select_seconds) = timed_pair(
                            original_call, accelerated_call, accelerated_first=not accelerated_first)
                        if old_selection != new_selection:
                            raise ValueError("Next-piece nonempty-occupied selector differs")
                        proof["next_piece_selector"] = {"previously_placed_pieces": len(subset), "chart": next_chart,
                            "quarter_turns": turns, "feasible_origins": int(feasible.sum()),
                            "original_seconds": old_select_seconds, "accelerated_seconds": fast_select_seconds,
                            "selected": new_selection, "exact": True,
                            "timing_scope": "selector only, shared original full correlation precomputed outside timing",
                            "timing_order": "original,accelerated" if accelerated_first else "accelerated,original"}
                proofs.append(proof)
    return {"source": str(source), "source_uv_sha256": digest(source / "input" / "uv.json"), "proofs": proofs}


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("archive", "prefix"))
    parser.add_argument("--archive-root", type=Path, default=repository / "build/experiments/s25")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assets", nargs="+", required=True)
    parser.add_argument("--source-indices", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--prefix-lengths", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--width-count", type=int, default=3)
    parser.add_argument("--ack-clean-window", action="store_true")
    args = parser.parse_args()
    if not args.ack_clean_window:
        parser.error("Root must stop legacy construction and provide a clean validation window first")
    if not args.assets or any(value <= 0 for value in args.prefix_lengths) or args.width_count <= 0:
        parser.error("Positive prefix/width counts and explicit assets required")
    args.output.mkdir(parents=True, exist_ok=False)
    configuration = load(args.archive_root / "configuration.json")
    entries = {entry["asset_id"]: entry for entry in configuration["plans"]}
    results = []
    for asset_id in args.assets:
        for source_index in args.source_indices:
            source = args.archive_root / "w" / f"{entries[asset_id]['index']:02d}" / f"s{source_index:02d}"
            result = (archived_frontier(source, configuration) if args.mode == "archive"
                      else prefix_positions(source, configuration, args.prefix_lengths, args.width_count))
            result.update(asset_id=asset_id, source_index=source_index)
            save(args.output / f"{asset_id}_{source_index:02d}.json", result)
            results.append(result)
            print(f"{asset_id}/{source_index}: exact", flush=True)
    save(args.output / "summary.json", {"all_exact": True, "mode": args.mode, "results": results,
        "performance_scope": "packing-only validation, not a corpus/raw-input paper performance measurement",
        "accelerator_sha256": digest(Path(fast.__file__)), "original_sha256": digest(Path(old.__file__)),
        "tool_sha256": digest(Path(__file__))})


if __name__ == "__main__":
    main()
