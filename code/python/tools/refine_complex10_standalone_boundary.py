"""Exact integer boundary compaction for standalone SharedAtlas atlases."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np

from sharedatlas.chart_phase_refinement import (
    apply_integer_chart_offsets_document,
    integer_recrop_document,
)
from sharedatlas.packing_aware_carving import _chart_face_groups
from sharedatlas.run_sota_dataset import (
    FLIP_EQUIVALENCE_TOLERANCE,
    SANDER_REPORTING_EQUALITY_TOLERANCE,
    density_repair_source_token,
    load_json,
)


SAE_TOLERANCE = 1e-6


def successful(method: dict[str, Any]) -> bool:
    return (
        method.get("status") == "ok"
        and method.get("standalone_no_external_oracle") is True
    )


def fixed_target(asset: dict[str, Any]) -> dict[str, Any] | None:
    methods = [method for method in asset.get("methods", []) if successful(method)]
    primary = str(asset.get("primary_sharedatlas_method_id", ""))
    return next(
        (method for method in methods if str(method.get("id")) == primary),
        methods[0] if methods else None,
    )


def quality_passes(
    method: dict[str, Any],
    target: dict[str, Any],
    *,
    maximum_l2: float,
    maximum_linf: float,
) -> bool:
    return (
        successful(method)
        and float(method.get("l2_stretch", math.inf))
        <= maximum_l2 + SANDER_REPORTING_EQUALITY_TOLERANCE
        and float(method.get("linf_stretch", math.inf))
        <= maximum_linf + SANDER_REPORTING_EQUALITY_TOLERANCE
        and float(method.get("sae_rgb255", math.inf))
        <= float(target["sae_rgb255"]) + SAE_TOLERANCE
        and float(method.get("flip_mean", math.inf))
        <= float(target["flip_mean"]) + FLIP_EQUIVALENCE_TOLERANCE
    )


def source_uv_path(asset_directory: Path, method: dict[str, Any]) -> Path | None:
    direct = asset_directory / str(method["id"]) / "uv.json"
    if direct.is_file():
        return direct
    provenance_value = method.get("provenance")
    if provenance_value:
        inherited = Path(str(provenance_value)).resolve().parent / "uv.json"
        if inherited.is_file():
            return inherited
    return None


def validate_document(
    document: dict[str, Any],
    *,
    uv_path: Path,
    validity_path: Path,
    executable: Path,
    mesh: Path,
    gutter: int,
    repository: Path,
) -> bool:
    uv_path.write_text(json.dumps(document, separators=(",", ":")), encoding="utf-8")
    completed = subprocess.run(
        [
            str(executable),
            "--mesh",
            str(mesh),
            "--gutter",
            str(gutter),
            "--validate-packed-uv",
            str(uv_path),
            "--diagnostic-output",
            str(validity_path),
        ],
        cwd=repository,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return (
        completed.returncode == 0
        and validity_path.is_file()
        and load_json(validity_path).get("valid") is True
    )


def chart_maxima(
    document: dict[str, Any], groups: list[list[int]], axis: int
) -> np.ndarray:
    width = int(document["atlas_width"])
    height = int(document["atlas_height"])
    entries = sorted(document["faces"], key=lambda face: int(face["face"]))
    pixels = np.asarray([entry["uv"] for entry in entries], dtype=np.float64)
    pixels *= np.asarray((width, height), dtype=np.float64)
    return np.asarray(
        [
            float(pixels[np.asarray(group, dtype=np.int32), :, axis].max())
            for group in groups
        ]
    )


def compact_axis(
    source: dict[str, Any],
    *,
    groups: list[list[int]],
    axis: int,
    maximum_reduction: int,
    trial_steps: tuple[int, ...],
    validate: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    current = source
    moves: list[dict[str, Any]] = []
    initial_maximum = float(chart_maxima(current, groups, axis).max())
    for _ in range(maximum_reduction * 2 + 8):
        maxima = chart_maxima(current, groups, axis)
        global_maximum = float(maxima.max())
        reduction = int(math.floor(initial_maximum - global_maximum + 1e-7))
        remaining = maximum_reduction - reduction
        if remaining <= 0:
            break
        extreme = [
            int(chart)
            for chart in np.flatnonzero(
                np.isclose(maxima, global_maximum, rtol=0.0, atol=1e-7)
            )
        ]
        accepted = False
        bounded_steps = tuple(
            step for step in trial_steps if 0 < step <= remaining
        )
        for step in bounded_steps:
            offset = (-step, 0) if axis == 0 else (0, -step)
            trial = apply_integer_chart_offsets_document(
                current,
                chart_offsets_px={chart: offset for chart in extreme},
                chart_groups=groups,
            )
            if validate(trial):
                current = trial
                moves.append(
                    {"axis": axis, "charts": extreme, "offset_px": list(offset)}
                )
                accepted = True
                break
        if accepted:
            continue
        # A simultaneous strip move can be blocked by only one chart.  Try
        # valid members individually, then recompute the exposed boundary.
        for chart in extreme:
            for step in bounded_steps:
                offset = (-step, 0) if axis == 0 else (0, -step)
                trial = apply_integer_chart_offsets_document(
                    current,
                    chart_offsets_px={chart: offset},
                    chart_groups=groups,
                )
                if validate(trial):
                    current = trial
                    moves.append(
                        {"axis": axis, "charts": [chart], "offset_px": list(offset)}
                    )
                    accepted = True
                    break
            if accepted:
                break
        if not accepted:
            break
    return current, moves


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument(
        "--executable",
        type=Path,
        default=repository / "build_fill" / "sharedatlas_eval.exe",
    )
    parser.add_argument(
        "--prepared-root",
        type=Path,
        default=repository / "data" / "external" / "partobjaverse_tiny" / "prepared",
    )
    parser.add_argument("--maximum-axis-reduction", type=int, default=32)
    parser.add_argument("--sae-samples", type=int, default=200_000)
    parser.add_argument("--quality-render-size", type=int, default=512)
    parser.add_argument("--only-asset", action="append", default=[])
    args = parser.parse_args()
    if args.maximum_axis_reduction <= 0:
        parser.error("maximum axis reduction must be positive")

    fixed_path = args.fixed.resolve()
    compact_path = args.compact.resolve()
    executable = args.executable.resolve()
    fixed = load_json(fixed_path)
    compact = load_json(compact_path)
    experiment = compact.get("experiment", {})
    if experiment.get("standalone_no_external_oracles") is not True:
        parser.error("compact result is not standalone")
    maximum_l2 = float(experiment.get("max_paper_l2", 1.55))
    maximum_linf = float(experiment.get("max_paper_linf", 3.0))
    gutter = int(experiment.get("gutter_px", 4))
    fixed_assets = {asset["id"]: asset for asset in fixed.get("assets", [])}
    requested = set(args.only_asset)
    environment = dict(os.environ)
    python_root = str((repository / "python").resolve())
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in (python_root, environment.get("PYTHONPATH", "")) if value
    )
    trial_steps = (32, 24, 16, 12, 8, 6, 4, 3, 2, 1)

    for asset in compact.get("assets", []):
        asset_id = str(asset["id"])
        if requested and asset_id not in requested:
            continue
        fixed_asset = fixed_assets.get(asset_id)
        target = fixed_target(fixed_asset) if fixed_asset is not None else None
        if target is None:
            continue
        protected = [
            method
            for method in asset.get("methods", [])
            if quality_passes(
                method,
                target,
                maximum_l2=maximum_l2,
                maximum_linf=maximum_linf,
            )
        ]
        if not protected:
            continue
        source = min(
            protected,
            key=lambda method: (int(method["texture_texels"]), str(method["id"])),
        )
        asset_directory = compact_path.parent / "assets" / asset_id
        source_uv = source_uv_path(asset_directory, source)
        if source_uv is None:
            continue
        document = load_json(source_uv)
        entries = sorted(document["faces"], key=lambda face: int(face["face"]))
        groups = _chart_face_groups(
            np.asarray([entry["uv"] for entry in entries], dtype=np.float64)
        )
        scratch = asset_directory / "_standalone_boundary_compaction_scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        trial_uv = scratch / "trial_uv.json"
        trial_validity = scratch / "trial_validity.json"
        mesh = Path(asset["mesh"]).resolve()

        def validate(candidate: dict[str, Any]) -> bool:
            return validate_document(
                candidate,
                uv_path=trial_uv,
                validity_path=trial_validity,
                executable=executable,
                mesh=mesh,
                gutter=gutter,
                repository=repository,
            )

        candidates: list[tuple[int, dict[str, Any], list[dict[str, Any]], str]] = []
        for order in ((0, 1), (1, 0)):
            current = document
            moves: list[dict[str, Any]] = []
            for axis in order:
                current, axis_moves = compact_axis(
                    current,
                    groups=groups,
                    axis=axis,
                    maximum_reduction=args.maximum_axis_reduction,
                    trial_steps=trial_steps,
                    validate=validate,
                )
                moves.extend(axis_moves)
            cropped = integer_recrop_document(current, outer_padding=gutter)
            if not moves or not validate(cropped):
                continue
            texels = int(cropped["atlas_width"]) * int(cropped["atlas_height"])
            candidates.append((texels, cropped, moves, "xy" if order == (0, 1) else "yx"))
        if not candidates:
            print(f"{asset.get('label', asset_id)}: no valid boundary move", flush=True)
            continue
        texels, candidate, moves, order_name = min(candidates, key=lambda item: item[0])
        incumbent_texels = int(source["texture_texels"])
        if texels >= incumbent_texels:
            print(f"{asset.get('label', asset_id)}: no area reduction", flush=True)
            continue
        candidate["exact_boundary_compaction"] = {
            "source_atlas_width": int(document["atlas_width"]),
            "source_atlas_height": int(document["atlas_height"]),
            "axis_order": order_name,
            "moves": moves,
            "integer_translation_only": True,
            "topology_preserving": True,
            "density_preserving": True,
            "sampling_phase_preserving": True,
            "every_move_independently_validated": True,
            "external_baseline_inputs": [],
        }
        candidate_id = (
            "sharedatlas_standalone_boundary_"
            + density_repair_source_token(str(source["id"]))
        )
        candidate_uv = scratch / f"{candidate_id}.json"
        candidate_uv.write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")
        completed = subprocess.run(
            [
                sys.executable,
                str((repository / "python" / "tools" / "register_standalone_candidate.py").resolve()),
                "--fixed",
                str(fixed_path),
                "--compact",
                str(compact_path),
                "--asset",
                asset_id,
                "--source-method",
                str(source["id"]),
                "--candidate-id",
                candidate_id,
                "--candidate-label",
                "SharedAtlas standalone exact integer boundary compaction",
                "--candidate-uv",
                str(candidate_uv.resolve()),
                "--generator",
                "standalone_exact_boundary_compaction",
                "--executable",
                str(executable),
                "--prepared-root",
                str(args.prepared_root.resolve()),
                "--sae-samples",
                str(args.sae_samples),
                "--quality-render-size",
                str(args.quality_render_size),
            ],
            cwd=repository,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            reason = next(
                (
                    line.strip()
                    for line in reversed(completed.stderr.splitlines())
                    if "RuntimeError:" in line
                ),
                f"registration exited with code {completed.returncode}",
            )
            print(
                f"{asset.get('label', asset_id)}: {incumbent_texels} -> "
                f"{texels} texel boundary candidate rejected; "
                f"full_quality_guard=fail ({reason})",
                flush=True,
            )
            continue
        if completed.stdout:
            print(completed.stdout, end="", flush=True)
        print(
            f"{asset.get('label', asset_id)}: {incumbent_texels} -> {texels} "
            f"texels with {len(moves)} exact moves; "
            "full_quality_guard=pass",
            flush=True,
        )


if __name__ == "__main__":
    main()
