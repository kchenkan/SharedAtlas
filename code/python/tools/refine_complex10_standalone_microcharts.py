"""Automatically refine large standalone microchart sets with exact gutters."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from sharedatlas.microchart_shelf_repack import microchart_shelf_repack_document
from sharedatlas.run_sota_dataset import (
    FLIP_EQUIVALENCE_TOLERANCE,
    SANDER_REPORTING_EQUALITY_TOLERANCE,
    density_repair_source_token,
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
        and float(method.get("l2_stretch", float("inf")))
        <= maximum_l2 + SANDER_REPORTING_EQUALITY_TOLERANCE
        and float(method.get("linf_stretch", float("inf")))
        <= maximum_linf + SANDER_REPORTING_EQUALITY_TOLERANCE
        and float(method.get("sae_rgb255", float("inf")))
        <= float(target["sae_rgb255"]) + SAE_TOLERANCE
        and float(method.get("flip_mean", float("inf")))
        <= float(target["flip_mean"]) + FLIP_EQUIVALENCE_TOLERANCE
    )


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
    parser.add_argument("--minimum-charts", type=int, default=1024)
    parser.add_argument("--maximum-dimension", type=int, default=2048)
    parser.add_argument("--width-step", type=int, default=8)
    parser.add_argument("--sae-samples", type=int, default=200_000)
    parser.add_argument("--quality-render-size", type=int, default=512)
    parser.add_argument("--only-asset", action="append", default=[])
    parser.add_argument("--only-source-id", action="append", default=[])
    parser.add_argument(
        "--quality-target",
        choices=("own-fixed", "source"),
        default="own-fixed",
        help="Guard the registered layout against the fixed anchor or its source.",
    )
    args = parser.parse_args()
    if args.minimum_charts <= 0 or args.width_step <= 0:
        parser.error("chart threshold and width step must be positive")

    fixed_path = args.fixed.resolve()
    compact_path = args.compact.resolve()
    fixed = json.loads(fixed_path.read_text(encoding="utf-8"))
    compact = json.loads(compact_path.read_text(encoding="utf-8"))
    experiment = compact.get("experiment", {})
    if experiment.get("standalone_no_external_oracles") is not True:
        parser.error("compact result is not standalone")
    maximum_l2 = float(experiment.get("max_paper_l2", 1.55))
    maximum_linf = float(experiment.get("max_paper_linf", 3.0))
    gutter = int(experiment.get("gutter_px", 4))
    fixed_assets = {asset["id"]: asset for asset in fixed.get("assets", [])}
    requested_assets = set(args.only_asset)
    requested_sources = set(args.only_source_id)
    widths = range(args.width_step, args.maximum_dimension + 1, args.width_step)
    environment = dict(os.environ)
    python_root = str((repository / "python").resolve())
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in (python_root, environment.get("PYTHONPATH", "")) if value
    )

    for asset in compact.get("assets", []):
        asset_id = str(asset["id"])
        if requested_assets and asset_id not in requested_assets:
            continue
        target_asset = fixed_assets.get(asset_id)
        target = fixed_target(target_asset) if target_asset is not None else None
        if target is None:
            continue
        asset_directory = compact_path.parent / "assets" / asset_id
        sources: list[tuple[dict[str, Any], Path]] = []
        for method in asset.get("methods", []):
            method_id = str(method.get("id", ""))
            uv = asset_directory / method_id / "uv.json"
            if (
                method.get("standalone_layout_refinement") is not True
                and (not requested_sources or method_id in requested_sources)
                and int(method.get("stored_charts", 0)) >= args.minimum_charts
                and uv.is_file()
                and (
                    args.quality_target == "source"
                    or quality_passes(
                        method,
                        target,
                        maximum_l2=maximum_l2,
                        maximum_linf=maximum_linf,
                    )
                )
            ):
                sources.append((method, uv))
        if not sources:
            continue
        source, source_uv = min(
            sources,
            key=lambda item: (int(item[0]["texture_texels"]), str(item[0]["id"])),
        )
        source_document = json.loads(source_uv.read_text(encoding="utf-8"))
        candidate = microchart_shelf_repack_document(
            source_document,
            gutter_px=gutter,
            maximum_dimension=args.maximum_dimension,
            container_widths=widths,
        )
        candidate_texels = int(candidate["atlas_width"]) * int(
            candidate["atlas_height"]
        )
        if candidate_texels >= int(source["texture_texels"]):
            continue
        scratch = asset_directory / "_standalone_microchart_repack_scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        candidate_uv = scratch / "uv_shelf_exact_gutter.json"
        candidate_uv.write_text(
            json.dumps(candidate, indent=2) + "\n", encoding="utf-8"
        )
        candidate_id = "sharedatlas_standalone_microchart_shelf"
        if args.quality_target == "source" or requested_sources:
            candidate_id += "_" + density_repair_source_token(str(source["id"]))
        command = [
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
            "SharedAtlas standalone exact-gutter microchart shelf",
            "--candidate-uv",
            str(candidate_uv.resolve()),
            "--generator",
            "standalone_microchart_shelf_repack",
            "--executable",
            str(args.executable.resolve()),
            "--prepared-root",
            str(args.prepared_root.resolve()),
            "--sae-samples",
            str(args.sae_samples),
            "--quality-render-size",
            str(args.quality_render_size),
            "--quality-target",
            args.quality_target,
        ]
        print(
            f"{asset.get('label', asset_id)}: {source['texture_texels']} -> "
            f"{candidate_texels} texels",
            flush=True,
        )
        subprocess.run(command, cwd=repository, env=environment, check=True)


if __name__ == "__main__":
    main()
