"""Search a standalone clearance/density portfolio without external baselines."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
from typing import Any

from sharedatlas.paper_surface_metrics import (
    prepare_surface_reference,
    probe_surface_quality_metrics,
)
from sharedatlas.run_sota_dataset import load_json


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--asset", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--minimum-scale", type=float, default=0.96)
    parser.add_argument("--maximum-scale", type=float, default=1.02)
    parser.add_argument("--scale-steps", type=int, default=12)
    parser.add_argument("--clearance-gutter", type=int, default=5)
    parser.add_argument("--packing-starts", type=int, default=16)
    parser.add_argument("--free-rotation", action="store_true")
    parser.add_argument("--sae-samples", type=int, default=200_000)
    parser.add_argument("--quality-render-size", type=int, default=512)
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
    args = parser.parse_args()
    if (
        args.minimum_scale <= 0.0
        or args.maximum_scale < args.minimum_scale
        or args.scale_steps <= 0
        or args.clearance_gutter < 0
        or args.packing_starts <= 0
    ):
        parser.error("invalid density-search parameters")

    compact = load_json(args.compact.resolve())
    if compact.get("experiment", {}).get("standalone_no_external_oracles") is not True:
        parser.error("compact result is not standalone")
    asset = next(
        (item for item in compact.get("assets", []) if str(item.get("id")) == args.asset),
        None,
    )
    if asset is None:
        parser.error("asset is missing from compact result")
    mesh = Path(asset["mesh"]).resolve()
    input_resolution = int(asset.get("input_resolution", 1024))
    maximum_dimension = int(compact.get("experiment", {}).get("resolution", input_resolution))
    source_texture_value = asset.get("common_input", {}).get("source_texture")
    source_texture = Path(source_texture_value).resolve() if source_texture_value else None
    repeat_candidate = args.prepared_root.resolve() / f"{args.asset}_repeats.json"
    repeat_manifest = repeat_candidate if repeat_candidate.is_file() else None
    reference = prepare_surface_reference(
        mesh,
        repeat_manifest,
        args.sae_samples,
        args.quality_render_size,
        source_texture,
    )
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    maximum_l2 = float(compact["experiment"].get("max_paper_l2", 1.55))
    maximum_linf = float(compact["experiment"].get("max_paper_linf", 3.0))
    denominator = 100_000

    for step in range(args.scale_steps + 1):
        fraction = step / args.scale_steps
        scale = args.minimum_scale + fraction * (
            args.maximum_scale - args.minimum_scale
        )
        token = f"{scale:.6f}".replace(".", "d")
        directory = output_root / f"r{token}"
        directory.mkdir(parents=True, exist_ok=True)
        metrics_path = directory / "metrics.json"
        uv_path = directory / "uv.json"
        command = [
            str(args.executable.resolve()),
            "--mesh",
            str(mesh),
            "--resolution",
            str(maximum_dimension),
            "--gutter",
            str(args.clearance_gutter),
            "--max-conformal",
            "1000000000",
            "--max-area-stretch",
            "1000000000",
            "--texture-size-protocol",
            "--input-resolution",
            str(input_resolution),
            "--texture-scale",
            f"{scale:.12g}",
            "--texture-scale-steps",
            str(denominator),
            "--max-paper-l2",
            str(maximum_l2),
            "--max-paper-linf",
            str(maximum_linf),
            "--packing-oracle",
            "integer",
            "--silhouette-compaction",
            "--packing-starts",
            str(args.packing_starts),
            "--single-texture-scale",
            "--output",
            str(metrics_path),
            "--uv-output",
            str(uv_path),
        ]
        if scale > 1.0:
            command.append("--allow-density-increase")
        if args.free_rotation:
            command.append("--free-rotation")
        completed = subprocess.run(
            command,
            cwd=repository,
            env=os.environ,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        record: dict[str, Any] = {
            "scale": scale,
            "command": command,
            "external_baseline_inputs": [],
            "status": "failed",
        }
        if completed.returncode == 0 and metrics_path.is_file() and uv_path.is_file():
            metrics = load_json(metrics_path)
            if metrics.get("valid") is True:
                probe = probe_surface_quality_metrics(
                    reference,
                    uv_path,
                    padding=2,
                    pixels_per_degree=67.0,
                )
                record.update(
                    {
                        "status": "ok",
                        "uv": str(uv_path),
                        "atlas_width": int(metrics["atlas_width"]),
                        "atlas_height": int(metrics["atlas_height"]),
                        "texture_texels": int(metrics["allocated_atlas_pixels"]),
                        "occupancy": float(metrics["gutter_aware_occupancy"]),
                        "l2_stretch": float(metrics["paper_l2_stretch"]),
                        "linf_stretch": float(metrics["paper_linf_stretch"]),
                        "sae_rgb255": float(probe["sae_rgb255"]),
                        "flip_mean": float(probe["flip_mean"]),
                    }
                )
                print(
                    f"{scale:.6f}: {record['texture_texels']} texels, "
                    f"SAE {record['sae_rgb255']:.9f}, "
                    f"FLIP {record['flip_mean']:.10f}",
                    flush=True,
                )
            else:
                record["failure"] = "packer output is invalid"
        records.append(record)
        (output_root / "portfolio.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "asset": args.asset,
                    "clearance_gutter": args.clearance_gutter,
                    "free_rotation": args.free_rotation,
                    "external_baseline_inputs": [],
                    "candidates": records,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
