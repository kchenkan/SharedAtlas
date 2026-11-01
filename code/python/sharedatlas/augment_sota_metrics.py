"""Backfill paper metrics onto existing Complex-10 method artifacts.

This deliberately never invokes a packer.  It is the inexpensive path for
adding newly defined metrics to already-certified UV layouts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from sharedatlas.paper_l2_stretch import l2_stretch, load_obj_face_uvs
from sharedatlas.paper_surface_metrics import (
    evaluate_surface_metrics,
    prepare_surface_reference,
)
from sharedatlas.render_sota_dataset import (
    build_paper_summary,
    refresh_generated_artifacts,
    render_aggregate,
    render_asset,
    render_paper_summary,
)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--prepared-root", type=Path, default=(
        repository / "data" / "external" / "partobjaverse_tiny" / "prepared"
    ))
    parser.add_argument("--input-resolution", type=int, default=1024)
    parser.add_argument("--sae-samples", type=int, default=200_000)
    parser.add_argument("--render-size", type=int, default=512)
    parser.add_argument("--pixels-per-degree", type=float, default=67.0)
    parser.add_argument("--padding", type=int, default=2)
    parser.add_argument("--only-method", action="append", default=[])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    results_path = args.results.resolve()
    output = results_path.parent
    prepared_root = args.prepared_root.resolve()
    document = load_json(results_path)
    requested = set(args.only_method)
    completed = 0
    skipped = 0
    failures = 0
    for asset_index, asset in enumerate(document["assets"], start=1):
        mesh = Path(asset["mesh"])
        repeat_manifest = prepared_root / f"{asset['id']}_repeats.json"
        input_faces = load_obj_face_uvs(mesh)
        print(
            f"[{asset_index}/{len(document['assets'])}] {asset['label']}",
            flush=True,
        )
        reference_cache = None
        for method in asset["methods"]:
            if requested and method["id"] not in requested:
                continue
            if method.get("status") == "failed":
                skipped += 1
                continue
            directory = output / "assets" / asset["id"] / method["id"]
            uv_path = directory / "uv.json"
            metrics_path = directory / "metrics.json"
            validity_path = directory / "validity.json"
            if not (uv_path.is_file() and metrics_path.is_file() and validity_path.is_file()):
                skipped += 1
                continue
            paper_path = directory / "paper_metrics.json"
            quality_path = directory / "quality_metrics.json"
            quality_outputs = {
                "atlas_output": directory / "quality_atlas.png",
                "reference_render_output": directory / "quality_reference_render.png",
                "test_render_output": directory / "quality_test_render.png",
                "flip_output": directory / "quality_flip_error.png",
            }
            try:
                paper_stale = args.force or not paper_path.is_file()
                if not paper_stale:
                    paper_stale = "linf_stretch" not in load_json(paper_path)
                if paper_stale:
                    packed = load_json(uv_path)
                    write_json(
                        paper_path,
                        l2_stretch(input_faces, packed, args.input_resolution),
                    )

                quality_stale = (
                    args.force
                    or not quality_path.is_file()
                    or not all(path.is_file() for path in quality_outputs.values())
                )
                if quality_stale:
                    if reference_cache is None:
                        reference_cache = prepare_surface_reference(
                            mesh,
                            repeat_manifest if repeat_manifest.is_file() else None,
                            args.sae_samples,
                            args.render_size,
                        )
                    quality = evaluate_surface_metrics(
                        mesh,
                        uv_path,
                        input_resolution=args.input_resolution,
                        repeat_manifest_path=(
                            repeat_manifest if repeat_manifest.is_file() else None
                        ),
                        sae_samples=args.sae_samples,
                        render_size=args.render_size,
                        pixels_per_degree=args.pixels_per_degree,
                        padding=args.padding,
                        reference_cache=reference_cache,
                        **quality_outputs,
                    )
                    write_json(quality_path, quality)
                completed += 1
                print(f"  {method['id']}: metrics ready", flush=True)
            except (OSError, ValueError, RuntimeError, KeyError) as error:
                failures += 1
                method["paper_metric_error"] = str(error)
                print(f"  {method['id']}: metric failure: {error}", flush=True)

    refresh_generated_artifacts(document, output)
    write_json(results_path, document)
    for asset in document["assets"]:
        render_asset(
            asset,
            output / "assets" / asset["id"] / "comparison_atlases.png",
        )
    render_aggregate(document, output / "aggregate_comparison.png")
    summary = build_paper_summary(document)
    render_paper_summary(
        summary,
        output / "paper_metric_comparison.png",
        output / "paper_metric_summary.json",
        output / "paper_metric_summary.csv",
    )
    print(
        f"completed {completed}, skipped {skipped}, failed {failures}; "
        f"wrote {output / 'paper_metric_comparison.png'}",
        flush=True,
    )
    if failures:
        sys.exit(2)


if __name__ == "__main__":
    main()
