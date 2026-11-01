"""Re-evaluate frozen carving layouts with content-preserving RGB8 retiling.

This development utility deliberately reuses all unchanged v8 geometry,
baseline, source-density, and validity artifacts.  It augments only existing
packing-aware carving UVs with exact source lineage and reruns SAE/FLIP on the
actual retiled atlas.  Its output is an incremental method audit, not a mixed
full-corpus publication result.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time

from sharedatlas.packing_aware_carving import (
    attach_inferred_texture_retiling,
)
from sharedatlas.paper_surface_metrics import (
    evaluate_surface_metrics,
    prepare_surface_reference,
)
from sharedatlas.run_sota_dataset import (
    EXECUTED_BASELINE_IDS,
    dominance_guard_checks,
    quality_guard_targets,
    sha256,
)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source_root = args.source.resolve()
    output_root = args.output.resolve()
    dataset = load_json(source_root / "dataset_results.json")
    experiment = dataset["experiment"]
    if experiment.get("protocol") != "texture-size":
        parser.error("source must be a texture-size experiment")
    output_root.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    started = time.perf_counter()

    for asset_index, asset in enumerate(dataset["assets"], start=1):
        if not asset.get("input_validity", {}).get("valid", False):
            continue
        methods = [
            method
            for method in asset.get("methods", [])
            if method.get("id") != "sharedatlas_quality_guarded"
        ]
        carving = sorted(
            (
                method
                for method in methods
                if str(method.get("id", "")).startswith(
                    "sharedatlas_packing_aware_carving_"
                )
                and method.get("status") == "ok"
                and (Path(method["quality_metrics"]).parent / "uv.json").is_file()
            ),
            key=lambda method: (
                int(method["texture_texels"]),
                -float(method["occupancy"]),
                int(method.get("introduced_cut_edge_count", 0)),
            ),
        )
        if not carving:
            results.append(
                {
                    "id": asset["id"],
                    "status": "no_existing_carving_candidate",
                }
            )
            continue
        candidate = copy.deepcopy(carving[0])
        candidate_id = str(candidate["id"])
        source_id = str(candidate["carving_source_method_id"])
        source_method = next(
            method for method in methods if method.get("id") == source_id
        )
        source_uv_path = Path(source_method["quality_metrics"]).parent / "uv.json"
        packed_uv_path = Path(candidate["quality_metrics"]).parent / "uv.json"
        source_document = load_json(source_uv_path)
        packed_document = attach_inferred_texture_retiling(
            source_document, load_json(packed_uv_path)
        )

        directory = output_root / "assets" / asset["id"] / candidate_id
        uv_path = directory / "uv.json"
        quality_path = directory / "quality_metrics.json"
        write_json(uv_path, packed_document)
        mesh = Path(asset["mesh"])
        source_texture_value = asset.get("common_input", {}).get("source_texture")
        source_texture = (
            Path(source_texture_value) if source_texture_value else None
        )
        reference = prepare_surface_reference(
            mesh,
            None,
            int(experiment["sae_samples"]),
            int(experiment["quality_render_size"]),
            source_texture,
        )
        validity = load_json(Path(candidate["validity"]))
        quality = evaluate_surface_metrics(
            mesh,
            uv_path,
            input_resolution=int(asset["input_resolution"]),
            input_texture_texels=int(asset["input_texture_texels"]),
            source_texture_path=source_texture,
            repeat_manifest_path=None,
            sae_samples=int(experiment["sae_samples"]),
            render_size=int(experiment["quality_render_size"]),
            pixels_per_degree=67.0,
            padding=2,
            atlas_output=directory / "quality_atlas.png",
            reference_render_output=directory / "quality_reference_render.png",
            test_render_output=directory / "quality_test_render.png",
            flip_output=directory / "quality_flip_error.png",
            reference_cache=reference,
            precomputed_unique_covered_pixels=int(
                validity["unique_covered_pixels"]
            ),
        )
        write_json(quality_path, quality)
        candidate["sae_rgb255"] = float(quality["sae"]["sae_rgb255"])
        candidate["flip_mean"] = float(quality["flip"]["mean"])
        candidate["texture_png_bytes"] = int(
            quality["storage"]["encoded_png_bytes"]
        )
        candidate["atlas"] = str((directory / "quality_atlas.png").resolve())
        candidate["quality_metrics"] = str(quality_path.resolve())
        candidate["texture_retiling_verified"] = True
        candidate["texture_retiling_source_uv_sha256"] = sha256(source_uv_path)
        quality_pass, storage_pass = dominance_guard_checks(methods, candidate)
        baselines = [
            method
            for method in methods
            if method.get("id") in EXECUTED_BASELINE_IDS
            and method.get("status") == "ok"
        ]
        strongest_texels = min(
            int(method["texture_texels"]) for method in baselines
        )
        strongest_occupancy = max(
            float(method["occupancy"]) for method in baselines
        )
        sae_delta = float(candidate["sae_rgb255"]) - float(
            source_method["sae_rgb255"]
        )
        flip_delta = float(candidate["flip_mean"]) - float(
            source_method["flip_mean"]
        )
        result = {
            "id": asset["id"],
            "status": "pass" if quality_pass and storage_pass else "fail",
            "candidate_id": candidate_id,
            "source_method_id": source_id,
            "output_texels": int(candidate["texture_texels"]),
            "strongest_external_output_texels": strongest_texels,
            "texel_reduction_vs_strongest_external": (
                1.0 - int(candidate["texture_texels"]) / strongest_texels
            ),
            "occupancy": float(candidate["occupancy"]),
            "strongest_external_occupancy": strongest_occupancy,
            "l2_stretch": float(candidate["l2_stretch"]),
            "linf_stretch": float(candidate["linf_stretch"]),
            "sae_rgb255": float(candidate["sae_rgb255"]),
            "flip_mean": float(candidate["flip_mean"]),
            "sae_delta_from_carving_source": sae_delta,
            "flip_delta_from_carving_source": flip_delta,
            "quality_guard_targets": quality_guard_targets(methods),
            "quality_pass": quality_pass,
            "storage_pass": storage_pass,
            "introduced_cut_edge_count": int(
                candidate.get("introduced_cut_edge_count", 0)
            ),
            "quarter_turned_piece_count": int(
                candidate.get("quarter_turned_piece_count", 0)
            ),
            "uv": str(uv_path.resolve()),
            "quality_metrics": str(quality_path.resolve()),
        }
        results.append(result)
        print(
            f"[{asset_index}/{len(dataset['assets'])}] {asset['id']}: "
            f"{result['status']}, texels={result['output_texels']}, "
            f"SAE delta={sae_delta:+.3g}, FLIP delta={flip_delta:+.3g}",
            flush=True,
        )

    evaluated = [result for result in results if result["status"] in {"pass", "fail"}]
    passing = [result for result in evaluated if result["status"] == "pass"]
    summary = {
        "schema_version": 1,
        "classification": "incremental method-stage audit",
        "publication_eligible": False,
        "publication_note": (
            "Freeze a clean full-corpus run after the method stabilizes; this "
            "audit reuses unchanged v8 baseline, source-layout, and validity artifacts."
        ),
        "source_dataset_results": str(
            (source_root / "dataset_results.json").resolve()
        ),
        "source_dataset_results_sha256": sha256(
            source_root / "dataset_results.json"
        ),
        "dataset_id": experiment["dataset_id"],
        "protocol": experiment["protocol"],
        "sae_samples": int(experiment["sae_samples"]),
        "quality_render_size": int(experiment["quality_render_size"]),
        "evaluated_carving_assets": len(evaluated),
        "passing_carving_assets": len(passing),
        "failed_carving_assets": len(evaluated) - len(passing),
        "strict_texel_wins": sum(
            result["output_texels"]
            < result["strongest_external_output_texels"]
            for result in passing
        ),
        "aggregate_output_texels": sum(
            result["output_texels"] for result in passing
        ),
        "aggregate_strongest_external_output_texels": sum(
            result["strongest_external_output_texels"] for result in passing
        ),
        "aggregate_texel_reduction_vs_strongest_external": (
            1.0
            - sum(result["output_texels"] for result in passing)
            / sum(
                result["strongest_external_output_texels"]
                for result in passing
            )
            if passing
            else 0.0
        ),
        "maximum_absolute_sae_delta_from_source": max(
            (abs(result["sae_delta_from_carving_source"]) for result in evaluated),
            default=0.0,
        ),
        "maximum_absolute_flip_delta_from_source": max(
            (abs(result["flip_delta_from_carving_source"]) for result in evaluated),
            default=0.0,
        ),
        "elapsed_seconds": time.perf_counter() - started,
        "assets": results,
    }
    write_json(output_root / "retiling_audit.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "assets"}, indent=2))


if __name__ == "__main__":
    main()
