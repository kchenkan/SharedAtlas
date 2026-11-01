"""Run source-only exact-repeat discovery for a frozen corpus profile."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from sharedatlas.exact_repeat_detection import (
    detect_exact_repeats,
    extract_components,
    partition_source_texture_compatible_groups,
    retain_source_uv_compatible_members,
)
from sharedatlas.paper_surface_metrics import load_obj_uv_faces, load_rgb_texture
from sharedatlas.render_textured_model import load_obj


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", action="append", default=[])
    parser.add_argument("--relative-tolerance", type=float, default=1e-5)
    args = parser.parse_args()

    profile = load_json(args.profile.resolve())
    requested = set(args.dataset)
    records = []
    for dataset in profile["datasets"]:
        dataset_id = str(dataset["id"])
        if requested and dataset_id not in requested:
            continue
        config_path = (repository / dataset["config"]).resolve()
        config = load_json(config_path)
        configured = {str(asset["id"]): asset for asset in config["assets"]}
        prepared_root = (repository / dataset["prepared_root"]).resolve()
        dataset_output = args.output.resolve() / dataset_id
        dataset_output.mkdir(parents=True, exist_ok=True)
        for asset_id in dataset["source_valid_assets"]:
            asset = configured[asset_id]
            mesh = (prepared_root / asset["mesh"]).resolve()
            started = time.perf_counter()
            vertices, faces = load_obj(mesh)
            manifest, diagnostics = detect_exact_repeats(
                vertices,
                faces,
                relative_tolerance=args.relative_tolerance,
                permission="may_share",
            )
            if config.get("input_mode") == "source-uv":
                uv_faces = load_obj_uv_faces(mesh, len(faces))
                source_texture_value = asset.get("source_texture")
                if source_texture_value:
                    source_texture = load_rgb_texture(
                        (prepared_root / source_texture_value).resolve()
                    )
                    manifest, content_diagnostics = (
                        partition_source_texture_compatible_groups(
                            manifest,
                            faces,
                            len(vertices),
                            uv_faces,
                            source_texture,
                        )
                    )
                else:
                    manifest, content_diagnostics = retain_source_uv_compatible_members(
                        manifest,
                        faces,
                        len(vertices),
                        uv_faces,
                    )
                diagnostics.update(content_diagnostics)
                diagnostics["repeat_group_count"] = len(
                    manifest["repeat_groups"]
                )
                diagnostics["repeat_component_count"] = sum(
                    1 + len(group["members"])
                    for group in manifest["repeat_groups"]
                )
                components = extract_components(faces, len(vertices))
                diagnostics["reusable_face_instances"] = sum(
                    len(components[int(group["canonical_component"])].faces)
                    * len(group["members"])
                    for group in manifest["repeat_groups"]
                )
            manifest_path = dataset_output / f"{asset_id}_repeats.json"
            manifest_path.write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )
            record = {
                "dataset_id": dataset_id,
                "asset_id": asset_id,
                "mesh": str(mesh),
                "manifest": str(manifest_path),
                **diagnostics,
                "runtime_seconds": time.perf_counter() - started,
            }
            records.append(record)
            print(
                f"{dataset_id}/{asset_id}: components "
                f"{diagnostics['component_count']}, repeat groups "
                f"{diagnostics['repeat_group_count']}",
                flush=True,
            )

    summary = {
        "profile": str(args.profile.resolve()),
        "detector": "source_only_proper_rigid_component_bijection_v1",
        "relative_tolerance": args.relative_tolerance,
        "external_baseline_inputs": [],
        "asset_count": len(records),
        "assets_with_repeats": sum(
            int(record["repeat_group_count"] > 0) for record in records
        ),
        "repeat_group_count": sum(record["repeat_group_count"] for record in records),
        "repeat_component_count": sum(
            record["repeat_component_count"] for record in records
        ),
        "records": records,
    }
    summary_path = args.output.resolve() / "repeat_detection_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
