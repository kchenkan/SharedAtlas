"""Reuse own candidates under geometry-only admission, then freeze one output.

This new experiment does not modify or relabel the old own-A experiments.
It has no competing-result input. A separate post-freeze command compares it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np

from sharedatlas.independent_atlas import (
    SELECTION_RULE, admission_errors, pareto_ids, select_output,
)
from sharedatlas.packing_aware_carving import packing_aware_carve_frontier
from sharedatlas.paper_l2_stretch import l2_stretch, load_obj_face_uvs
from sharedatlas.paper_surface_metrics import evaluate_surface_metrics, prepare_surface_reference
from sharedatlas.stored_texture import load_stored_texture, stored_texture_descriptor


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def declared_widths(source: dict, covered: int) -> list[int]:
    """Input-footprint-derived widths; no desired external atlas area."""
    roots = (math.sqrt(covered), math.sqrt(source["atlas_width"]*source["atlas_height"]))
    widths = {int(source["atlas_width"]), int(source["atlas_height"])}
    widths.update(max(1, math.ceil(root*r/4)*4) for root in roots for r in (.75, 1, 1.25, 1.5, 2))
    return sorted(w for w in widths if w <= 2048)


def qualify(document: dict, directory: Path, *, mesh: Path, executable: Path,
            repository: Path, reference: Any, source_texture: Path | None,
            input_faces: list, candidate_id: str, asset_id: str,
            input_resolution: int = 1024, input_texels: int = 1024**2) -> dict:
    directory.mkdir(parents=True, exist_ok=False)
    uv, validity = directory/"uv.json", directory/"validity.json"
    for path in (mesh, uv, validity):
        if len(str(path.resolve())) >= 240:
            raise ValueError(f"Native path too long: {path}")
    save_new(uv, document)
    record: dict[str, Any] = {"id": candidate_id, "asset_id": asset_id,
        "status": "pending", "uv_path": str(uv), "uv_sha256": digest(uv),
        "validity_path": str(validity), "geometry_valid": False,
        "atlas_width": int(document["atlas_width"]), "atlas_height": int(document["atlas_height"]),
        "runtime_seconds": None, "peak_memory_mb": None,
        "record_path": str(directory/"record.json")}
    completed = subprocess.run([str(executable), "--mesh", str(mesh), "--gutter", "4",
        "--validate-packed-uv", str(uv), "--diagnostic-output", str(validity)],
        cwd=repository, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    record["validator_exit_code"] = completed.returncode
    if not validity.is_file() or completed.returncode not in (0, 2):
        record.update(status="execution_failed", error=completed.stderr or completed.stdout)
    elif load(validity).get("valid") is not True:
        record.update(status="geometry_rejected")
    else:
        record["geometry_valid"] = True
        paper = l2_stretch(input_faces, document, input_resolution)
        paper_path = directory/"paper_metrics.json"
        save_new(paper_path, paper)
        record.update(l2_stretch=float(paper["l2_stretch"]), linf_stretch=float(paper["linf_stretch"]),
                      paper_metrics_path=str(paper_path))
        if (not all(math.isfinite(record[k]) for k in ("l2_stretch", "linf_stretch"))
                or record["l2_stretch"] > 1.55005 or record["linf_stretch"] > 3.00005):
            record["status"] = "stretch_rejected"
        else:
            paths = {"atlas_path": directory/"quality_atlas.png",
                     "reference_render_path": directory/"reference.png",
                     "test_render_path": directory/"test.png", "flip_path": directory/"flip.png"}
            quality = evaluate_surface_metrics(mesh, uv, input_resolution=input_resolution,
                input_texture_texels=input_texels, source_texture_path=source_texture,
                repeat_manifest_path=None, sae_samples=200000, render_size=512,
                pixels_per_degree=67., padding=2, atlas_output=paths["atlas_path"],
                reference_render_output=paths["reference_render_path"], test_render_output=paths["test_render_path"],
                flip_output=paths["flip_path"], reference_cache=reference)
            quality_path = directory/"quality_metrics.json"
            save_new(quality_path, quality)
            record.update({k: str(v) for k, v in paths.items()})
            storage = quality["storage"]
            record.update(quality_metrics_path=str(quality_path),
                texture_texels=int(storage["output_texture_texels"]),
                texture_texel_ratio=float(storage["output_to_input_texel_ratio"]),
                unique_covered_pixels=int(storage["unique_covered_pixels"]),
                occupancy=float(storage["occupancy"]), sae_rgb255=float(quality["sae"]["sae_rgb255"]),
                flip_mean=float(quality["flip"]["mean"]),
                canonical_charts=len({int(f["chart"]) for f in document["faces"]}))
            record["admission_errors"] = admission_errors(record)
            record["status"] = "measurement_rejected" if record["admission_errors"] else "ok"
    save_new(directory/"record.json", record)
    return record


def input_context(fixed: dict, inventory: dict, asset_id: str) -> tuple[dict, Path]:
    """Reject cross-asset inventory use before any output is constructed."""
    matches = [a for a in fixed["assets"] if a["id"] == asset_id]
    if len(matches) != 1 or fixed.get("experiment", {}).get("standalone_no_external_oracles") is not True:
        raise ValueError("One matching, own-only input asset is required")
    if inventory.get("external_baseline_inputs") != []:
        raise ValueError("Inventory must declare no external baseline inputs")
    configuration = load(Path(inventory["configuration"]))
    if digest(Path(inventory["configuration"])) != inventory["configuration_sha256"]:
        raise ValueError("Inventory configuration changed")
    if configuration.get("asset") != asset_id or configuration.get("external_baseline_inputs") != []:
        raise ValueError("Inventory asset or own-only declaration mismatch")
    asset = matches[0]
    mesh = Path(asset["mesh"]).resolve()
    if (Path(configuration["mesh"]).resolve() != mesh
            or configuration["mesh_sha256"] != digest(mesh)):
        raise ValueError("Inventory mesh does not match the declared input")
    return asset, mesh


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--asset", default="isocharts_gargoyle")
    parser.add_argument("--fixed", type=Path,
                        default=repository/"build/experiments/standalone_reconstruction_20261029/frozen_inputs/fixed.json")
    parser.add_argument("--output", type=Path, default=repository/"build/experiments/ifree")
    parser.add_argument("--maximum-source-geometries", type=int, default=2)
    args = parser.parse_args()
    root, inventory_path = args.output.resolve(), args.inventory.resolve()
    if args.maximum_source_geometries <= 0:
        parser.error("positive source geometry count required")
    run = root/"run"
    if run.exists() or (root/"frozen_manifest.json").exists():
        parser.error("new independent run directory required; refusing to overwrite")
    inventory = load(inventory_path)
    if inventory.get("completed") is not True:
        parser.error("inventory has not completed")
    candidates = {r["candidate_id"]: r for r in inventory["candidates"]
                  if r.get("admissible_under_new_policy") is True}
    group_representatives = []
    for group in inventory["geometry_groups"]:
        member = candidates.get(group["lowest_SAE_id"])
        if member:
            group_representatives.append(member)
    chosen = sorted(group_representatives, key=lambda r: (
        int(r["unique_covered_pixels"]), int(r["output_texture_texels"]),
        float(r["sae_rgb255"]), float(r["flip_mean"]), r["candidate_id"], r["geometry_sha256"]
    ))[:args.maximum_source_geometries]
    # Own input document only. Its numerical A quality is not consulted.
    fixed_path = args.fixed.resolve()
    fixed = load(fixed_path)
    asset, mesh = input_context(fixed, inventory, args.asset)
    input_resolution = int(asset.get("input_resolution", 1024))
    input_texels = int(asset.get("input_texture_texels", input_resolution**2))
    source_texture_value = asset.get("common_input", {}).get("source_texture")
    source_texture = Path(source_texture_value).resolve() if source_texture_value else None
    executable = repository/"build_fill/sharedatlas_eval.exe"
    root.mkdir(parents=True, exist_ok=True)
    run.mkdir(exist_ok=False)
    protocol = {"id": "standalone_geometry_constrained_min_texels_v1",
        "external_baseline_inputs": [], "own_anchor_quality_constraints": False,
        "maximum_sander_l2": 1.55, "maximum_sander_linf": 3., "sander_tolerance": 5e-5,
        "gutter_px": 4, "maximum_dimension": 2048,
        "sae_hard_limit": None, "flip_hard_limit": None,
        "quality_measurement_required": "finite native SAE/FLIP of actual RGB8; not a quality guarantee",
        "selection_rule": SELECTION_RULE,
        "source_rule": "Up to two geometry representatives ordered by covered pixels, source WH, SAE, FLIP, ID, geometry SHA; within each group lowest SAE then FLIP and ID; no competing-result input",
        "maximum_source_geometries": args.maximum_source_geometries,
        "evaluation": {"sae_samples": 200000, "render_size": 512, "pixels_per_degree": 67., "padding": 2},
        "old_experiments_policy": "Read-only; old A-rejected statuses retained verbatim in source inventory",
        "performance_scope": "Not measured end-to-end; runtime and peak memory are N/A"}
    save_new(root/"protocol.json", protocol)
    watched: dict[str, str] = {str(inventory_path): digest(inventory_path), str(fixed_path): digest(fixed_path),
                              str(mesh): digest(mesh), str(executable): digest(executable)}
    inventory_config = Path(inventory["configuration"]).resolve()
    watched[str(inventory_config)] = digest(inventory_config)
    if source_texture:
        watched[str(source_texture)] = digest(source_texture)
    implementation_paths = [Path(__file__), repository/"python/sharedatlas/independent_atlas.py",
        repository/"python/sharedatlas/packing_aware_carving.py", repository/"python/sharedatlas/paper_surface_metrics.py",
        repository/"python/sharedatlas/paper_l2_stretch.py", repository/"python/sharedatlas/stored_texture.py"]
    snapshot = root/"implementation_snapshot"
    snapshot.mkdir(exist_ok=False)
    implementation_watch = {}
    implementation_snapshots = {}
    for index, path in enumerate(implementation_paths):
        copy = snapshot/f"{index:02d}_{path.name}"
        shutil.copy2(path, copy)
        implementation_watch[str(path.resolve())] = digest(path)
        implementation_snapshots[str(path.resolve())] = {"path": str(copy.resolve()), "sha256": digest(copy)}
    plans = []
    for index, item in enumerate(chosen):
        source_uv = Path(item["uv"]).resolve()
        if digest(source_uv) != item["uv_sha256"]:
            raise ValueError("Historical source UV changed")
        source = load(source_uv)
        entries = source["faces"]
        desc = source["stored_texture"]
        load_stored_texture(desc, np.asarray([f["uv"] for f in entries]), source["atlas_width"],
                            source["atlas_height"], [f["face"] for f in entries])
        watched[str(source_uv)] = digest(source_uv)
        watched[desc["path"]] = digest(Path(desc["path"]))
        directory = run/f"s{index:02d}"
        directory.mkdir()
        png = directory/"source.png"
        shutil.copy2(desc["path"], png)
        source["stored_texture"] = stored_texture_descriptor(png, source)
        save_new(directory/"source_uv.json", source)
        for key in ("source_manifest", "source_configuration", "source_uv"):
            path = Path(item[key]).resolve() if item.get(key) else None
            if path and path.is_file():
                watched[str(path)] = digest(path)
        plans.append({"source_index": index, "input_candidate_id": item["candidate_id"],
                      "original_status": item["original_status"], "original_uv": str(source_uv),
                      "source_document": str(directory/"source_uv.json"),
                      "source_png_sha256": digest(png),
                      "container_widths": declared_widths(source, int(item["unique_covered_pixels"])),
                      "maximum_texels": int(source["atlas_width"])*int(source["atlas_height"])-1,
                      "tile_sizes": [128, 256], "maximum_orders": 8, "maximum_candidates": 2,
                      "maximum_carved_pieces": 1024, "allow_quarter_turns": True,
                      "placement_beam_width": 1, "packing_workers": 2})
    save_new(root/"plan.json", {"protocol": protocol, "source_plans": plans,
                             "command": [sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:]],
                             "input_hashes": watched, "implementation_snapshots": implementation_snapshots,
                             "external_baselines_read": False})
    reference = prepare_surface_reference(mesh, None, 200000, 512, source_texture)
    input_faces = load_obj_face_uvs(mesh)
    records = []
    started = time.perf_counter()
    for plan in plans:
        index = plan["source_index"]
        source = load(Path(plan["source_document"]))
        directory = run/f"s{index:02d}"
        record = qualify(source, directory/"input", mesh=mesh, executable=executable,
            repository=repository, reference=reference, source_texture=source_texture,
            input_faces=input_faces, candidate_id=f"independent_source_{index:02d}", asset_id=asset["id"],
            input_resolution=input_resolution, input_texels=input_texels)
        records.append(record)
        print(f"source {index}: {record['status']}; {record.get('texture_texels')} texels", flush=True)
        if record["status"] != "ok":
            continue
        frontier = packing_aware_carve_frontier(source, maximum_texels=plan["maximum_texels"],
            maximum_dimension=2048, gutter_px=4, tile_sizes_px=plan["tile_sizes"],
            container_widths=plan["container_widths"], maximum_orders=8, allow_quarter_turns=True,
            packing_workers=2, stop_after_first_feasible=False, maximum_carved_pieces=1024,
            placement_beam_width=1, placement_branching=2, maximum_candidates=2)
        save_new(directory/"packing_outcome.json", {"provisional_count": len(frontier),
            "empty_frontier_is_not_proof_of_infeasibility": True,
            "candidates": [{"texels": p.output_texels, "pieces": p.carved_chart_count,
                            "tile_size": p.tile_size_px, "order_index": p.order_index} for p in frontier]})
        for j, packed in enumerate(frontier):
            record = qualify(packed.document, directory/f"c{j:02d}", mesh=mesh, executable=executable,
                repository=repository, reference=reference, source_texture=source_texture,
                input_faces=input_faces, candidate_id=f"independent_carved_{index:02d}_{j:02d}", asset_id=asset["id"],
                input_resolution=input_resolution, input_texels=input_texels)
            records.append(record)
            print(f"packed {index}/{j}: {record['status']}; {record.get('texture_texels')} texels; "
                  f"SAE={record.get('sae_rgb255')} FLIP={record.get('flip_mean')}", flush=True)
    try:
        selected = select_output(records)
    except ValueError:
        selected = {"asset_id": asset["id"], "id": None, "status": "no_feasible_output"}
    selections = {"candidates": records, "selection_rule": SELECTION_RULE,
                  "selected_candidate_id": selected["id"], "pareto_ids": pareto_ids(records),
                  "external_baselines_read": False, "search_wall_seconds": time.perf_counter()-started}
    save_new(root/"selection_candidates.json", selections)
    for filename, expected in {**watched, **implementation_watch}.items():
        if digest(Path(filename)) != expected:
            raise RuntimeError(f"Read-only input changed: {filename}")
    artifacts = dict(watched)
    # All new artifacts, not only the winner, are bound before comparison.
    for path in root.rglob("*"):
        if path.is_file() and path.name not in ("frozen_manifest.json",) and not path.is_relative_to(root/"comparison"):
            artifacts[str(path.resolve())] = digest(path)
    frozen = {"schema_version": 1, "protocol": protocol, "asset_ids": [asset["id"]],
              "assets": [{"asset_id": asset["id"], "mesh_path": str(mesh), "mesh_sha256": digest(mesh),
                          "source_texture_path": str(source_texture) if source_texture else None,
                          "input_resolution": input_resolution, "input_texture_texels": input_texels, "selected": selected}],
              "selection_candidates": {"path": str(root/"selection_candidates.json"),
                                       "sha256": digest(root/"selection_candidates.json")},
              "artifacts": artifacts, "external_baselines_read": False,
              "selection_rule": SELECTION_RULE}
    save_new(root/"frozen_manifest.json", frozen)
    print(f"FROZEN {selected['id']}: {selected.get('texture_texels')} texels; {root/'frozen_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
