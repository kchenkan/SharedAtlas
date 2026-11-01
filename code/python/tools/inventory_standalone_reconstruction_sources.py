"""Audit reusable own RGB8 candidates without an own-anchor quality ceiling.

This is a read-only inventory of already measured outputs, not recertification
or registration. External methods are not inputs to admission or ordering.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from sharedatlas.paper_l2_stretch import l2_stretch, load_obj_face_uvs
from sharedatlas.stored_texture import geometry_sha256, load_stored_texture
from tools.refine_complex10_standalone_chart_phase import resolve_source_uv
from tools.refine_complex10_standalone_quality import fixed_target


VERSION = "own-rgb8-inventory-no-anchor-quality-v4"
ADMISSIBLE_ORIGINAL_STATUSES = {"certified_intermediate", "quality_rejected"}


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_equal_metric(left: float, right: float, name: str) -> None:
    if not math.isfinite(float(left)) or not math.isfinite(float(right)) or not math.isclose(float(left), float(right), rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(f"metric mismatch: {name}")


def audit_candidate(record: dict, config: dict, *, mesh: Path, mesh_sha256: str,
                    anchor_uv_sha256: str, input_faces: list, input_resolution: int,
                    asset_id: str = "isocharts_gargoyle") -> dict:
    """Retain original status; add independent admission and full reject reasons."""
    result = {"candidate_id": record.get("candidate_id"), "original_status": record.get("status"),
              "original_certified": record.get("certified"), "admissible_under_new_policy": False,
              "reject_reasons": [], "uv": record.get("uv"), "command": record.get("command"),
              "generator": record.get("generator"), "source_method_id": record.get("source_method_id")}
    reasons = result["reject_reasons"]
    if record.get("status") not in ADMISSIBLE_ORIGINAL_STATUSES:
        reasons.append(f"original status is not reusable: {record.get('status')}")
    if record.get("external_baseline_inputs") != [] or config.get("external_baseline_inputs") != []:
        reasons.append("external-input declaration missing or not empty")
    if not record.get("command") or not record.get("implementation_hashes"):
        reasons.append("missing command or implementation provenance")
    if config.get("asset") != asset_id:
        reasons.append(f"configuration asset is not {asset_id}")
    try:
        if Path(config["input_paths"]["mesh"]).resolve() != mesh or config["input_hashes"]["mesh"] != mesh_sha256:
            reasons.append("source mesh path/hash mismatch")
        source_path = Path(config["input_paths"]["source_uv"]).resolve()
        source_hash = sha256(source_path)
        if source_hash != config["input_hashes"]["source_uv"] or source_hash != record["source_uv_sha256"]:
            reasons.append("source UV hash/provenance mismatch")
        own_a_hash = record.get("anchor_uv_sha256", source_hash)
        if own_a_hash != anchor_uv_sha256:
            reasons.append("own A initialization lineage mismatch")
        if "anchor_uv" in config["input_paths"]:
            if sha256(Path(config["input_paths"]["anchor_uv"])) != anchor_uv_sha256:
                reasons.append("explicit anchor UV hash mismatch")
        result.update(source_uv=str(source_path), source_uv_sha256=source_hash,
                      source_A_uv_sha256=own_a_hash, implementation_hashes=record.get("implementation_hashes"))
        uv_path = Path(record["uv"]).resolve()
        if sha256(uv_path) != record["uv_sha256"]:
            reasons.append("candidate UV bytes hash mismatch")
        document = read(uv_path)
        if document.get("texture_retiling"):
            reasons.append("inventory expects ordinary source layouts, not retiled outputs")
        entries = sorted(document["faces"], key=lambda item: item["face"])
        if [entry["face"] for entry in entries] != list(range(len(input_faces))):
            reasons.append("physical face IDs are not complete and unique")
        width, height = int(document["atlas_width"]), int(document["atlas_height"])
        descriptor = document["stored_texture"]
        pixels = load_stored_texture(descriptor, np.asarray([entry["uv"] for entry in entries]), width, height)
        if record.get("stored_texture") != descriptor:
            reasons.append("manifest/document stored RGB8 descriptors differ")
        directory = uv_path.parent
        paths = {name: directory/f"{name}.json" for name in ("validity", "paper_metrics", "quality_metrics")}
        validity, paper, quality = (read(paths[name]) for name in ("validity", "paper_metrics", "quality_metrics"))
        if validity.get("valid") is not True:
            reasons.append("raw validity is not true")
        if (validity.get("triangle_count") != len(input_faces) or validity.get("atlas_width") != width
                or validity.get("atlas_height") != height):
            reasons.append("raw validity geometry counts/dimensions mismatch")
        l2, linf = float(paper["l2_stretch"]), float(paper["linf_stretch"])
        if not math.isfinite(l2) or l2 > 1.55+5e-5 or l2 < 0:
            reasons.append("raw L2 violates 1.55 + 5e-5")
        if not math.isfinite(linf) or linf > 3+5e-5 or linf < 0:
            reasons.append("raw Linf violates 3 + 5e-5")
        recalculated = l2_stretch(input_faces, document, input_resolution)
        for key in ("l2_stretch", "linf_stretch"):
            assert_equal_metric(paper[key], recalculated[key], f"raw/recomputed {key}")
            assert_equal_metric(paper[key], record[key], f"raw/manifest {key}")
        sae, flip = float(quality["sae"]["sae_rgb255"]), float(quality["flip"]["mean"])
        if not all(math.isfinite(value) and value >= 0 for value in (sae, flip)):
            reasons.append("raw quality metrics are not finite nonnegative numbers")
        assert_equal_metric(sae, record["sae_rgb255"], "SAE")
        assert_equal_metric(flip, record["flip_mean"], "FLIP")
        evaluation = config.get("evaluation", config.get("formal_evaluation", {}))
        if (quality["sae"]["sample_count"] != 200000 or evaluation.get("render_size") != 512
                or quality["flip"].get("pixels_per_degree") != 67):
            reasons.append("formal metric protocol is not the fixed 200k/512/67 protocol")
        reconstruction = quality["texture_reconstruction"]
        legacy_stored = ("stored_texture" not in reconstruction
                         and reconstruction.get("method") == "explicit hash-bound RGB8 output texture"
                         and reconstruction.get("evaluated_representation") == "encoded RGB8 texels")
        if reconstruction.get("stored_texture") != descriptor and not legacy_stored:
            reasons.append("raw quality was not evaluated on the exact bound RGB8 descriptor")
        result["quality_texture_binding_evidence"] = (
            "legacy explicit stored-RGB8 declaration plus decoded measured-atlas pixel identity"
            if legacy_stored else "exact stored-RGB8 descriptor plus decoded measured-atlas pixel identity")
        atlas = Path(quality["artifacts"]["atlas"])
        with Image.open(atlas) as image:
            if image.mode != "RGB" or image.size != (width, height) or not np.array_equal(np.asarray(image), np.rint(pixels*255).astype(np.uint8)):
                reasons.append("measured quality atlas RGB8 pixels differ from stored texture")
        storage = quality["storage"]
        if storage["output_texture_texels"] != width*height:
            reasons.append("raw texel allocation does not equal W*H")
        if storage["unique_covered_pixels"] != validity["unique_covered_pixels"]:
            reasons.append("raw validity and quality coverage disagree")
        result.update(uv_sha256=record["uv_sha256"], geometry_sha256=geometry_sha256(document),
                      stored_texture=descriptor, width=width, height=height,
                      output_texture_texels=width*height, unique_covered_pixels=storage["unique_covered_pixels"],
                      occupancy=storage["occupancy"], l2_stretch=l2, linf_stretch=linf,
                      sae_rgb255=sae, flip_mean=flip,
                      raw_artifacts={name: {"path": str(path), "sha256": sha256(path)} for name, path in paths.items()},
                      measured_atlas={"path": str(atlas), "sha256": sha256(atlas)},
                      relative_factor=record.get("relative_factor"), quantizer=record.get("quantizer"),
                      checkpoint=record.get("checkpoint", record.get("checkpoint_step")))
        result["evaluation_configuration_field"] = "evaluation" if "evaluation" in config else "formal_evaluation"
    except (OSError, KeyError, ValueError, TypeError) as error:
        reasons.append(f"artifact audit failed: {type(error).__name__}: {error}")
    result["admissible_under_new_policy"] = not reasons
    return result


def pareto_members(members: list[dict]) -> list[dict]:
    return [a for a in members if not any(
        b["sae_rgb255"] <= a["sae_rgb255"] and b["flip_mean"] <= a["flip_mean"]
        and (b["sae_rgb255"] < a["sae_rgb255"] or b["flip_mean"] < a["flip_mean"])
        for b in members)]


def group_geometry(records: list[dict]) -> list[dict]:
    groups: dict[str, list] = {}
    for record in records:
        if record["admissible_under_new_policy"]:
            groups.setdefault(record["geometry_sha256"], []).append(record)
    result = []
    for digest, members in groups.items():
        first = members[0]
        if len({(m["unique_covered_pixels"], m["width"], m["height"]) for m in members}) != 1:
            raise ValueError("Identical geometry has inconsistent raw coverage/dimensions")
        frontier = pareto_members(members)
        result.append({"geometry_sha256": digest, "width": first["width"], "height": first["height"],
                       "output_texture_texels": first["output_texture_texels"], "unique_covered_pixels": first["unique_covered_pixels"],
                       "member_ids": [m["candidate_id"] for m in members],
                       "quality_pareto_member_ids": [m["candidate_id"] for m in frontier],
                       "lowest_SAE_id": min(members, key=lambda m: (m["sae_rgb255"], m["flip_mean"], m["candidate_id"]))["candidate_id"],
                       "lowest_FLIP_id": min(members, key=lambda m: (m["flip_mean"], m["sae_rgb255"], m["candidate_id"]))["candidate_id"]})
    return sorted(result, key=lambda group: (group["unique_covered_pixels"], group["output_texture_texels"], group["geometry_sha256"]))


def source_representatives(records: list[dict], groups: list[dict], maximum: int = 2) -> list[dict]:
    """Same baseline-free source policy as the independent-size runner."""
    by_id = {record["candidate_id"]: record for record in records if record["admissible_under_new_policy"]}
    representatives = [min((by_id[item] for item in group["member_ids"]),
                           key=lambda r: (r["sae_rgb255"], r["flip_mean"], r["candidate_id"])) for group in groups]
    return sorted(representatives, key=lambda r: (r["unique_covered_pixels"], r["output_texture_texels"],
                                                   r["sae_rgb255"], r["flip_mean"], r["candidate_id"], r["geometry_sha256"]))[:maximum]


def build_inventory(*, fixed_path: Path, output: Path, asset_id: str,
                    manifest_paths: list[Path], scan_roots: list[Path] | None = None,
                    folder_filter: str = "explicit manifest paths") -> dict:
    output, fixed_path = output.resolve(), fixed_path.resolve()
    if output.exists():
        raise ValueError("New inventory directory required; no overwrite")
    fixed = read(fixed_path)
    if fixed.get("experiment", {}).get("standalone_no_external_oracles") is not True:
        raise ValueError("Own standalone lineage input required")
    asset = next(item for item in fixed["assets"] if item["id"] == asset_id)
    anchor = fixed_target(asset)
    anchor_uv = resolve_source_uv(fixed_path.parent/"assets"/asset["id"], anchor)
    if anchor_uv is None:
        raise ValueError("Own A source UV not found")
    mesh = Path(asset["mesh"]).resolve()
    mesh_hash, anchor_hash = sha256(mesh), sha256(anchor_uv)
    input_faces = load_obj_face_uvs(mesh)
    resolution = int(asset.get("input_resolution", 1024))
    configuration = {"version": VERSION, "asset": asset["id"], "external_baseline_inputs": [],
                     "fixed_lineage_path": str(fixed_path), "fixed_lineage_sha256": sha256(fixed_path),
                     "source_A_uv": str(anchor_uv), "source_A_uv_sha256": anchor_hash,
                     "mesh": str(mesh), "mesh_sha256": mesh_hash,
                     "source_A_is_initialization_lineage_only_not_a_quality_gate": True,
                     "admission": {"allowed_original_statuses": sorted(ADMISSIBLE_ORIGINAL_STATUSES),
                                   "raw_validity_required": True, "L2_max": 1.55+5e-5, "Linf_max": 3+5e-5,
                                   "SAE_and_FLIP": "finite and nonnegative; no own-A or competing-method ceiling",
                                   "stored_texture": "RGB8 PNG + exact bytes/geometry/dimensions + measured atlas pixel identity",
                                   "source": "own A lineage and physical mesh hashes match"},
                     "grouping": "exact normalized UV/dimensions geometry SHA; preserve every texture variant",
                     "ordering": "geometry groups by unique covered pixels, allocated texels, geometry SHA ascending",
                     "recommendation": "up to first three smallest-coverage groups, each lowest FLIP member (tie SAE then ID); not a selection gate",
                     "source_policy": "within geometry SAE/FLIP/ID; first two distinct geometries ordered covered/T/SAE/FLIP/ID/geometry SHA",
                     "scan_roots": [str(path.resolve()) for path in (scan_roots or [])], "folder_filter": folder_filter,
                     "source_manifests": [str(path.resolve()) for path in manifest_paths],
                     "fresh_CPP_certification_performed": False, "old_artifacts_modified": False,
                     "implementation_sha256": sha256(Path(__file__))}
    output.mkdir(parents=True, exist_ok=False)
    config_path = output/"configuration.json"
    config_path.write_text(json.dumps(configuration, indent=2), encoding="utf-8")
    (output/"inventory_implementation.py").write_bytes(Path(__file__).read_bytes())
    records, experiments = [], []
    for manifest_path in sorted({path.resolve() for path in manifest_paths}):
        directory = manifest_path.parent
        experiment_record = {"directory": str(directory), "manifest": str(manifest_path), "reject_reasons": []}
        experiments.append(experiment_record)
        try:
            manifest = read(manifest_path)
            config = read(Path(manifest["configuration"]))
            experiment_record["manifest_sha256"] = sha256(manifest_path)
            experiment_record["configuration"] = manifest["configuration"]
            experiment_record["configuration_sha256"] = manifest["configuration_sha256"]
            if manifest.get("completed") is not True:
                experiment_record["reject_reasons"].append("source experiment incomplete")
            if sha256(Path(manifest["configuration"])) != manifest["configuration_sha256"]:
                experiment_record["reject_reasons"].append("source configuration hash mismatch")
            if manifest.get("external_baseline_inputs") != []:
                experiment_record["reject_reasons"].append("manifest external inputs not explicitly empty")
            for record in manifest.get("candidates", []):
                audited = audit_candidate(record, config, mesh=mesh, mesh_sha256=mesh_hash,
                                          anchor_uv_sha256=anchor_hash, input_faces=input_faces, input_resolution=resolution,
                                          asset_id=asset_id)
                audited["reject_reasons"].extend(experiment_record["reject_reasons"])
                audited["admissible_under_new_policy"] = not audited["reject_reasons"]
                audited.update(source_manifest=str(manifest_path), source_manifest_sha256=experiment_record["manifest_sha256"],
                               source_configuration=manifest["configuration"], source_configuration_sha256=manifest["configuration_sha256"],
                               experiment=directory.name)
                records.append(audited)
        except (OSError, KeyError, ValueError, TypeError) as error:
            experiment_record["reject_reasons"].append(f"experiment unavailable: {type(error).__name__}: {error}")
    groups = group_geometry(records)
    # Check the immutable evidence again after the read-only scan.
    if sha256(mesh) != mesh_hash or sha256(anchor_uv) != anchor_hash or sha256(fixed_path) != configuration["fixed_lineage_sha256"]:
        raise RuntimeError("Lineage input changed during inventory")
    for experiment in experiments:
        if experiment.get("manifest_sha256") and sha256(Path(experiment["manifest"])) != experiment["manifest_sha256"]:
            raise RuntimeError("Source experiment changed during inventory")
    inventory = {"configuration": str(config_path), "configuration_sha256": sha256(config_path),
                 "asset": asset_id, "completed": True, "external_baseline_inputs": [], "all_source_manifests_unchanged": True,
                 "admitted_count": sum(r["admissible_under_new_policy"] for r in records),
                 "rejected_count": sum(not r["admissible_under_new_policy"] for r in records),
                 "reject_reason_counts": dict(Counter(reason for record in records for reason in record["reject_reasons"])),
                 "experiments": experiments, "candidates": records, "geometry_groups": groups,
                 "recommended_candidate_ids": [g["lowest_FLIP_id"] for g in groups[:3]],
                 "selected_source_ids": [r["candidate_id"] for r in source_representatives(records, groups)],
                 "source_shortfall": max(0, 2-len(groups)), "zero_source_asset": not groups}
    (output/"inventory.json").write_text(json.dumps(inventory, indent=2, allow_nan=False), encoding="utf-8")
    return inventory


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", default="isocharts_gargoyle")
    parser.add_argument("--fixed", type=Path, default=repository/"build/experiments/standalone_reconstruction_20261029/frozen_inputs/fixed.json")
    parser.add_argument("--roots", type=Path, nargs="+", default=[repository/"build/experiments/standalone_reconstruction_20261029",
                                                                repository/"build/experiments/standalone_round2_reconstruction_20261029"])
    parser.add_argument("--folder-glob", default="iso*")
    parser.add_argument("--manifests", type=Path, nargs="+", help="Explicit source manifests; overrides root/glob discovery")
    parser.add_argument("--output", type=Path, default=repository/"build/experiments/ifree/inventory")
    args = parser.parse_args()
    manifests = args.manifests if args.manifests is not None else [directory/"search_manifest.json"
        for root in args.roots for directory in sorted(root.resolve().glob(args.folder_glob)) if directory.is_dir()]
    inventory = build_inventory(fixed_path=args.fixed, output=args.output, asset_id=args.asset, manifest_paths=manifests,
                                scan_roots=args.roots, folder_filter=args.folder_glob if args.manifests is None else "explicit manifests")
    print(json.dumps({"asset": args.asset, "admitted": inventory["admitted_count"], "rejected": inventory["rejected_count"],
                      "geometry_groups": len(inventory["geometry_groups"]), "reject_reason_counts": inventory["reject_reason_counts"],
                      "recommendations": inventory["recommended_candidate_ids"]}, indent=2))


if __name__ == "__main__":
    main()
