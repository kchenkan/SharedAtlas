"""Publish an immutable cohort index after strict legacy RGB8 schema review."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from tools.inventory_standalone_reconstruction_sources import VERSION, build_inventory, read, sha256


LEGACY_DESCRIPTOR_REASON = "raw quality was not evaluated on the exact bound RGB8 descriptor"


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=repository/"build/experiments/n22/inventory/index.json")
    args = parser.parse_args()
    index_path = args.index.resolve()
    old_index, old_hash = read(index_path), sha256(index_path)
    if old_index.get("completed") is not True or old_index.get("external_baseline_inputs") != []:
        raise ValueError("A completed own-only initial cohort index is required")
    final_path = index_path.parent/"index_final.json"
    config_path = index_path.parent/"finalization_configuration.json"
    if final_path.exists() or config_path.exists():
        raise ValueError("Finalization artifacts already exist; refusing overwrite")
    fixed_path = Path(old_index["fixed"])
    if sha256(fixed_path) != old_index["fixed_sha256"]:
        raise ValueError("Frozen lineage input changed")
    final = copy.deepcopy(old_index)
    revised = []
    for entry in final["assets"]:
        path = Path(entry["inventory"])
        if sha256(path) != entry["inventory_sha256"]:
            raise ValueError(f"Initial asset inventory changed: {entry['id']}")
        inventory = read(path)
        affected = [r["candidate_id"] for r in inventory["candidates"] if LEGACY_DESCRIPTOR_REASON in r["reject_reasons"]]
        if not affected:
            continue
        revision_dir = path.parent/"revision_legacy"
        updated = build_inventory(fixed_path=fixed_path, output=revision_dir, asset_id=entry["id"],
                                  manifest_paths=[Path(value) for value in entry["source_manifests"]])
        revised.append({"asset": entry["id"], "original_inventory": str(path), "original_inventory_sha256": sha256(path),
                        "revised_inventory": str(revision_dir/"inventory.json"),
                        "revised_inventory_sha256": sha256(revision_dir/"inventory.json"),
                        "reviewed_candidate_ids": affected, "old_selected_source_ids": entry["selected_source_ids"],
                        "new_selected_source_ids": updated["selected_source_ids"],
                        "rejection_reasons_after_review": updated["reject_reason_counts"]})
        entry.update(inventory=str(revision_dir/"inventory.json"), inventory_sha256=sha256(revision_dir/"inventory.json"),
                     status="ready" if updated["selected_source_ids"] else "no_sources",
                     admitted_count=updated["admitted_count"], rejected_count=updated["rejected_count"],
                     geometry_group_count=len(updated["geometry_groups"]), selected_source_ids=updated["selected_source_ids"],
                     source_shortfall=updated["source_shortfall"], reject_reason_counts=updated["reject_reason_counts"],
                     legacy_schema_review_completed=True)
    if sha256(index_path) != old_hash:
        raise RuntimeError("Original index changed while finalizing")
    configuration = {"version": VERSION, "prior_index": str(index_path), "prior_index_sha256": old_hash,
                     "legacy_compatibility": "Only absent descriptor plus exact explicit hash-bound RGB8 method/encoded RGB8 representation and byte-equivalent decoded measured atlas pixels",
                     "existing_descriptor_mismatch_is_never_accepted": True,
                     "old_artifacts_and_indices_modified": False, "external_baseline_inputs": [],
                     "implementation_sha256": sha256(Path(__file__)),
                     "inventory_implementation_sha256": sha256(repository/"python/tools/inventory_standalone_reconstruction_sources.py"),
                     "revisions": revised}
    config_path.write_text(json.dumps(configuration, indent=2), encoding="utf-8")
    final.update(finalized=True, finalized_configuration=str(config_path), finalized_configuration_sha256=sha256(config_path),
                 original_index=str(index_path), original_index_sha256=old_hash,
                 ready_count=sum(entry["status"] == "ready" for entry in final["assets"]),
                 no_source_or_failed_assets=[entry["id"] for entry in final["assets"] if entry["status"] != "ready"])
    final_path.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(json.dumps({"finalized_index": str(final_path), "sha256": sha256(final_path),
                      "ready_count": final["ready_count"], "revised_assets": [row["asset"] for row in revised],
                      "admitted_count": sum(entry.get("admitted_count", 0) for entry in final["assets"]),
                      "rejected_count": sum(entry.get("rejected_count", 0) for entry in final["assets"])}, indent=2))


if __name__ == "__main__":
    main()
