"""Build independent, no-own-A-quality inventories for every fixed BoxCutter asset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from tools.inventory_standalone_reconstruction_sources import build_inventory, read, sha256


VERSION = "no-anchor-quality-full-boxcutter-inventory-v1"


def fixed_cohort_ids(cohort: dict, fixed: dict) -> list[str]:
    declared = next(dataset for dataset in cohort["datasets"] if dataset["id"] == "boxcutter67")["source_valid_assets"]
    observed = [asset["id"] for asset in fixed["assets"] if asset.get("input_validity", {}).get("valid") is True]
    if len(declared) != 22 or len(set(declared)) != 22 or set(declared) != set(observed):
        raise ValueError("Frozen 22-model source-valid cohort does not match fixed input validity")
    return sorted(declared)


def discover_sources(specifications: list[tuple[Path, str]]) -> tuple[dict[str, list[Path]], list[dict]]:
    grouped: dict[str, list[Path]] = {}
    reports = []
    manifests = sorted({path.resolve() for root, pattern in specifications for path in root.glob(pattern) if path.is_file()})
    for manifest_path in manifests:
        report = {"manifest": str(manifest_path), "manifest_sha256": sha256(manifest_path)}
        reports.append(report)
        try:
            manifest = read(manifest_path)
            configuration_path = Path(manifest["configuration"]).resolve()
            configuration = read(configuration_path)
            asset = configuration["asset"]
            if not isinstance(asset, str) or not asset:
                raise ValueError("Missing explicit asset ID in source configuration")
            report.update(asset=asset, configuration=str(configuration_path),
                          configuration_sha256=sha256(configuration_path), completed=manifest.get("completed"),
                          candidate_count=len(manifest.get("candidates", [])))
            # Full completion/provenance checks happen per asset; incomplete
            # sources remain in the audit instead of silently disappearing.
            grouped.setdefault(asset, []).append(manifest_path)
        except (OSError, KeyError, ValueError, TypeError) as error:
            report["discovery_error"] = f"{type(error).__name__}: {error}"
    return grouped, reports


def save_index(path: Path, index: dict) -> None:
    temporary = path.with_suffix(".pending.json")
    temporary.write_text(json.dumps(index, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-config", type=Path, default=repository/"configs/standalone_corpora_v1.json")
    parser.add_argument("--fixed", type=Path, default=repository/"build/experiments/standalone_corpora_v1/boxcutter67/fixed_1024/dataset_results.json")
    parser.add_argument("--output", type=Path, default=repository/"build/experiments/n22/inventory")
    args = parser.parse_args()
    output, fixed_path, cohort_path = args.output.resolve(), args.fixed.resolve(), args.cohort_config.resolve()
    if output.exists():
        parser.error("A new inventory directory is required; old outputs are never overwritten")
    asset_ids = fixed_cohort_ids(read(cohort_path), read(fixed_path))
    specifications = [
        (repository/"build/experiments/standalone_reconstruction_20261029", "*/search_manifest.json"),
        (repository/"build/experiments/standalone_round2_reconstruction_20261029", "*/search_manifest.json"),
        (repository/"build/experiments/standalone_remaining17_20261029/asset_runs", "*/reconstruction/*/search_manifest.json"),
        (repository/"build/experiments/r17w", "*/generation/*/search_manifest.json"),
    ]
    sources, discovery = discover_sources(specifications)
    configuration = {"version": VERSION, "cohort": "all 22 source-valid BoxCutter models, IDs sorted",
                     "asset_ids": asset_ids, "fixed": str(fixed_path), "fixed_sha256": sha256(fixed_path),
                     "cohort_config": str(cohort_path), "cohort_config_sha256": sha256(cohort_path),
                     "source_specifications": [{"root": str(root), "glob": pattern} for root, pattern in specifications],
                     "source_policy": "covered/T/SAE/FLIP/ID, first two distinct geometry hashes; one allowed and zero explicitly reported",
                     "own_A_role": "initialization lineage only, never a quality ceiling",
                     "external_baseline_inputs": [], "implementation_sha256": sha256(Path(__file__)),
                     "inventory_implementation_sha256": sha256(repository/"python/tools/inventory_standalone_reconstruction_sources.py")}
    output.mkdir(parents=True, exist_ok=False)
    config_path = output/"cohort_configuration.json"
    config_path.write_text(json.dumps(configuration, indent=2), encoding="utf-8")
    (output/"source_discovery.json").write_text(json.dumps(discovery, indent=2), encoding="utf-8")
    (output/"cohort_implementation.py").write_bytes(Path(__file__).read_bytes())
    index = {"version": VERSION, "configuration": str(config_path), "configuration_sha256": sha256(config_path),
             "completed": False, "fixed": str(fixed_path), "fixed_sha256": configuration["fixed_sha256"],
             "external_baseline_inputs": [], "asset_count": len(asset_ids),
             "assets": [{"index": i, "short_index": f"{i:02d}", "id": asset,
                         "inventory": str(output/f"{i:02d}"/"inventory.json"),
                         "source_manifests": [str(path) for path in sources.get(asset, [])], "status": "pending"}
                        for i, asset in enumerate(asset_ids)]}
    index_path = output/"index.json"
    save_index(index_path, index)
    started = time.perf_counter()
    for entry in index["assets"]:
        begin = time.perf_counter()
        entry["status"] = "auditing"
        save_index(index_path, index)
        print(f"{entry['short_index']} {entry['id']}: audit {len(entry['source_manifests'])} source experiments", flush=True)
        try:
            inventory = build_inventory(fixed_path=fixed_path, output=output/entry["short_index"], asset_id=entry["id"],
                                        manifest_paths=sources.get(entry["id"], []))
            entry.update(status="ready" if inventory["selected_source_ids"] else "no_sources",
                         inventory_sha256=sha256(Path(entry["inventory"])), admitted_count=inventory["admitted_count"],
                         rejected_count=inventory["rejected_count"], geometry_group_count=len(inventory["geometry_groups"]),
                         selected_source_ids=inventory["selected_source_ids"], source_shortfall=inventory["source_shortfall"],
                         reject_reason_counts=inventory["reject_reason_counts"])
        except Exception as error:
            entry.update(status="audit_failed", error=f"{type(error).__name__}: {error}")
        entry["seconds"] = time.perf_counter()-begin
        index["elapsed_seconds"] = time.perf_counter()-started
        save_index(index_path, index)
        print(f"{entry['short_index']} {entry['id']}: {entry['status']} admitted={entry.get('admitted_count')} rejected={entry.get('rejected_count')}", flush=True)
    if sha256(fixed_path) != configuration["fixed_sha256"] or sha256(cohort_path) != configuration["cohort_config_sha256"]:
        raise RuntimeError("Frozen cohort/fixed inputs changed")
    index.update(completed=True, ready_count=sum(entry["status"] == "ready" for entry in index["assets"]),
                 no_source_or_failed_assets=[entry["id"] for entry in index["assets"] if entry["status"] != "ready"])
    save_index(index_path, index)
    print(f"complete: {index_path}; ready {index['ready_count']}/{len(asset_ids)}", flush=True)


if __name__ == "__main__":
    main()
