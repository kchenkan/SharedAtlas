"""Package existing published scalar results; never execute an atlas method.

This maintainer utility reads the frozen study report and input-file metadata.
It writes only this release's data/ and results/ directories, never raw assets.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from PIL import Image


REPORT_REL = "build/experiments/paper_table2_fresh_box_20261101_v1/results.json"
REPORT_SHA = "35ec41aeef883c410f08d2580620c1730f03d919996c2c80e632c400ca113521"
PAPER_SHA = "51b6c2d07c7f97b1e47c3b1ed5895d3fbacd016ffa58d9445945e6acbf9988da"
METRICS = ["l2_stretch", "linf_stretch", "texture_texel_ratio", "texture_texels",
           "sae_rgb255", "flip_mean", "occupancy", "runtime_seconds", "peak_memory_mib"]
METHOD_NAMES = {"chameleon_reference": "Chameleon", "fastatlas_official_shader_port": "FastAtlas",
                "xatlas_official": "xatlas", "conditioned": "SharedAtlas",
                "standalone": "Standalone SharedAtlas", "core": "Core (uniform scale)",
                "adaptive": "+ Adaptive", "full": "Full SharedAtlas"}


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    release = Path(__file__).resolve().parents[1]
    if release != workspace / "project_release_20261101":
        raise ValueError("Expected this utility inside the declared workspace release directory")
    report_path = workspace / REPORT_REL
    paper_path = workspace / "paper/main.tex"
    if sha(report_path) != REPORT_SHA or sha(paper_path) != PAPER_SHA:
        raise ValueError("The declared final report or manuscript changed; do not silently rebind a release")
    report = read(report_path)
    if len(report["records"]) != 470:
        raise ValueError("Expected exactly the 470 final method/asset/mode records")

    root_pattern = re.compile(re.escape(str(workspace)).replace(r"\\", r"[\\/]+"), re.I)

    def clean(value):
        if isinstance(value, dict):
            return {clean(key): clean(item) for key, item in value.items()}
        if isinstance(value, list):
            return [clean(item) for item in value]
        if isinstance(value, str) and root_pattern.search(value):
            # repo: identifiers preserve provenance without publishing host paths.
            return root_pattern.sub("repo:", value).replace("\\", "/").replace("repo:/", "repo:")
        return value

    written: list[Path] = []

    def write(relative: str, value, *, markdown=False):
        target = (release / relative).resolve()
        if not any(target.is_relative_to(release / name) for name in ("data", "results")):
            raise ValueError("Export target is outside the two owned directories")
        text = value if markdown else json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        if re.search(r"(?i)(?<![a-z0-9_])[a-z]:[\\/]", text) or re.search(r"(?i)(?:/users/|/home/)", text):
            raise ValueError(f"Private absolute path remains in {relative}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if target.read_text(encoding="utf-8") != text:
                raise ValueError(f"An existing release file differs; refusing overwrite: {relative}")
            written.append(target)
            return
        with target.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
        written.append(target)

    meta = {"schema_version": 1, "release": "published-results-20261101",
            "source_report_artifact_id": "repo:" + REPORT_REL, "source_report_sha256": REPORT_SHA,
            "manuscript_artifact_id": "repo:paper/main.tex", "manuscript_sha256": PAPER_SHA,
            "path_policy": "repo: identifiers are provenance IDs in the study workspace, not bundled files",
            "method_runs_performed_by_export": 0,
            "scope": "Published 470-record report, fresh BoxCutter Standalone22, unchanged Sketchfab25 and current historical Table3; no unpublished follow-up ablation"}
    write("results/final_records.json", {"metadata": meta, "records": report["records"]})
    write("results/ablation_records.json", {"metadata": meta, "record_count": len(report["ablation_records"]),
          "quality_storage_only": True, "records": report["ablation_records"]})

    def ranks(rows, columns):
        result = {}
        for key in columns:
            tol = 5e-5 if key in ("l2_stretch", "linf_stretch") else 5e-7 if key == "flip_mean" else 1e-6 if key == "sae_rgb255" else 1e-12 if key in ("occupancy", "texture_texel_ratio") else 1e-9
            values = sorted((row for row in rows if isinstance(row.get(key), (int, float))),
                            key=lambda row: row[key], reverse=key == "occupancy")
            tiers = []
            for row in values:
                if not tiers or abs(row[key] - tiers[-1][0][key]) > tol:
                    tiers.append([])
                tiers[-1].append(row)
            result[key] = {"best_bold": [row["method"] for row in tiers[0]] if tiers else [],
                           "second_underline": [row["method"] for row in tiers[1]] if len(tiers) > 1 else [],
                           "absolute_tolerance": tol}
        return result

    for number, mode in ((1, "fixed-budget"), (2, "texture-size")):
        groups = deepcopy(report["tables"][mode])
        columns = [key for key in METRICS if not (mode == "fixed-budget" and key in ("texture_texels", "texture_texel_ratio"))]
        for group in groups.values():
            group["published_numeric_rankings"] = ranks(group["rows"], columns)
        write(f"results/table_{number}.json", {"metadata": meta, "table": number, "mode": mode,
              "method_display_names": METHOD_NAMES, "groups": groups,
              "ranking_policy": report["rank_policy"], "columns": METRICS})
    ablation = deepcopy(report["ablation_quality_storage_only"])
    for group in ablation.values():
        group["published_numeric_rankings"] = ranks(group["rows"], METRICS[:7])
    write("results/table_3.json", {"metadata": meta, "table": 3, "mode": "texture-size",
          "method_display_names": METHOD_NAMES, "groups": ablation, "published_columns": METRICS[:7],
          "cost_note": "Table3 compares quality/storage, not matched construction time. Core/Adaptive cost fields remain null; available Full costs do not supply a component-timing comparison."})
    counts = {}
    for mode in ("fixed-budget", "texture-size"):
        records = [row for row in report["records"] if row["mode"] == mode]
        counts[mode] = {"attempted": len(records), "accepted": sum(row["status"] == "ok" for row in records),
                        "complete_cost_records": sum(row["cost"].get("measurement_complete") is True for row in records),
                        "status_counts": dict(Counter(row["status"] for row in records))}
    write("results/summary.json", {"metadata": meta, "counts": counts, "historical_counts": report["counts"],
          "claims": report["claims"], "pairings": report["pairings"], "rank_policy": report["rank_policy"],
          "units": {"runtime": "seconds, wall-clock", "peak_memory": "MiB", "occupancy_and_texel_ratio": "fractions"},
          "stretch_reporting": "Tables clamp each per-asset stretch below at1 before averaging; raw record values are retained.",
          "timing_scope": "Raw input through actual saved RGB8 over the complete method process tree, including intrinsic candidate/quality/validation/search work. SharedAtlas includes all three fast-packer reference constructions and quality bounds. Independent common final QA/reporting is outside method time.",
          "recorded_construction_scopes": sorted({row["cost"].get("construction_scope", row["cost"].get("scope", "")) for row in report["records"]}),
          "missing_cost_policy": "Null is missing, never zero. Six failed texture-size xatlas records retain unavailable costs.",
          "selection_and_replacement_policy": report["selection_policy"]})

    sources = {}
    for row in report["records"]:
        key = row["dataset"], row["asset_id"]
        if key in sources and sources[key]["mesh"]["sha256"] != row["source"]["mesh"]["sha256"]:
            raise ValueError("A benchmark asset has conflicting source hashes")
        sources.setdefault(key, row["source"])
    if len(sources) != 47:
        raise ValueError("Expected exactly47 benchmark assets")
    inventory, datasets = [], {}
    for (dataset, asset), source in sorted(sources.items()):
        item = {"dataset": dataset, "asset_id": asset, "input_resolution": source["input_resolution"],
                "original_input_texture_texels": source["input_texture_texels"],
                "raw_asset_bundled": False, "redistribution_status": "not cleared by local asset-license evidence"}
        for role in ("mesh", "source_texture"):
            if role not in source:
                continue
            path = Path(source[role]["path"])
            item[role] = {"artifact_id": clean(str(path)), "sha256": source[role]["sha256"],
                          "bytes": path.stat().st_size, "hash_source": "existing audited report; not rehashed during packaging"}
            if role == "source_texture":
                # Header inspection only: some upstream JPEGs retain a .png
                # prepared filename while their original bytes stay unchanged.
                with Image.open(path) as texture:
                    item[role]["prepared_dimensions_px"] = list(texture.size)
                    item[role]["image_format"] = texture.format
        metadata_path = Path(source["mesh"]["path"]).with_name("metadata.json")
        if metadata_path.is_file():
            item["preparation_metadata"] = clean(read(metadata_path))
            item["preparation_metadata_artifact_id"] = clean(str(metadata_path))
        else:
            item["source_signal"] = "analytic object-space RGB diagnostic; no source bitmap"
        inventory.append(item)
    for dataset in ("boxcutter67", "sketchfab64"):
        group = [item for item in inventory if item["dataset"] == dataset]
        mesh_bytes = sum(item["mesh"]["bytes"] for item in group)
        textures = [item["source_texture"] for item in group if "source_texture" in item]
        texture_bytes = sum(item["bytes"] for item in textures)
        datasets[dataset] = {"assets": len(group), "mesh_bytes": mesh_bytes,
                             "texture_count": len(textures), "texture_bytes": texture_bytes,
                             "total_primary_input_bytes": mesh_bytes + texture_bytes}
    configs = {dataset: read(workspace / ("configs/boxcutter67.json" if dataset == "boxcutter67" else "configs/sketchfab64.json")) for dataset in datasets}
    archive_sources = {dataset: {"archive_artifact_id": clean(config["source_archive"]),
                                "archive_sha256": config["source_archive_sha256"],
                                "upstream_full_corpus_assets": 67 if dataset == "boxcutter67" else 64}
                       for dataset, config in configs.items()}
    write("data/asset_inventory.json", {"schema_version": 1, "benchmark_assets": 47,
          "mesh_files": 47, "source_texture_files": 25, "raw_assets_included": False,
          "file_size_source": "local filesystem metadata only; no new raw-content hash scan",
          "datasets": datasets, "source_archives": archive_sources, "assets": inventory})
    links_path = workspace / "data/external/knodt_gao_sketchfab64/official_raw/sketchfab_dataset/links.txt"
    links = [line.strip() for line in links_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    write("data/upstream_sources.json", {"schema_version": 1, "raw_assets_included": False,
          "papers": [{"dataset": "boxcutter67", "title": "Box Cutter: Atlas Refinement for Efficient Packing via Void Elimination", "url": "https://doi.org/10.1145/3197517.3201328"},
                     {"dataset": "sketchfab64", "title": "Texture Size Reduction Through Symmetric Overlap and Texture Carving", "url": "https://doi.org/10.1145/3714408"}],
          "sketchfab_collection_links": links, "links_scope": "Existing upstream links.txt covers the full64-model collection, not just the25 evaluated assets; it is not a license/creator manifest.",
          "license_evidence": {"boxcutter_models": "Results archive README credits source parameterizations but states no blanket model license.",
                               "boxcutter_software": "A separate MIT notice covers the BoxCutter executable/software and documentation; it is not treated as a license for all source meshes.",
                               "sketchfab_models": "No license or attribution file is present in the acquired supplement archive. Prepared metadata records source hashes and normalization, not per-asset license grants.",
                               "policy": "Obtain each dataset from its original source and retain applicable creator attribution and license terms. No third-party mesh/texture redistribution is included here."}})
    write("data/README.md", """# Benchmark data manifest

This public package includes **no third-party raw meshes or textures**. It contains a 47-asset manifest with existing audited SHA-256 hashes, preparation metadata, and acquisition references. The small synthetic examples in `examples/` are separate from these benchmark assets.

## Amount and representation

The measured benchmark uses 22 BoxCutter meshes and 25 Sketchfab meshes plus 25 prepared albedo image files: 72 primary files, 86,008,160 bytes (82.02 MiB). BoxCutter contributes 14,582,455 bytes; Sketchfab contributes 71,425,705 bytes. These are filesystem sizes, not new experimental measurements or a new hash audit. Image headers identify 18 PNG and 7 JPEG files; all prepared names end in `.png`, but original byte encoding and hashes are preserved.

The manifest describes the **actual prepared inputs**. Sketchfab preparation preserves surface/UV correspondence while triangulating polygons; nonsquare images are embedded in a square reference with corresponding UV scaling. The storage denominator remains the original image width times height. BoxCutter uses an analytic object-space RGB diagnostic signal rather than production albedo.

## Acquire locally

1. Follow the original paper/supplement links in `upstream_sources.json`. Obtain `BoxCutter_Results.zip` and the Knodt–Gao `tog-24-0100-File003.zip` supplement under their applicable terms. Expected archive hashes are in `asset_inventory.json`.
2. Retain upstream notices and confirm asset-specific redistribution/attribution requirements. The separate BoxCutter software MIT notice is not a blanket model-data license. The acquired Sketchfab supplement has source links but no per-asset license manifest.
3. Run the bundled deterministic preparation utilities as shown below, then select the 47 asset IDs listed in the manifest. The upstream collections contain 67 and 64 models respectively; this published benchmark uses their 22 and 25 source-valid inputs.
4. Match the prepared mesh/texture hashes and original texel denominators in the manifest before comparing results.

`repo:` values are stable provenance identifiers from the study workspace, not bundled downloads or private absolute paths. No license for third-party assets is inferred or assigned by this release.

## Prepare the acquired archives

From the release root, with the Python dependencies in `../code_docs/REPRODUCTION.md` installed, place the two acquired archives at the corresponding locations under `local_inputs/data/external/`. The following commands prepare inputs under the same `data/...` paths used by the manifest. They create local data and preparation configuration files; they do not run atlas experiments. Use a new local preparation directory rather than overwriting existing inputs.

```powershell
python code/python/tools/prepare_boxcutter67.py --archive ./local_inputs/data/external/boxcutter/BoxCutter_Results.zip --output ./local_inputs/data/external/boxcutter/prepared --config ./local_inputs/configs/boxcutter67.json
python code/python/tools/prepare_sketchfab64.py --archive ./local_inputs/data/external/knodt_gao_sketchfab64/tog-24-0100-File003.zip --raw-root ./local_inputs/data/external/knodt_gao_sketchfab64/official_raw --output ./local_inputs/data/external/knodt_gao_sketchfab64/prepared --config ./local_inputs/configs/sketchfab64.json
```

## Prepare a NEW experiment plan

`prepare_experiments.py` is a standard-library-only command generator for the two released methods and two modes. It does not execute algorithms or QA. It validates the 47-entry inventory and, only with explicit `--check-inputs`, reads and hashes the selected prepared meshes/albedo files. `--input-root` is the directory containing `data/...`; it is not the `prepared/` directory itself. Omit `--dataset` to plan all 47 assets, or select `boxcutter67` / `sketchfab64`.

```powershell
python data/prepare_experiments.py --input-root ./local_inputs --method conditioned --mode fixed-budget --executable ./code/build_release/sharedatlas_eval.exe --output-root ./new_runs/conditioned_fixed --check-inputs
python data/prepare_experiments.py --input-root ./local_inputs --method standalone --mode texture-size --dataset boxcutter67 --executable ./code/build_release/sharedatlas_eval.exe --output-root ./new_runs/standalone_size_box --check-inputs
```

Each NEW output root receives `jobs.json`, an execution README, `run_algorithms.ps1`, and `run_verification.ps1`. Review them before explicitly invoking either script. The first script records all serial construction attempts, including failures, before writing an all-algorithms-terminated barrier. The second refuses to run without that barrier, performs separate actual-output QA, and never retries construction. Keep all failed/incomplete attempts and distinguish attempted, feasible, and measured counts before computing aggregates. These release adapters/scripts have source-level review only; no smoke test or experiment was run while preparing this package.

The declared watchdog is 21,600 seconds for fixed budget and 600 seconds for texture size. Original Standalone texture-size construction native calls retain their no-watchdog policy; its 600-second setting governs independent QA. No automatic three-pixel fallback or historical-result replay is enabled. The generated runs form a new batch and do not overwrite the published JSON results.
""", markdown=True)
    write("results/README.md", """# Published results

These JSON files describe the published manuscript snapshot, including the fresh 22-asset BoxCutter texture-size Standalone study. The 25 Sketchfab Standalone results and every other method/mode remain unchanged. The ongoing/unpublished follow-up ablation is not substituted for the current Table 3.

| File | Contents |
| --- | --- |
| `final_records.json` | All 470 final model/method/mode records, with actual-output hashes, quality, storage, whole-method cost, provenance IDs, failures, and missing values |
| `table_1.json` | Fixed-budget table, full-precision means, attempted/accepted/measured counts, and presentation ranks |
| `table_2.json` | Texture-size table, including the fresh BoxCutter Standalone22 row |
| `table_3.json` | Current matched-initialization ablation: 22 BoxCutter and 24 Sketchfab assets; published quality/storage columns only |
| `ablation_records.json` | All 138 records underlying that Table 3 |
| `summary.json` | Counts, ratio-of-summed-texels claims, same-asset pairings, timing scope and historical-attempt counts |

## Snapshot

- Fixed-budget: 235 final attempts, 226 accepted outputs, 235 complete cost records; 240 original/supplemental historical attempts remain represented by their provenance/counts.
- Texture-size: 235 final attempts, 229 accepted outputs and complete output-cost records. Six xatlas failures retain unavailable costs as `null`, not zero.
- The main method has 44 accepted fixed-budget outputs and 47 accepted texture-size outputs. SawSword is the sole accepted three-texel fallback; other accepted outputs use four-texel gutters.
- Main texture-size reduction: 30.03% in total. Standalone: 31.51% on BoxCutter, 23.20% on Sketchfab, 25.76% in total. These are ratios of summed actual texels against the same per-asset smallest accepted fast-packer atlases, not averages of dataset percentages.

## Interpretation

Raw records retain their original numerical values; the paper clamps each per-asset stretch below at 1 before averaging. Occupancy and texel ratio are fractions in JSON. Runtime is elapsed seconds; memory is MiB. `valid_n` means accepted under that method/mode's applicable checks. Different-n numerical table rankings are presentation rankings, not paired-cohort evidence; pairings identify the actual common assets/cohorts.

Whole-method timing runs from raw input to actual saved RGB8 across the process tree and includes intrinsic candidate generation, decision-quality evaluation, packing, validation, and selection. The main method also includes all three fast-packer reference constructions and their quality bounds. Independent common final verification/reporting is outside the method clock. Both texture-size Standalone datasets use fresh own-layout generation and fitting; no historical BoxCutter proposal-discovery cost is attached to the new outputs.

Table 3 does not provide a matched component-cost comparison: Core/Adaptive complete-method times are unavailable and remain `null`. Available Full times must not be reinterpreted as isolated component timings. All original frozen studies remain unchanged; these exports select the already-approved final records rather than rerunning any algorithm.

All `repo:` values are sanitized provenance IDs, not promises that the corresponding raw data, generated atlases, native binaries, or private archived logs are bundled. Third-party benchmark acquisition/rights information is in `../data/README.md`. No source-code or third-party asset license is created by these data exports.
""", markdown=True)
    manifest = {"schema_version": 1, "metadata": meta,
                "export_utility": {"path": "results/prepare_exports.py", "sha256": sha(Path(__file__)),
                                   "bytes": Path(__file__).stat().st_size},
                "plan_utility": {"path": "data/prepare_experiments.py", "sha256": sha(release / "data/prepare_experiments.py"),
                                 "bytes": (release / "data/prepare_experiments.py").stat().st_size,
                                 "validation_status": "source review only; no plan execution, test, algorithm, or QA run"},
                "files": [{"path": path.relative_to(release).as_posix(), "bytes": path.stat().st_size,
                           "sha256": sha(path)} for path in written],
                "raw_assets_copied": 0, "native_or_method_runs": 0}
    write("results/export_manifest.json", manifest)
    print(json.dumps({"export_files": len(written), "bytes": sum(path.stat().st_size for path in written),
                      "final_records": 470, "benchmark_assets": 47, "raw_assets_copied": 0}))


if __name__ == "__main__":
    main()
