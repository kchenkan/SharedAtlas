"""Small standalone development harness with a separate post-hoc comparison.

prepare/clone/merge/analyze/freeze never open an external baseline result. Existing artifacts
remain read-only references; only the new experiment directory receives writes.
This is a development experiment, not a retrospectively declared held-out test.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean
import subprocess
import sys
from typing import Any

from sharedatlas.standalone_analysis import audit_standalone, selected_rows


BASELINES = (
    ("chameleon_reference", "Chameleon CPU"),
    ("fastatlas_official_shader_port", "FastAtlas shader CPU"),
    ("xatlas_official", "xatlas official"),
)
METRICS = (
    ("l2_stretch", "L2", "lower", 5e-5),
    ("linf_stretch", "Linf", "lower", 5e-5),
    ("texture_texel_ratio", "Texel ratio", "lower", 1e-12),
    ("texture_texels", "Mean texels", "lower", 0.0),
    ("sae_rgb255", "SAE", "lower", 1e-6),
    ("flip_mean", "FLIP", "lower", 5e-7),
    ("occupancy", "Occupancy", "higher", 1e-12),
    ("runtime_seconds", "Runtime (s)", "lower", 1e-12),
    ("peak_memory_mb", "Peak MB", "lower", 1e-12),
)
PROTECTED = tuple(key for key, _, _, _ in METRICS[:-2])
QUALITY_ARTIFACTS = (
    ("atlas", "quality_atlas.png"),
    ("reference_render", "quality_reference_render.png"),
    ("test_render", "quality_test_render.png"),
    ("flip_error_map", "quality_flip_error.png"),
)
MERGE_PROTOCOL_FIELDS = (
    "protocol", "dataset_id", "input_mode", "input_resolution", "gutter_px",
    "max_paper_l2", "max_paper_linf", "sae_samples", "quality_render_size",
    "maximum_output_dimension", "maximum_output_texels", "maximum_chart_texel_scale",
    "maximum_texture_scale", "allow_upsampling", "standalone_quality_target",
    "standalone_no_external_oracles",
)


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_new(path: Path, value: Any) -> None:
    # Exclusive creation prevents an accidental repeat from overwriting results.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def select_small_ids(assets: list[dict[str, Any]]) -> list[str]:
    valid = [a for a in assets if a.get("input_validity", {}).get("valid") is True]
    counts = sorted({int(a["input_validity"]["chart_count"]) for a in valid})
    if len(counts) < 3:
        raise ValueError("At least three distinct source chart counts are required")
    chosen = (counts[0], counts[(len(counts) - 1) // 2], counts[-1])
    return [
        min(str(a["id"]) for a in valid if int(a["input_validity"]["chart_count"]) == n)
        for n in chosen
    ]


def configured_small_ids(
    assets: list[dict[str, Any]], config: dict[str, Any],
) -> tuple[list[str], dict[str, Any]]:
    """Select only from declared IDs and input topology, never output metrics."""
    expected = config["expected_assets"]
    if not expected or len(set(expected)) != len(expected):
        raise ValueError("Expected assets must be a nonempty unique list")
    valid = {a["id"]: a for a in assets if a.get("input_validity", {}).get("valid") is True}
    if any(asset_id not in valid for asset_id in expected):
        raise ValueError("Every declared asset must have a valid source input")
    selection = config.get("selection", {"mode": "legacy_three"})
    mode = selection.get("mode")
    evidence: dict[str, Any] = {"mode": mode, "uses_output_metrics": False}
    if mode == "legacy_three":
        ids = select_small_ids(assets)
    elif mode == "explicit_assets":
        if not str(config.get("selection_rule", "")).strip():
            raise ValueError("Explicit assets require a predeclared selection_rule")
        ids = list(expected)
    elif mode == "retain_and_source_chart_quantiles":
        retained = selection.get("retained_assets", [])
        if (not retained or len(set(retained)) != len(retained)
                or any(asset_id not in valid for asset_id in retained)):
            raise ValueError("Retained assets must be unique valid source inputs")
        retained_counts = {int(valid[asset_id]["input_validity"]["chart_count"]) for asset_id in retained}
        counts = sorted({int(a["input_validity"]["chart_count"]) for a in valid.values()} - retained_counts)
        quantiles = selection.get("remaining_distinct_count_quantiles", [])
        if (not counts or not quantiles
                or any(not isinstance(q, (float, int)) or not 0 < q <= 1 for q in quantiles)):
            raise ValueError("Source-chart quantiles require remaining strata and values in (0, 1]")
        # Nearest-rank empirical quantiles. Unlike floor(q*(n-1)), this also
        # selects the two different strata when only two remain.
        additions = []
        for quantile in quantiles:
            index = math.ceil(float(quantile) * len(counts)) - 1
            chart_count = counts[index]
            ties = sorted(asset_id for asset_id, a in valid.items()
                          if int(a["input_validity"]["chart_count"]) == chart_count)
            additions.append({"quantile": quantile, "zero_based_index": index,
                              "source_chart_count": chart_count, "tied_asset_ids": ties,
                              "selected_asset_id": ties[0]})
        ids = [*retained, *(entry["selected_asset_id"] for entry in additions)]
        if len(set(ids)) != len(ids):
            raise ValueError("Declared source-chart quantiles select duplicate strata")
        evidence.update({"retained_assets": retained, "excluded_retained_chart_counts": sorted(retained_counts),
                         "remaining_distinct_chart_counts": counts,
                         "quantile_rule": "ceil(q * number_of_remaining_distinct_counts) - 1",
                         "tie_rule": "asset_id_ascending", "additions": additions})
    else:
        raise ValueError(f"Unknown input selection mode: {mode}")
    if ids != expected:
        raise ValueError(f"Input-only selection changed: {ids}")
    evidence["selected_assets"] = list(ids)
    return ids, evidence


def primary(asset: dict[str, Any]) -> dict[str, Any]:
    match = [m for m in asset.get("methods", []) if m["id"] == asset.get("primary_sharedatlas_method_id")]
    if len(match) != 1 or match[0].get("status") != "ok":
        raise ValueError(f"{asset['id']}: missing unique valid current own anchor")
    return match[0]


def validate_independent(document: dict[str, Any]) -> None:
    if document.get("experiment", {}).get("standalone_no_external_oracles") is not True:
        raise ValueError("Input is not a standalone experiment")
    forbidden = {name for name, _ in BASELINES} | {"tabi_cpu_port", "tabi_inspired_proxy"}
    for asset in document.get("assets", []):
        for method in asset.get("methods", []):
            if method.get("id") in forbidden or method.get("standalone_no_external_oracle") is not True:
                raise ValueError(f"{asset['id']}: external or unmarked candidate {method.get('id')}")


def subset(document: dict[str, Any], ids: list[str]) -> dict[str, Any]:
    result = copy.deepcopy(document)
    by_id = {a["id"]: a for a in result["assets"]}
    result["assets"] = [by_id[asset_id] for asset_id in ids]
    if isinstance(result.get("config", {}).get("assets"), list):
        result["config"]["assets"] = [a for a in result["config"]["assets"] if a["id"] in ids]
    validate_independent(result)
    return result


def add_current_anchors(fixed: dict[str, Any], compact: dict[str, Any]) -> list[str]:
    """Keep the exact current anchor as a non-reduction option, without relabeling."""
    current = {a["id"]: a for a in fixed["assets"]}
    added = []
    for asset in compact["assets"]:
        anchor = primary(current[asset["id"]])
        # Fixed and compact runs may reuse an algorithm ID for different
        # operating points. An already materialized anchor has its own alias;
        # retain it verbatim when its provenance and measurements agree.
        represented = False
        current_path = Path(str(anchor.get("provenance", "")))
        for existing in asset["methods"]:
            old_path = Path(str(existing.get("provenance", "")))
            same = old_path == current_path or (
                old_path.is_file() and current_path.is_file()
                and digest(old_path) == digest(current_path)
            )
            if same and all(existing.get(key) == anchor.get(key) for key, _, _, _ in METRICS[:-2]):
                represented = True
                break
        if represented:
            continue
        matches = [m for m in asset["methods"] if m["id"] == anchor["id"]]
        if matches:
            same_provenance = False
            if len(matches) == 1:
                old_path = Path(str(matches[0].get("provenance", "")))
                current_path = Path(str(anchor.get("provenance", "")))
                same_provenance = old_path == current_path or (
                    old_path.is_file() and current_path.is_file()
                    and digest(old_path) == digest(current_path)
                )
            if not same_provenance:
                raise ValueError(f"{asset['id']}: same anchor ID has conflicting provenance")
            for key, _, _, _ in METRICS[:-2]:
                if matches[0].get(key) != anchor.get(key):
                    raise ValueError(f"{asset['id']}: same anchor ID has conflicting {key}")
        else:
            asset["methods"].append(copy.deepcopy(anchor))
            added.append(asset["id"])
    return added


def quality_passes(row: dict[str, Any] | None, anchor: dict[str, Any], constraints: dict[str, Any]) -> bool:
    if not row or row.get("status") != "ok":
        return False
    required = ("l2_stretch", "linf_stretch", "sae_rgb255", "flip_mean")
    if any(key not in row or not math.isfinite(float(row[key])) for key in required):
        return False
    tolerance = float(constraints["sander_tolerance"])
    return (
        float(row["l2_stretch"]) <= float(constraints["maximum_sander_l2"]) + tolerance
        and float(row["linf_stretch"]) <= float(constraints["maximum_sander_linf"]) + tolerance
        and float(row["sae_rgb255"]) <= float(anchor["sae_rgb255"]) + float(constraints["maximum_sae_increase_rgb255"])
        and float(row["flip_mean"]) <= float(anchor["flip_mean"]) + float(constraints["maximum_flip_increase"])
    )


def prepare_experiment(repository: Path, config_path: Path, output: Path | None = None) -> Path:
    config = load(config_path)
    if config.get("external_oracles_during_generation_or_selection") != []:
        raise ValueError("Configuration declares external optimization inputs")
    root = (output or repository / config["output_root"]).resolve()
    allowed = (repository / "build" / "experiments").resolve()
    if not root.is_relative_to(allowed) or root == allowed:
        raise ValueError("Output must be a new experiment below build/experiments")
    if root.exists():
        raise FileExistsError(f"Refusing to overwrite {root}")
    source = (repository / config["source_root"]).resolve()
    fixed_path = source / "fixed_1024" / "dataset_results.json"
    compact_path = source / "quality_compact" / "dataset_results.json"
    old_report_path = source / "report" / "standalone_results.json"
    watched = {p: digest(p) for p in (config_path, fixed_path, compact_path, old_report_path)}
    original_fixed = load(fixed_path)
    ids, selection = configured_small_ids(original_fixed["assets"], config)
    fixed, compact = subset(original_fixed, ids), subset(load(compact_path), ids)
    retained_evidence = None
    if config.get("retained_candidates_root"):
        retained_evidence = import_retained_candidates(repository, config, fixed, compact, root, watched)
    added = add_current_anchors(fixed, compact)
    errors = audit_standalone(fixed) + audit_standalone(compact)
    if errors:
        raise ValueError("Standalone provenance audit failed: " + "; ".join(errors))
    previous = load(old_report_path)
    if previous.get("audit_passed") is not True:
        raise ValueError("Previous standalone report has not passed its audit")
    old_rows = {a["asset_id"]: a for a in previous["assets"]}
    anchors = []
    for asset in fixed["assets"]:
        anchor = primary(asset)
        mesh = Path(asset["common_input"]["physical_obj"]).resolve()
        mesh_hash = digest(mesh)
        recorded = asset["common_input"]["physical_obj_sha256"]
        if mesh_hash != recorded:
            raise ValueError(f"{asset['id']}: source mesh changed")
        anchors.append({
            "asset_id": asset["id"], "source_chart_count": asset["input_validity"]["chart_count"],
            "face_count": asset["faces"], "mesh": str(mesh), "mesh_sha256": mesh_hash,
            "anchor": copy.deepcopy(anchor), "previous_standalone": copy.deepcopy(old_rows[asset["id"]]),
        })
    compact["experiment"]["standalone_quality_target_path"] = str(root / "fixed_1024" / "dataset_results.json")
    compact["experiment"]["small_development_profile"] = config["profile_id"]
    for path, expected in watched.items():
        if digest(path) != expected:
            raise ValueError(f"Preparation input changed while reading: {path}")
    # Only now create the new output tree. All old files remain untouched.
    root.mkdir(parents=True, exist_ok=False)
    save_new(root / "fixed_1024" / "dataset_results.json", fixed)
    compact["experiment"]["standalone_quality_target_sha256"] = digest(root / "fixed_1024" / "dataset_results.json")
    save_new(root / "quality_compact" / "dataset_results.json", compact)
    manifest = {
        "schema_version": 1, "profile": config, "asset_ids": ids, "anchors": anchors,
        "input_selection": selection,
        "current_anchors_added_to_compact": added,
        "source_files": [{"path": str(p), "sha256": expected} for p, expected in watched.items()],
        "frozen_fixed_json_sha256": digest(root / "fixed_1024" / "dataset_results.json"),
        "external_baselines_read": False,
        "old_artifacts_policy": "Read-only references; no atlas, UV, provenance, or hashes rewritten.",
    }
    if retained_evidence is not None:
        manifest["retained_candidates"] = retained_evidence
    save_new(root / "manifest.json", manifest)
    return root


def import_retained_candidates(
    repository: Path, config: dict[str, Any], fixed: dict[str, Any], compact: dict[str, Any],
    output: Path, watched: dict[Path, str],
) -> dict[str, Any]:
    """Import all retained-asset rows unchanged; never select by old gains."""
    retained = config.get("selection", {}).get("retained_assets", [])
    if not retained or config.get("retained_candidates_writers_stopped") is not True:
        raise ValueError("Candidate reuse requires retained_assets and stopped-writers attestation")
    source = (repository / config["retained_candidates_root"]).resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("New output cannot contain or be inside retained-candidate input")
    paths = [source / "manifest.json", source / "fixed_1024" / "dataset_results.json",
             source / "quality_compact" / "dataset_results.json"]
    watched.update({p: digest(p) for p in paths})
    manifest = checked_manifest(source)
    old_fixed, old_compact = load(paths[1]), load(paths[2])
    validate_independent(old_fixed)
    validate_independent(old_compact)
    if (manifest["asset_ids"] != retained
            or [a["id"] for a in old_fixed["assets"]] != retained
            or [a["id"] for a in old_compact["assets"]] != retained):
        raise ValueError("Retained-candidate source must match all declared retained assets")
    if manifest["profile"]["constraints"] != config["constraints"]:
        raise ValueError("Retained candidates have different own-quality constraints")
    for original, imported in ((fixed, old_fixed), (compact, old_compact)):
        if any(original["experiment"].get(key) != imported["experiment"].get(key)
               for key in MERGE_PROTOCOL_FIELDS):
            raise ValueError("Retained candidates have different evaluation protocols")
    fixed_assets = {a["id"]: a for a in fixed["assets"]}
    compact_assets = {a["id"]: a for a in compact["assets"]}
    previous_anchors = {a["asset_id"]: a["anchor"] for a in manifest["anchors"]}
    for asset in old_fixed["assets"]:
        if asset != fixed_assets[asset["id"]] or primary(asset) != previous_anchors[asset["id"]]:
            raise ValueError(f"{asset['id']}: retained frozen own anchor differs from original source")
    errors = audit_standalone(old_fixed) + audit_standalone(old_compact)
    if errors:
        raise ValueError("Retained provenance audit failed: " + "; ".join(errors))
    imported_counts = {}
    for asset in old_compact["assets"]:
        if asset.get("common_input") != compact_assets[asset["id"]].get("common_input"):
            raise ValueError(f"{asset['id']}: retained common input differs")
        methods = asset["methods"]
        if len({m["id"] for m in methods}) != len(methods):
            raise ValueError(f"{asset['id']}: duplicate retained candidate IDs")
        for method in methods:
            if method.get("provenance"):
                path = Path(method["provenance"]).resolve()
                expected = digest(path)
                if path in watched and watched[path] != expected:
                    raise ValueError(f"Retained provenance changed while reading: {path}")
                watched[path] = expected
        compact_assets[asset["id"]] = copy.deepcopy(asset)
        imported_counts[asset["id"]] = len(methods)
    compact["assets"] = [compact_assets[a["id"]] for a in compact["assets"]]
    return {"root": str(source), "asset_ids": retained, "candidate_counts": imported_counts,
            "writers_stopped_attested": True, "fixed_assets_unchanged": True,
            "policy": "Import every retained candidate and its metadata unchanged; no quality or gain filtering.",
            "source_experiment": copy.deepcopy(old_compact["experiment"])}


def checked_manifest(root: Path) -> dict[str, Any]:
    manifest = load(root / "manifest.json")
    if digest(root / "fixed_1024" / "dataset_results.json") != manifest["frozen_fixed_json_sha256"]:
        raise ValueError("Frozen own anchors changed")
    for entry in manifest["anchors"]:
        if digest(Path(entry["mesh"])) != entry["mesh_sha256"]:
            raise ValueError(f"{entry['asset_id']}: input changed")
    return manifest


def merge_protocol(manifest: dict[str, Any], compact: dict[str, Any]) -> dict[str, Any]:
    profile = {k: v for k, v in manifest["profile"].items() if k != "output_root"}
    return {"profile": profile, "evaluation": {
        k: compact["experiment"].get(k) for k in MERGE_PROTOCOL_FIELDS
    }}


def clone_experiment(
    repository: Path, source: Path, output: Path, *, writers_stopped: bool = False,
    source_label: str | None = None, stage_protocol: Path | None = None,
) -> Path:
    """Stage an unchanged candidate cohort in a new writable experiment.

    No candidates are added, filtered, reselected, relabeled, or relocated.
    Referenced artifacts stay read-only at their original paths. The optional
    source label verifies a completed frozen selection before staging it.
    """
    if not writers_stopped:
        raise ValueError("Wait for source writers to exit, then pass --writers-stopped")
    source, output = source.resolve(), output.resolve()
    allowed = (repository / "build" / "experiments").resolve()
    if not output.is_relative_to(allowed) or output == allowed:
        raise ValueError("Output must be a new experiment below build/experiments")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Clone output cannot contain or be inside its source")
    manifest_path = source / "manifest.json"
    fixed_path = source / "fixed_1024" / "dataset_results.json"
    compact_path = source / "quality_compact" / "dataset_results.json"
    watched = {p: digest(p) for p in (manifest_path, fixed_path, compact_path)}
    manifest = checked_manifest(source)
    fixed, compact = load(fixed_path), load(compact_path)
    ids = manifest["asset_ids"]
    for document in (fixed, compact):
        validate_independent(document)
        if [a["id"] for a in document["assets"]] != ids:
            raise ValueError("Clone source declared asset list changed")
        for asset in document["assets"]:
            methods = asset.get("methods", [])
            if len({m["id"] for m in methods}) != len(methods):
                raise ValueError(f"{asset['id']}: duplicate candidate IDs")
            for method in methods:
                if method.get("provenance"):
                    p = Path(method["provenance"]).resolve()
                    actual = digest(p)
                    if p in watched and watched[p] != actual:
                        raise ValueError(f"Clone provenance changed while reading: {p}")
                    watched[p] = actual
    errors = audit_standalone(fixed) + audit_standalone(compact)
    if errors:
        raise ValueError("Standalone provenance audit failed: " + "; ".join(errors))
    if source_label is not None:
        directory = report_dir(source, source_label)
        frozen_path = directory / "frozen_selection.json"
        report_path = directory / "standalone_results.json"
        inputs_path = directory / "analysis_inputs.json"
        for p in (frozen_path, report_path, inputs_path):
            watched[p] = digest(p)
        frozen, report, inputs = load(frozen_path), load(report_path), load(inputs_path)
        if (inputs.get("compact_sha256") != watched[compact_path]
                or inputs.get("fixed_sha256") != watched[fixed_path]
                or frozen.get("report_sha256") != watched[report_path]
                or frozen.get("asset_ids") != ids
                or [r["asset_id"] for r in report["assets"]] != ids
                or report.get("audit_passed") is not True):
            raise ValueError("Clone source no longer matches its frozen report")
        for filename, expected in frozen["artifacts"].items():
            p = Path(filename).resolve()
            if digest(p) != expected:
                raise ValueError(f"Frozen selected artifact changed: {p}")
            watched[p] = expected
    protocol = None
    if stage_protocol is not None:
        stage_protocol = stage_protocol.resolve()
        watched[stage_protocol] = digest(stage_protocol)
        protocol = load(stage_protocol)
        if protocol.get("constraints") != manifest["profile"]["constraints"]:
            raise ValueError("Clone stage protocol must preserve the original constraints")
        if protocol.get("external_oracles_during_generation_or_selection") != []:
            raise ValueError("Clone stage protocol must not introduce external oracles")
    fixed_bytes = fixed_path.read_bytes()
    if hashlib.sha256(fixed_bytes).hexdigest() != watched[fixed_path]:
        raise ValueError("Fixed anchor changed before clone output")
    compact["experiment"].update({
        "standalone_quality_target_path": str(output / "fixed_1024" / "dataset_results.json"),
        "standalone_quality_target_sha256": watched[fixed_path],
        "standalone_experiment_clone": {"source_root": str(source),
                                         "source_compact_sha256": watched[compact_path],
                                         "external_baseline_inputs": []},
    })
    source_manifest = copy.deepcopy(manifest)
    manifest.update({
        "schema_version": 2, "preparation_kind": "independent_candidate_clone",
        "external_baselines_read": False,
        "clone": {"source_root": str(source), "source_label": source_label,
                  "source_manifest_sha256": watched[manifest_path],
                  "source_fixed_sha256": watched[fixed_path],
                  "source_compact_sha256": watched[compact_path],
                  "source_preparation_kind": source_manifest.get("preparation_kind"),
                  "writers_stopped_attested": True,
                  "candidate_counts": {a["id"]: len(a["methods"]) for a in compact["assets"]},
                  "policy": "Preserve all declared assets, candidates, statuses and primary IDs; no reselection or metric filtering; artifact references remain unchanged.",
                  "watched_inputs": {str(p): sha for p, sha in watched.items()},
                  "stage_protocol": protocol,
                  "stage_protocol_path": str(stage_protocol) if stage_protocol else None},
    })
    if merge_protocol(manifest, compact) != merge_protocol(source_manifest, load(compact_path)):
        raise ValueError("Clone changed the selection or evaluation protocol")
    for p, expected in watched.items():
        if digest(p) != expected:
            raise ValueError(f"Clone input changed while reading: {p}")
    output.mkdir(parents=True, exist_ok=False)
    destination = output / "fixed_1024" / "dataset_results.json"
    destination.parent.mkdir()
    with destination.open("xb") as stream:
        stream.write(fixed_bytes)
    save_new(output / "quality_compact" / "dataset_results.json", compact)
    save_new(output / "manifest.json", manifest)
    if protocol is not None:
        save_new(output / "stage_protocol.json", protocol)
    return output


def candidate_merge_identity(method: dict[str, Any]) -> dict[str, Any]:
    provenance = Path(method["provenance"]).resolve() if method.get("provenance") else None
    # Same-ID collisions are never resolved by picking the better metrics.
    # Absolute artifact paths may differ only if their provenance content agrees.
    ignored = {"provenance", "atlas", "quality_metrics", "validity"}
    return {
        "provenance_sha256": digest(provenance) if provenance else None,
        "record": {k: v for k, v in method.items() if k not in ignored},
    }


def merge_experiments(
    repository: Path, base: Path, branches: list[Path], output: Path,
    *, writers_stopped: bool = False, new_candidates_only_branches: list[Path] | None = None,
) -> Path:
    """Union completed independent branches without moving their artifacts.

    The caller must wait for every writer to exit and attest that with
    --writers-stopped. Hash rechecks detect races, not completion of a writer.
    No process inspection or successful-only asset filtering is performed.
    New-candidates-only branches import new asset/method IDs in command order,
    recording all skipped duplicate identities without selecting by metrics.
    """
    if not writers_stopped:
        raise ValueError("Wait for all branch writers to exit, then pass --writers-stopped")
    new_only = new_candidates_only_branches or []
    if not branches and not new_only:
        raise ValueError("At least one --branch or --new-candidates-only-branch is required")
    roots = [base.resolve(), *(p.resolve() for p in branches), *(p.resolve() for p in new_only)]
    new_only_roots = {p.resolve() for p in new_only}
    if len(set(roots)) != len(roots):
        raise ValueError("Each source experiment must be listed once")
    output = output.resolve()
    allowed = (repository / "build" / "experiments").resolve()
    if not output.is_relative_to(allowed) or output == allowed:
        raise ValueError("Output must be a new experiment below build/experiments")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if any(output.is_relative_to(root) or root.is_relative_to(output) for root in roots):
        raise ValueError("Merged output cannot contain or be inside a source experiment")

    sources = []
    watched: dict[Path, str] = {}
    for root in roots:
        manifest_path = root / "manifest.json"
        fixed_path = root / "fixed_1024" / "dataset_results.json"
        compact_path = root / "quality_compact" / "dataset_results.json"
        for path in (manifest_path, fixed_path, compact_path):
            watched[path] = digest(path)
        manifest = checked_manifest(root)
        fixed, compact = load(fixed_path), load(compact_path)
        validate_independent(fixed)
        validate_independent(compact)
        ids = manifest["asset_ids"]
        if ([a["id"] for a in fixed["assets"]] != ids
                or [a["id"] for a in compact["assets"]] != ids):
            raise ValueError(f"{root}: declared asset list changed")
        errors = audit_standalone(fixed) + audit_standalone(compact)
        if errors:
            raise ValueError("Standalone provenance audit failed: " + "; ".join(errors))
        protocol = merge_protocol(manifest, compact)
        if sources:
            first = sources[0]
            if watched[fixed_path] != first["fixed_sha256"]:
                raise ValueError("Branches have different frozen fixed anchors")
            if ids != first["manifest"]["asset_ids"]:
                raise ValueError("Branches have different declared asset IDs")
            if protocol != first["protocol"]:
                raise ValueError("Branches have different evaluation protocols")
        provenance_records = []
        for asset in compact["assets"]:
            for method in asset["methods"]:
                if method.get("provenance"):
                    path = Path(method["provenance"]).resolve()
                    expected = digest(path)
                    if path in watched and watched[path] != expected:
                        raise ValueError(f"Merge provenance changed while reading: {path}")
                    watched[path] = expected
                    provenance_records.append({"asset_id": asset["id"], "method_id": method["id"],
                                               "path": str(path), "sha256": expected})
        sources.append({
            "root": root, "manifest": manifest, "fixed": fixed, "compact": compact,
            "import_mode": "new_ids_only" if root in new_only_roots else "strict_union",
            "fixed_sha256": watched[fixed_path], "protocol": protocol,
            "evidence": {"root": str(root), "manifest_sha256": watched[manifest_path],
                         "import_mode": "new_ids_only" if root in new_only_roots else "strict_union",
                         "fixed_path": str(fixed_path), "fixed_sha256": watched[fixed_path],
                         "compact_path": str(compact_path), "compact_sha256": watched[compact_path],
                         "candidate_provenance": provenance_records},
        })

    merged = copy.deepcopy(sources[0]["compact"])
    fixed = sources[0]["fixed"]
    ids = sources[0]["manifest"]["asset_ids"]
    by_id = {a["id"]: a for a in merged["assets"]}
    identities: dict[tuple[str, str], dict[str, Any]] = {}
    skipped_duplicates = []
    for asset in merged["assets"]:
        asset["methods"] = []
        asset.pop("primary_sharedatlas_method_id", None)
    for source in sources:
        for asset in source["compact"]["assets"]:
            base_asset = by_id[asset["id"]]
            if asset.get("common_input") != base_asset.get("common_input"):
                raise ValueError(f"{asset['id']}: branch input identity metadata differs")
            for method in asset["methods"]:
                key = (asset["id"], method["id"])
                identity = candidate_merge_identity(method)
                if key in identities:
                    if source["import_mode"] == "new_ids_only":
                        skipped_duplicates.append({
                            "asset_id": asset["id"], "method_id": method["id"],
                            "source_root": str(source["root"]),
                            "source_compact_path": source["evidence"]["compact_path"],
                            "source_compact_sha256": source["evidence"]["compact_sha256"],
                            "source_provenance": method.get("provenance"),
                            "source_identity": identity,
                            "retained_identity": identities[key],
                            "reason": ("identical_existing_id" if identity == identities[key]
                                       else "conflicting_existing_id"),
                        })
                        continue
                    if identity != identities[key]:
                        raise ValueError(f"{asset['id']}: conflicting candidate ID {method['id']}")
                else:
                    identities[key] = identity
                    base_asset["methods"].append(copy.deepcopy(method))
    add_current_anchors(fixed, merged)
    constraints = sources[0]["manifest"]["profile"]["constraints"]
    selections = selected_rows(fixed, merged, maximum_l2=constraints["maximum_sander_l2"],
                               maximum_linf=constraints["maximum_sander_linf"])
    if [row["asset_id"] for row in selections] != ids:
        raise ValueError("Merged selection dropped a declared asset")
    for row in selections:
        asset = by_id[row["asset_id"]]
        asset["standalone_merge_selection_status"] = row["status"]
        if row["status"] == "ok":
            selected_hash = digest(Path(row["selected_provenance"]))
            matches = [m for m in asset["methods"] if m.get("provenance")
                       and digest(Path(m["provenance"])) == selected_hash
                       and all(m.get(k) == row.get(k) for k in PROTECTED)]
            if not matches:
                raise ValueError(f"{asset['id']}: selected own-anchor artifact not materialized")
            preferred = next((m for m in matches if m["id"] == row["selected_method_id"]), matches[0])
            asset["primary_sharedatlas_method_id"] = preferred["id"]
        else:
            asset["primary_sharedatlas_method_id"] = None
    merged["experiment"].update({
        "standalone_quality_target_path": str(output / "fixed_1024" / "dataset_results.json"),
        "standalone_quality_target_sha256": sources[0]["fixed_sha256"],
        "selection_policy": "standalone_own_fixed_quality_bounded",
        "standalone_branch_merge": {"roots": [str(p) for p in roots],
                                    "new_candidates_only_roots": [str(p.resolve()) for p in new_only],
                                    "prior_primary_ids_ignored": True, "external_baseline_inputs": []},
    })
    errors = audit_standalone(merged)
    if errors:
        raise ValueError("Merged provenance audit failed: " + "; ".join(errors))
    for path, expected in watched.items():
        if digest(path) != expected:
            raise ValueError(f"Merge input changed while reading: {path}")
    # Preserve the frozen fixed JSON byte-for-byte, and retain all artifact paths.
    fixed_bytes = (roots[0] / "fixed_1024" / "dataset_results.json").read_bytes()
    if hashlib.sha256(fixed_bytes).hexdigest() != sources[0]["fixed_sha256"]:
        raise ValueError("Fixed anchor changed before merge output")
    manifest = copy.deepcopy(sources[0]["manifest"])
    manifest.update({
        "schema_version": 2, "preparation_kind": "independent_branch_union",
        "external_baselines_read": False,
        "merge": {"branch_inputs": [s["evidence"] for s in sources],
                  "protocol": sources[0]["protocol"], "writers_stopped_attested": True,
                  "scope": "Development candidate union, not an unchanged aggregation of the original experiments.",
                  "new_candidates_only_policy": "Import unseen asset/method IDs in branch order, regardless of metrics or status; log every existing-ID skip.",
                  "skipped_duplicate_candidates": skipped_duplicates,
                  "selection_rule": "Existing selected_rows own-anchor limits and compact_score; no incoming primary IDs used.",
                  "selection_status": {r["asset_id"]: r["status"] for r in selections}},
    })
    output.mkdir(parents=True, exist_ok=False)
    destination = output / "fixed_1024" / "dataset_results.json"
    destination.parent.mkdir()
    with destination.open("xb") as stream:
        stream.write(fixed_bytes)
    save_new(output / "quality_compact" / "dataset_results.json", merged)
    save_new(output / "manifest.json", manifest)
    return output


def report_dir(root: Path, label: str) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", label):
        raise ValueError("Report labels may contain letters, digits, underscore, and hyphen")
    return root / "reports" / label


def analyze(root: Path, label: str) -> Path:
    manifest = checked_manifest(root)
    output = report_dir(root, label)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite report {output}")
    constraints = manifest["profile"]["constraints"]
    compact_path = root / "quality_compact" / "dataset_results.json"
    compact = load(compact_path)
    validate_independent(compact)
    if [a["id"] for a in compact["assets"]] != manifest["asset_ids"]:
        raise ValueError("The declared development sample changed")
    environment = dict(os.environ)
    python_root = str(Path(__file__).resolve().parents[1])
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, (python_root, environment.get("PYTHONPATH", ""))))
    subprocess.run([
        sys.executable, "-B", "-m", "sharedatlas.standalone_analysis",
        "--fixed", str(root / "fixed_1024" / "dataset_results.json"),
        "--compact", str(compact_path), "--output", str(output),
        "--max-l2", str(constraints["maximum_sander_l2"]),
        "--max-linf", str(constraints["maximum_sander_linf"]),
    ], env=environment, check=True)
    report = load(output / "standalone_results.json")
    if [r["asset_id"] for r in report["assets"]] != manifest["asset_ids"]:
        raise ValueError("Analysis dropped a declared sample")
    save_new(output / "analysis_inputs.json", {
        "fixed_sha256": manifest["frozen_fixed_json_sha256"],
        "compact_sha256": digest(compact_path), "external_baselines_read": False,
    })
    return output


def selected_artifact_paths(method: dict[str, Any]) -> list[Path]:
    """Include evaluated RGB texels and renders, not only the debug chart atlas."""
    references = [Path(method[k]).resolve() for k in ("provenance", "quality_metrics", "atlas", "validity") if method.get(k)]
    if method.get("provenance"):
        references.append(Path(method["provenance"]).resolve().parent / "uv.json")
    if not method.get("quality_metrics"):
        raise ValueError("Selected result has no quality metrics artifact")
    quality_path = Path(method["quality_metrics"]).resolve()
    recorded = load(quality_path).get("artifacts", {})
    for key, filename in QUALITY_ARTIFACTS:
        # Prefer the evaluator's exact recorded outputs. Older records without
        # artifact paths use the same sibling filenames; all are mandatory.
        path = Path(recorded[key]) if recorded.get(key) else Path(filename)
        if not path.is_absolute():
            path = quality_path.parent / path
        references.append(path.resolve())
    return list(dict.fromkeys(references))


def freeze(root: Path, label: str) -> Path:
    manifest = checked_manifest(root)
    directory = report_dir(root, label)
    report_path = directory / "standalone_results.json"
    report = load(report_path)
    if report.get("audit_passed") is not True:
        raise ValueError("Cannot freeze an unaudited result")
    compact_path = root / "quality_compact" / "dataset_results.json"
    if digest(compact_path) != load(directory / "analysis_inputs.json")["compact_sha256"]:
        raise ValueError("Candidates changed after analysis; analyze a new label")
    compact = {a["id"]: a for a in load(compact_path)["assets"]}
    anchors = {a["asset_id"]: a["anchor"] for a in manifest["anchors"]}
    files: dict[str, str] = {}
    for row in report["assets"]:
        if row.get("status") != "ok":
            continue
        if row.get("selected_result_origin") == "current_fixed_anchor":
            method = anchors[row["asset_id"]]
        else:
            candidates = compact[row["asset_id"]]["methods"]
            method = next(m for m in candidates if m["id"] == row["selected_method_id"]
                          and (not row.get("selected_provenance") or m.get("provenance") == row["selected_provenance"]))
        for path in selected_artifact_paths(method):
            if not path.is_file():
                raise FileNotFoundError(path)
            files[str(path)] = digest(path)
    target = directory / "frozen_selection.json"
    save_new(target, {
        "schema_version": 2,
        "artifact_policy": "Includes evaluated RGB8 atlas, reference/test renders, and FLIP error map.",
        "report_sha256": digest(report_path), "asset_ids": manifest["asset_ids"],
        "artifacts": files, "external_baselines_read": False,
    })
    return target


def clamped(row: dict[str, Any]) -> dict[str, Any]:
    result = dict(row)
    for key in ("l2_stretch", "linf_stretch"):
        if key in result:
            result[key] = max(1.0, float(result[key]))
    return result


def aggregate_fixed(label: str, rows: list[dict[str, Any]], expected_n: int) -> dict[str, Any]:
    valid = [r for r in rows if r.get("status") == "ok" and all(k in r for k, _, _, _ in METRICS)]
    result: dict[str, Any] = {"method": label, "attempted_n": expected_n, "valid_n": len(valid)}
    # No successful-only mean when a declared input is missing or failed.
    for key, _, _, _ in METRICS:
        result[key] = fmean(float(clamped(r)[key]) for r in valid) if len(valid) == expected_n else None
    return result


def pair_counts(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, _, direction, tolerance in METRICS:
        counts = {"wins": 0, "ties": 0, "losses": 0, "unavailable": 0}
        for a, b in zip(left, right, strict=True):
            if a.get("status") != "ok" or b.get("status") != "ok" or key not in a or key not in b:
                counts["unavailable"] += 1
                continue
            difference = float(clamped(a)[key]) - float(clamped(b)[key])
            if abs(difference) <= tolerance:
                counts["ties"] += 1
            elif (direction == "lower" and difference < 0) or (direction == "higher" and difference > 0):
                counts["wins"] += 1
            else:
                counts["losses"] += 1
        result[key] = counts
    return result


def compare(root: Path, label: str, baseline_path: Path) -> Path:
    manifest = checked_manifest(root)
    directory = report_dir(root, label)
    frozen = load(directory / "frozen_selection.json")
    report_path = directory / "standalone_results.json"
    if digest(report_path) != frozen["report_sha256"]:
        raise ValueError("Frozen report changed")
    for path, expected in frozen["artifacts"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Frozen selected artifact changed: {path}")
    # This is intentionally the first external-baseline read in the harness.
    baseline_document = load(baseline_path)
    baseline_assets = {a["id"]: a for a in baseline_document["assets"]}
    own_assets = {a["asset_id"]: a for a in load(report_path)["assets"]}
    ids = manifest["asset_ids"]
    ours = [own_assets[i] for i in ids]
    constraints = manifest["profile"]["constraints"]
    anchor_entries = {a["asset_id"]: a for a in manifest["anchors"]}
    series = [("Own frozen anchor", [dict(anchor_entries[i]["anchor"]) for i in ids]),
              ("Previous standalone", [anchor_entries[i]["previous_standalone"] for i in ids]),
              ("SharedAtlas standalone current", ours)]
    pairs, checks = {}, []
    for method_id, name in BASELINES:
        rows = []
        for asset_id in ids:
            entry = anchor_entries[asset_id]
            asset = baseline_assets.get(asset_id)
            source_hash = asset.get("common_input", {}).get("physical_obj_sha256") if asset else None
            source_hash = source_hash or (asset.get("common_input", {}).get("native_obj_sha256") if asset else None)
            if asset and source_hash != entry["mesh_sha256"]:
                raise ValueError(f"{asset_id}: baseline source hash mismatch")
            method = next((m for m in asset.get("methods", []) if m["id"] == method_id), None) if asset else None
            row = dict(method) if method else {"status": "missing_baseline", "asset_id": asset_id}
            rows.append(row)
            ours_row = own_assets[asset_id]
            useful = round(float(ours_row["occupancy"]) * int(ours_row["texture_texels"])) if ours_row.get("status") == "ok" else None
            checks.append({
                "asset_id": asset_id, "baseline": method_id,
                "input_hash_matches": bool(asset and source_hash == entry["mesh_sha256"]),
                "ours_constraints_pass": quality_passes(ours_row, entry["anchor"], constraints),
                "baseline_valid": row.get("status") == "ok",
                "baseline_passes_own_anchor_limits": quality_passes(row, entry["anchor"], constraints),
                "current_useful_texels_lower_bound_for_rigid_moves_only": useful,
                "baseline_texels": row.get("texture_texels"),
                "strict_texel_win_possible_by_rigid_moves_only": (useful < int(row["texture_texels"])) if useful is not None and row.get("texture_texels") else None,
            })
        series.append((name, rows))
        pairs[method_id] = pair_counts(ours, rows)
    protected_nonregression = all(
        value[key]["losses"] == 0 and value[key]["unavailable"] == 0
        for value in pairs.values() for key in PROTECTED
    ) and all(c["ours_constraints_pass"] for c in checks)
    strict_storage = all(p["texture_texels"]["wins"] == len(ids) for p in pairs.values())
    summaries = [aggregate_fixed(name, rows, len(ids)) for name, rows in series]
    payload = {
        "profile_id": manifest["profile"]["profile_id"], "asset_ids": ids,
        "comparison_type": "posthoc_descriptive_same_inputs_different_quality_protocols",
        "baseline_file": str(baseline_path.resolve()), "baseline_sha256": digest(baseline_path),
        "frozen_selection_sha256": digest(directory / "frozen_selection.json"),
        "means": summaries, "per_asset_checks": checks, "wins_ties_losses": pairs,
        "all_protected_nonregression": protected_nonregression,
        "strict_texel_win_every_pair": strict_storage,
        "all_win": protected_nonregression and strict_storage,
        "timing_note": "Standalone runtime sums recorded candidate-generation costs, deduplicated by provenance; it is not complete end-to-end search time and can omit rejected probes and metric rendering. Peak MB is the recorded candidate peak, not a measured peak of the complete refinement process. Both are secondary, not all-win conditions.",
        "quality_note": "Baseline outputs used different optimization quality targets; this table does not establish an equal-quality controlled win.",
        "lower_bound_note": "Useful-pixel count is a lower bound only for preserving the current samples under rigid packing; it is not a bound for resampling or changing content representation.",
    }
    target = directory / "comparison.json"
    save_new(target, payload)
    with (directory / "comparison.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    lines = ["# Frozen standalone small-set post-hoc comparison", "",
             "Development set; same inputs, different quality protocols. All declared samples retained.", "",
             "| Dataset | Method | n | " + " | ".join(title for _, title, _, _ in METRICS) + " |",
             "|---|---|---:" + "|---:" * len(METRICS) + "|"]
    for summary in summaries:
        values = []
        for key, _, _, _ in METRICS:
            value = summary[key]
            if value is None:
                values.append("N/A")
            elif key in ("occupancy", "texture_texel_ratio"):
                values.append(f"{100*value:.2f}%")
            elif key == "texture_texels":
                values.append(f"{value:,.0f}")
            elif key == "flip_mean":
                values.append(f"{value:.6f}")
            else:
                values.append(f"{value:.4f}")
        lines.append(f"| BoxCutter | {summary['method']} | {summary['valid_n']}/{summary['attempted_n']} | " + " | ".join(values) + " |")
    lines.extend(["", f"All-win goal met: **{payload['all_win']}**.", "", payload["quality_note"], "", payload["timing_note"], "", payload["lower_bound_note"]])
    with (directory / "comparison.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    return target


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare")
    preparation.add_argument("--config", type=Path, default=repository / "configs" / "standalone_small_v4.json")
    preparation.add_argument("--output", type=Path)
    cloning = commands.add_parser("clone", description=clone_experiment.__doc__)
    cloning.add_argument("--root", type=Path, required=True)
    cloning.add_argument("--output", type=Path, required=True)
    cloning.add_argument("--source-label")
    cloning.add_argument("--stage-protocol", type=Path)
    cloning.add_argument("--writers-stopped", action="store_true", required=True)
    merging = commands.add_parser("merge", description=merge_experiments.__doc__)
    merging.add_argument("--root", type=Path, required=True)
    merging.add_argument("--branch", type=Path, action="append", default=[])
    merging.add_argument("--new-candidates-only-branch", type=Path, action="append", default=[],
                         help="Import only unseen candidate IDs; record, but do not replace, duplicate IDs regardless of metrics.")
    merging.add_argument("--output", type=Path, required=True)
    merging.add_argument("--writers-stopped", action="store_true", required=True,
                         help="Attest that every source-branch writer has exited; do not merge active runs.")
    for name in ("analyze", "freeze", "compare"):
        command = commands.add_parser(name)
        command.add_argument("--root", type=Path, default=repository / "build" / "experiments" / "standalone_small_20261029")
        command.add_argument("--label", required=True)
        if name == "compare":
            command.add_argument("--baselines", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare_experiment(repository, args.config.resolve(), args.output)
    elif args.command == "clone":
        result = clone_experiment(repository, args.root, args.output,
                                  writers_stopped=args.writers_stopped,
                                  source_label=args.source_label, stage_protocol=args.stage_protocol)
    elif args.command == "merge":
        result = merge_experiments(repository, args.root, args.branch, args.output,
                                   writers_stopped=args.writers_stopped,
                                   new_candidates_only_branches=args.new_candidates_only_branch)
    elif args.command == "analyze":
        result = analyze(args.root.resolve(), args.label)
    elif args.command == "freeze":
        result = freeze(args.root.resolve(), args.label)
    else:
        result = compare(args.root.resolve(), args.label, args.baselines.resolve())
    print(result)


if __name__ == "__main__":
    main()
