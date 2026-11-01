"""Compare a frozen size-first independent experiment, never select its output.

Only after all own artifacts, measurements, and the declared selection rule
pass verification is the external result file opened. This protocol deliberately
has no own-anchor SAE/FLIP limits and must not be called quality-preserving.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean
from typing import Any

import numpy as np
from PIL import Image

from sharedatlas.paper_surface_metrics import bake_layout_texture
from sharedatlas.stored_texture import load_stored_texture


METRICS = (
    ("l2_stretch", "L2", "lower", 5e-5),
    ("linf_stretch", "Linf", "lower", 5e-5),
    ("texture_texel_ratio", "Texel ratio", "lower", 1e-12),
    ("texture_texels", "Mean texels", "lower", 0.),
    ("sae_rgb255", "SAE", "lower", 1e-6),
    ("flip_mean", "FLIP", "lower", 5e-7),
    ("occupancy", "Occupancy", "higher", 1e-12),
)
BASELINES = {"xatlas_official": "xatlas official",
             "chameleon_reference": "Chameleon CPU",
             "fastatlas_official_shader_port": "FastAtlas shader CPU"}
SELECTION = ["texture_texels", "sae_rgb255", "flip_mean", "id"]
TERMINAL_EXECUTION_STATES = {"completed", "no_admissible_source", "execution_failed"}
PROTOCOL_NOTE = (
    "Geometry-constrained, baseline-independent texture-size minimization. "
    "Own-A SAE/FLIP limits are disabled; finite quality measurements are not quality guarantees. "
    "Same-input post-hoc comparison, not an equal-quality controlled experiment."
)


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Nonfinite or nonnumeric {name}")
    return float(value)


def same(actual: Any, expected: Any, name: str) -> None:
    if not math.isclose(finite(actual, name), finite(expected, name), rel_tol=1e-9, abs_tol=1e-10):
        raise ValueError(f"Measurement mismatch: {name}")


def frozen_path(value: str, artifacts: dict[str, str]) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f"Frozen artifact path must be absolute: {path}")
    path = path.resolve()
    if str(path) not in artifacts:
        raise ValueError(f"Required artifact not frozen: {path}")
    return path


def rgb8(path: Path, dimensions: tuple[int, int]) -> np.ndarray:
    with path.open("rb") as stream:
        header = stream.read(33)
    if (len(header) < 33 or header[:8] != b"\x89PNG\r\n\x1a\n"
            or header[12:16] != b"IHDR" or header[24:26] != b"\x08\x02"):
        raise ValueError("Actual atlas must be RGB8 PNG")
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != dimensions:
            raise ValueError("Actual atlas encoding or dimensions differ")
        return np.asarray(image).copy()


def checked_candidate(record: dict, asset: dict, protocol: dict,
                      artifacts: dict[str, str]) -> dict:
    """Cross-check recorded numbers against frozen evaluator outputs."""
    if record.get("status") != "ok":
        raise ValueError("Only successful records can be measured candidates")
    candidate_id = str(record.get("id", ""))
    # These are naming conventions, not proof of independent provenance. The
    # freeze, source plan, bound image and measurements are checked separately.
    if not (candidate_id.startswith("sharedatlas_")
            or re.fullmatch(r"independent_source_[0-9]{2}|independent_carved_[0-9]{2}_[0-9]{2}", candidate_id)):
        raise ValueError("Candidate ID is outside the declared own output namespaces")
    if record.get("external_baseline_inputs", []) != []:
        raise ValueError("Candidate declares an external seed")
    record_path = frozen_path(record["record_path"], artifacts)
    on_disk = load(record_path)
    for key, value in record.items():
        if key != "record_path" and on_disk.get(key) != value:
            raise ValueError(f"Candidate record differs from frozen record: {key}")
    uv_path = frozen_path(record["uv_path"], artifacts)
    validity = load(frozen_path(record["validity_path"], artifacts))
    paper = load(frozen_path(record["paper_metrics_path"], artifacts))
    quality_path = frozen_path(record["quality_metrics_path"], artifacts)
    quality = load(quality_path)
    document = load(uv_path)
    width, height = document["atlas_width"], document["atlas_height"]
    if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (width, height)):
        raise ValueError("Positive integer atlas dimensions required")
    if validity.get("valid") is not True:
        raise ValueError("Candidate lacks a valid packed-atlas certificate")
    for name in ("degenerate_3d_count", "degenerate_uv_count", "flip_count",
                 "geometric_self_overlap_pair_count", "inter_chart_overlap_pixels", "out_of_bounds_pixels"):
        if validity.get(name) != 0:
            raise ValueError(f"Packed-atlas certificate fails {name}")
    if (validity.get("requested_gutter_px") != protocol["gutter_px"]
            or finite(validity.get("minimum_gutter_px"), "minimum_gutter_px") < protocol["gutter_px"]):
        raise ValueError("Frozen gutter protocol mismatch")
    for dim, actual in (("width", width), ("height", height)):
        same(record[f"atlas_{dim}"], actual, f"atlas_{dim}")
        same(validity[f"atlas_{dim}"], actual, f"validity atlas_{dim}")
        same(paper[f"packed_atlas_{dim}"], actual, f"paper atlas_{dim}")
    storage = quality["storage"]
    measured = {"l2_stretch": paper["l2_stretch"], "linf_stretch": paper["linf_stretch"],
                "texture_texels": width * height,
                "texture_texel_ratio": width * height / asset["input_texture_texels"],
                "sae_rgb255": quality["sae"]["sae_rgb255"], "flip_mean": quality["flip"]["mean"],
                "occupancy": storage["occupancy"]}
    for key, _, _, _ in METRICS:
        same(record[key], measured[key], key)
        if finite(measured[key], key) < 0:
            raise ValueError(f"Negative metric: {key}")
    if (measured["occupancy"] > 1 or measured["flip_mean"] > 1
            or measured["l2_stretch"] > protocol["maximum_sander_l2"] + 5e-5
            or measured["linf_stretch"] > protocol["maximum_sander_linf"] + 5e-5):
        raise ValueError("Candidate fails declared geometry constraints or metric range")
    same(storage["output_texture_texels"], width * height, "actual output texels")
    same(storage["input_texture_texels"], asset["input_texture_texels"], "input texels")
    same(storage["output_to_input_texel_ratio"], measured["texture_texel_ratio"], "texel ratio")
    same(validity["occupancy"], measured["occupancy"], "raster occupancy")
    same(validity["unique_covered_pixels"], storage["unique_covered_pixels"], "covered texels")
    same(storage["unique_covered_pixels"] / (width * height), measured["occupancy"], "covered-pixel occupancy")
    if (quality["sae"].get("sample_count") != 200000 or quality["flip"].get("view_count") != 2
            or quality["flip"].get("pixels_per_degree") != 67):
        raise ValueError("Formal metric sampling protocol changed")
    actual_atlas = frozen_path(record["atlas_path"], artifacts)
    for field, key in (("atlas_path", "atlas"), ("reference_render_path", "reference_render"),
                       ("test_render_path", "test_render"), ("flip_path", "flip_error_map")):
        path = frozen_path(record[field], artifacts)
        recorded = Path(quality["artifacts"][key])
        if not recorded.is_absolute():
            recorded = quality_path.parent / recorded
        if recorded.resolve() != path:
            raise ValueError(f"Evaluator artifact path mismatch: {key}")
    actual_pixels = rgb8(actual_atlas, (width, height))
    entries = document["faces"]
    uv = np.asarray([e["uv"] for e in entries])
    ids = [e["face"] for e in entries]
    if len(set(ids)) != len(ids) or sorted(ids) != list(range(len(ids))):
        raise ValueError("UV does not cover every physical face exactly once")
    stored, retile = document.get("stored_texture"), document.get("texture_retiling")
    if bool(stored) == bool(retile):
        raise ValueError("Exactly one explicit RGB8 representation is required")
    if stored:
        frozen_path(stored["path"], artifacts)
        constructed = load_stored_texture(stored, uv, width, height, ids)
    else:
        descriptor = retile.get("source_stored_texture")
        if not descriptor:
            raise ValueError("Retiling needs a hash-bound RGB8 source")
        frozen_path(descriptor["path"], artifacts)
        # Only the explicit source branch is allowed. No reference rendering,
        # input signal or formal sample is constructed by this verification.
        constructed, _ = bake_layout_texture(None, uv, width, height, 2, document)
    expected_pixels = np.rint(np.clip(constructed, 0, 1) * 255).astype(np.uint8)
    if not np.array_equal(expected_pixels, actual_pixels):
        raise ValueError("Evaluated atlas pixels differ from the bound RGB8 representation")
    return {"asset_id": asset["asset_id"], "id": record["id"], "status": "ok", **measured,
            "atlas_width": width, "atlas_height": height, "runtime_seconds": None, "peak_memory_mb": None}


def verify_freeze(root: Path, expected_assets: int | None = None,
                  expected_asset_ids: list[str] | None = None) -> tuple[dict, list[dict], dict]:
    manifest_path = root / "frozen_manifest.json"
    manifest_hash = sha256(manifest_path)
    manifest = load(manifest_path)
    if manifest.get("schema_version") != 1 or manifest.get("external_baselines_read") is not False:
        raise ValueError("A baseline-unread schema-1 frozen manifest is required")
    protocol = manifest["protocol"]
    if (protocol.get("external_baseline_inputs") != []
            or protocol.get("own_anchor_quality_constraints") is not False
            or protocol.get("maximum_sander_l2") != 1.55
            or protocol.get("maximum_sander_linf") != 3.0 or protocol.get("gutter_px") != 4
            or manifest.get("selection_rule") != SELECTION):
        raise ValueError("Unexpected independent size-first protocol")
    artifacts = {}
    for path, expected in manifest["artifacts"].items():
        resolved = Path(path)
        if not resolved.is_absolute():
            raise ValueError("Artifact paths must be absolute")
        resolved = resolved.resolve()
        if str(resolved) in artifacts:
            raise ValueError("Duplicate resolved artifact path")
        if sha256(resolved) != expected:
            raise ValueError(f"Frozen artifact changed: {resolved}")
        artifacts[str(resolved)] = expected
    for name in ("protocol.json", "plan.json"):
        frozen_path(str(root / name), artifacts)
    if load(root / "protocol.json") != protocol:
        raise ValueError("Protocol file differs from frozen protocol")
    selection = manifest["selection_candidates"]
    selection_path = frozen_path(selection["path"], artifacts)
    if artifacts[str(selection_path)] != selection["sha256"]:
        raise ValueError("Selection candidates SHA mismatch")
    candidate_doc = load(selection_path)
    candidates = candidate_doc["candidates"] if isinstance(candidate_doc, dict) else candidate_doc
    asset_ids = manifest["asset_ids"]
    if (not asset_ids or len(set(asset_ids)) != len(asset_ids)
            or [a["asset_id"] for a in manifest["assets"]] != asset_ids):
        raise ValueError("Declared cohort is empty, duplicated or reordered")
    if expected_assets is not None and (expected_assets <= 0 or len(asset_ids) != expected_assets):
        raise ValueError("Frozen cohort does not contain the requested number of assets")
    if expected_asset_ids is not None and (len(set(expected_asset_ids)) != len(expected_asset_ids)
                                          or set(expected_asset_ids) != set(asset_ids)):
        raise ValueError("Frozen cohort does not match the explicitly requested asset IDs")
    multi_asset = len(asset_ids) > 1
    status_by_id: dict[str, dict] = {}
    if multi_asset:
        status_path = frozen_path(str(root / "cohort_status.json"), artifacts)
        coordinator_status = load(status_path)
        if coordinator_status.get("all_assets_terminal") is not True:
            raise ValueError("Coordinator has not finalized every asset's terminal state")
        status_rows = coordinator_status["assets"]
        if (len({a["asset_id"] for a in status_rows}) != len(status_rows)
                or {a["asset_id"] for a in status_rows} != set(asset_ids)):
            raise ValueError("Frozen execution-status cohort differs from declared inputs")
        status_by_id = {a["asset_id"]: a for a in status_rows}
        for asset in manifest["assets"]:
            state = asset.get("execution_state")
            if state not in TERMINAL_EXECUTION_STATES:
                raise ValueError("Every asset must reach an explicit terminal execution state before comparison")
            if status_by_id[asset["asset_id"]].get("execution_state") != state:
                raise ValueError("Frozen asset execution state differs from coordinator status")
            worker = Path(status_by_id[asset["asset_id"]]["worker_root"]).resolve()
            if worker == root or not worker.is_relative_to(root):
                raise ValueError("Each rerun worker must belong to the new cohort root")
    if any(c.get("asset_id", asset_ids[0] if len(asset_ids) == 1 else None) not in asset_ids for c in candidates):
        raise ValueError("Candidate belongs to an undeclared or ambiguous input asset")
    rows, selection_checks = [], []
    for asset in manifest["assets"]:
        mesh = frozen_path(asset["mesh_path"], artifacts)
        if artifacts[str(mesh)] != asset["mesh_sha256"]:
            raise ValueError("Own input mesh SHA mismatch")
        if asset.get("source_texture_path"):
            frozen_path(asset["source_texture_path"], artifacts)
        if finite(asset["input_texture_texels"], "input_texture_texels") <= 0:
            raise ValueError("Positive input texels required")
        subset = [c for c in candidates if c.get("asset_id", asset_ids[0] if len(asset_ids) == 1 else None) == asset["asset_id"]]
        if multi_asset:
            worker = Path(status_by_id[asset["asset_id"]]["worker_root"]).resolve()
            if any(c.get("record_path") and not Path(c["record_path"]).resolve().is_relative_to(worker) for c in subset):
                raise ValueError("Candidate record is not from this asset's new rerun worker")
        if len({c["id"] for c in subset}) != len(subset):
            raise ValueError("Duplicate candidate IDs")
        usable = [c for c in subset if c.get("status") == "ok"]
        checked = {c["id"]: checked_candidate(c, asset, protocol, artifacts) for c in usable}
        selected = asset.get("selected")
        state = asset.get("execution_state", "completed")
        if state not in TERMINAL_EXECUTION_STATES:
            raise ValueError("Nonterminal asset cannot be compared")
        if state == "execution_failed":
            if not selected or selected.get("status") != "execution_failed":
                raise ValueError("Execution failure must remain explicit, not a selected partial result")
            rows.append({"asset_id": asset["asset_id"], "status": "execution_failed",
                         "execution_state": state, "runtime_seconds": None, "peak_memory_mb": None})
            selection_checks.append({"asset_id": asset["asset_id"], "selected": None,
                                     "execution_state": state, "completed_partial_candidates_verified": len(checked),
                                     "all_candidates": len(subset)})
            continue
        if state == "no_admissible_source" and checked:
            raise ValueError("No-admissible-source state contradicts successful candidate records")
        if not checked:
            if not selected or selected.get("status") != "no_feasible_output":
                raise ValueError("Missing feasible output must be explicit and cannot be relabeled execution failure")
            rows.append({"asset_id": asset["asset_id"], "status": "no_feasible_output",
                         "execution_state": state, "runtime_seconds": None, "peak_memory_mb": None})
            selection_checks.append({"asset_id": asset["asset_id"], "selected": None,
                                     "execution_state": state, "failed_candidates_retained": len(subset)})
            continue
        expected = min(usable, key=lambda r: tuple(r[k] for k in SELECTION))
        if not selected or selected.get("id") != expected["id"] or selected.get("status") != "ok":
            raise ValueError("Selected candidate violates the predeclared min-texel rule")
        for key, value in selected.items():
            if key != "asset_id" and expected.get(key) != value:
                raise ValueError(f"Selected record differs from candidate: {key}")
        if multi_asset:
            child_path = frozen_path(str(worker / "frozen_manifest.json"), artifacts)
            child = load(child_path)
            if (child.get("protocol") != protocol or child.get("asset_ids") != [asset["asset_id"]]
                    or child.get("external_baselines_read") is not False or child.get("selection_rule") != SELECTION):
                raise ValueError("Worker freeze does not use the same new independent protocol")
            child_selection = child["selection_candidates"]
            child_candidates_path = frozen_path(child_selection["path"], artifacts)
            if artifacts[str(child_candidates_path)] != child_selection["sha256"]:
                raise ValueError("Worker candidate-list hash differs")
            child_candidates = load(child_candidates_path)
            child_candidates = child_candidates["candidates"] if isinstance(child_candidates, dict) else child_candidates
            if sorted(child_candidates, key=lambda r: r["id"]) != sorted(subset, key=lambda r: r["id"]):
                raise ValueError("Cohort candidate portfolio differs from the new worker freeze")
            if child["assets"][0].get("selected") != selected:
                raise ValueError("Cohort selected record differs from new worker freeze")
            for path, expected_hash in child["artifacts"].items():
                resolved = frozen_path(path, artifacts)
                if artifacts[str(resolved)] != expected_hash:
                    raise ValueError("Cohort freeze does not preserve a worker artifact hash")
        rows.append({**checked[selected["id"]], "execution_state": state})
        selection_checks.append({"asset_id": asset["asset_id"], "selected": selected["id"],
                                 "execution_state": state,
                                 "feasible_candidates": len(checked), "all_candidates": len(subset)})
    if sha256(manifest_path) != manifest_hash:
        raise ValueError("Frozen manifest changed during verification")
    return manifest, rows, {"manifest_sha256": manifest_hash, "artifact_count": len(artifacts),
                            "selection_checks": selection_checks, "all_frozen_hashes_verified": True,
                            "declared_asset_count": len(asset_ids), "all_assets_terminal": True,
                            "all_executions_succeeded": all(r["execution_state"] != "execution_failed" for r in rows),
                            "successful_output_count": sum(r["status"] == "ok" for r in rows),
                            "no_feasible_output_count": sum(r["status"] == "no_feasible_output" for r in rows),
                            "execution_failure_count": sum(r["status"] == "execution_failed" for r in rows)}


def clamped(row: dict) -> dict:
    return {**row, **{k: max(1., float(row[k])) for k in ("l2_stretch", "linf_stretch") if k in row}}


def pair_counts(ours: list[dict], theirs: list[dict]) -> dict:
    result = {}
    for key, _, direction, tolerance in METRICS:
        counts = dict(wins=0, ties=0, losses=0, unavailable=0)
        for a, b in zip(ours, theirs, strict=True):
            if a.get("status") != "ok" or b.get("status") != "ok":
                counts["unavailable"] += 1
                continue
            delta = clamped(a)[key] - clamped(b)[key]
            if abs(delta) <= tolerance:
                counts["ties"] += 1
            elif (direction == "lower" and delta < 0) or (direction == "higher" and delta > 0):
                counts["wins"] += 1
            else:
                counts["losses"] += 1
        result[key] = counts
    return result


def aggregate(name: str, rows: list[dict]) -> dict:
    valid = [r for r in rows if r.get("status") == "ok"]
    return {"method": name, "attempted_n": len(rows), "valid_n": len(valid),
            **{k: fmean(clamped(r)[k] for r in valid) if len(valid) == len(rows) else None for k, _, _, _ in METRICS},
            "runtime_seconds": None, "peak_memory_mb": None}


def compare(root: Path, baseline_path: Path, methods: list[str] | None = None,
            expected_assets: int | None = None, expected_asset_ids: list[str] | None = None) -> Path:
    root = root.resolve()
    output = root / "comparison"
    if output.exists():
        raise FileExistsError("Refusing to overwrite a comparison")
    methods = methods or ["xatlas_official"]
    if len(set(methods)) != len(methods) or any(m not in BASELINES for m in methods):
        raise ValueError("Choose distinct supported original baselines")
    manifest, ours, verification = verify_freeze(root, expected_assets, expected_asset_ids)
    # No external file is opened before the complete verification above.
    baseline_hash = sha256(baseline_path)
    document = load(baseline_path)
    baseline_assets = {a["id"]: a for a in document["assets"]}
    all_rows, counts, checks = {}, {}, []
    for method in methods:
        rows = []
        for asset in manifest["assets"]:
            external = baseline_assets.get(asset["asset_id"])
            if external is None:
                rows.append({"asset_id": asset["asset_id"], "status": "missing_baseline"})
                checks.append({"asset_id": asset["asset_id"], "method": method, "input_hash_matches": None})
                continue
            common = external.get("common_input", {})
            hashes = [common[k] for k in ("physical_obj_sha256", "native_obj_sha256") if common.get(k)]
            if not hashes or any(value != asset["mesh_sha256"] for value in hashes):
                raise ValueError(f"Baseline input hash differs: {asset['asset_id']}")
            if bool(common.get("source_texture")) != bool(asset.get("source_texture_path")):
                raise ValueError("Baseline input signal mode differs")
            if asset.get("source_texture_path") and sha256(Path(common["source_texture"])) != sha256(Path(asset["source_texture_path"])):
                raise ValueError("Baseline source texture differs")
            raw = next((m for m in external.get("methods", []) if m["id"] == method), None)
            row = {"asset_id": asset["asset_id"], "id": method,
                   "status": raw.get("status") if raw else "missing_baseline"}
            if row.get("status") == "ok":
                for key, _, _, _ in METRICS:
                    row[key] = finite(raw.get(key), f"baseline {key}")
                same(row["texture_texel_ratio"], row["texture_texels"] / asset["input_texture_texels"],
                     "baseline texel-ratio denominator")
            row["runtime_seconds"] = row["peak_memory_mb"] = None
            rows.append(row)
            checks.append({"asset_id": asset["asset_id"], "method": method, "input_hash_matches": True})
        all_rows[method] = rows
        counts[method] = pair_counts(ours, rows)
    if sha256(baseline_path) != baseline_hash:
        raise ValueError("Baseline changed during comparison")
    # Recheck frozen file hashes after the external read to catch concurrent writers.
    for path, expected in manifest["artifacts"].items():
        if sha256(Path(path)) != expected:
            raise ValueError("Frozen artifact changed during comparison")
    if sha256(root / "frozen_manifest.json") != verification["manifest_sha256"]:
        raise ValueError("Frozen manifest changed during comparison")
    means = [aggregate("SharedAtlas independent size-first", ours)] + [aggregate(BASELINES[m], all_rows[m]) for m in methods]
    payload = {"protocol_note": PROTOCOL_NOTE, "asset_ids": manifest["asset_ids"],
               "selection_rule": SELECTION, "own_A_quality_preserving": False, "baseline_used_for_selection": False,
               "verification": verification, "baseline_path": str(baseline_path.resolve()), "baseline_sha256": baseline_hash,
               "means": means, "ours": ours, "baselines": all_rows, "input_checks": checks, "wins_ties_losses": counts,
               "all_win": all(p[k]["losses"] == 0 and p[k]["unavailable"] == 0 for p in counts.values() for k, _, _, _ in METRICS)
                          and all(p["texture_texels"]["wins"] == len(ours) for p in counts.values()),
               "timing_note": "Runtime and whole-process peak memory are N/A; no like-for-like end-to-end measurement was made.",
               "signal_scope": {a["asset_id"]: "native source texture" if a.get("source_texture_path")
                                else "existing procedural diagnostic RGB, not native albedo" for a in manifest["assets"]},
               "provenance_scope": "This tool verifies frozen artifact integrity and the declared selection rule. Generation-time information-flow independence also relies on the separately audited generator and source provenance; hash verification alone cannot prove it.",
               "reporting_note": "Sander stretch is clamped per asset at one only for reporting and win/tie/loss; all declared assets and failures are retained."}
    output.mkdir(exist_ok=False)
    with (output / "comparison.json").open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
    lines = ["# Frozen independent size-first comparison", "", PROTOCOL_NOTE, "",
             "| Dataset | Method | n | L2 | Linf | Texel ratio | Mean texels | SAE | FLIP | Occupancy | Runtime | Peak MB |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for row in means:
        values = []
        for key, _, _, _ in METRICS:
            value = row[key]
            values.append("N/A" if value is None else f"{value*100:.2f}%" if key in ("texture_texel_ratio", "occupancy")
                          else f"{value:,.0f}" if key == "texture_texels" else f"{value:.6f}" if key == "flip_mean" else f"{value:.4f}")
        lines.append(f"| BoxCutter | {row['method']} | {row['valid_n']}/{row['attempted_n']} | " + " | ".join(values) + " | N/A | N/A |")
    lines.extend(["", f"All protected metrics nonregressing and strictly fewer texels on every pair: **{payload['all_win']}**.", "",
                  f"Declared inputs: {verification['declared_asset_count']}; successful outputs: {verification['successful_output_count']}; "
                  f"completed without feasible output: {verification['no_feasible_output_count']}; execution failures: {verification['execution_failure_count']}.", "",
                  payload["timing_note"], "", payload["reporting_note"]])
    with (output / "comparison.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    return output / "comparison.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--baselines", type=Path, required=True)
    parser.add_argument("--method", choices=tuple(BASELINES), action="append")
    parser.add_argument("--expected-assets", type=int,
                        help="Require exactly this many declared inputs before opening any external baseline.")
    parser.add_argument("--expected-asset-ids", nargs="+",
                        help="Also verify the exact requested input cohort, independent of its presentation order.")
    args = parser.parse_args()
    print(compare(args.root, args.baselines, args.method, args.expected_assets, args.expected_asset_ids))


if __name__ == "__main__":
    main()
