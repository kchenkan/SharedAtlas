"""Read-only independent audit and the single per-output paper result ledger.

Never constructs a layout or measures a method. Refuses to run until all five
supplements and the complete common QA pass have frozen. Historical attempts
are retained separately from the predeclared final per-case selections.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "build/experiments/paper_final_authoritative_20261031_v1"
FIXED = ROOT / "build/experiments/fixed_budget_timeout5_v2"
D = ROOT / "build/experiments/guarded47d"
POSTHOC = ROOT / "build/experiments/guarded47d_carved_posthoc_v2"
PILOT = ROOT / "build/experiments/guarded_native_g4_pilot_v2"
SAW = ROOT / "build/experiments/saw_gutter3_fallback_20261031"
BASES = ("chameleon_reference", "fastatlas_official_shader_port", "xatlas_official")
METHODS = (*BASES, "conditioned", "standalone")
METRICS = ("l2_stretch", "linf_stretch", "texture_texel_ratio", "texture_texels",
           "sae_rgb255", "flip_mean", "occupancy")
LABELS = dict(zip(METHODS, ("Chameleon", "FastAtlas", "xatlas", r"\ours", r"Standalone \ours")))
TOL = {"l2_stretch": 5e-5, "linf_stretch": 5e-5, "texture_texel_ratio": 1e-12,
       "texture_texels": 1e-9, "sae_rgb255": 1e-6, "flip_mean": 5e-7,
       "occupancy": 1e-12, "runtime_seconds": 1e-9, "peak_memory_mib": 1e-9}
SEEN: dict[str, dict] = {}
MANIFESTS: set[str] = set()


def absolute(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def bind(path, expected=None):
    path = absolute(path)
    stat = path.stat()
    key = str(path)
    previous = SEEN.get(key)
    if previous and (stat.st_size, stat.st_mtime_ns) != (previous["bytes"], previous["mtime_ns"]):
        raise ValueError(f"Input changed during final audit: {path}")
    if previous is None:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1048576), b""):
                digest.update(block)
        previous = {"sha256": digest.hexdigest(), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        SEEN[key] = previous
    if expected is not None and previous["sha256"] != expected:
        raise ValueError(f"Frozen evidence hash mismatch: {path}")
    return {"path": key, "sha256": previous["sha256"]}


def read(path):
    bind(path)
    return json.loads(absolute(path).read_text(encoding="utf-8"))


def manifest(path):
    path = absolute(path)
    if str(path) in MANIFESTS:
        return
    data = read(path)
    if not isinstance(data.get("artifacts"), dict) or not data["artifacts"]:
        raise ValueError(f"Expected a nonempty frozen artifact manifest: {path}")
    for filename, expected in data.get("artifacts", {}).items():
        bind(filename, expected)
    for field in ("inputs", "implementations", "watched"):
        for filename, expected in data.get(field, {}).items():
            if isinstance(expected, str) and len(expected) == 64:
                bind(filename, expected)
    for field in ("worker_manifests", "fresh_worker_manifests"):
        for folder, expected in data.get(field, {}).items():
            child = absolute(folder) / "frozen_manifest.json"
            bind(child, expected)
            manifest(child)
    MANIFESTS.add(str(path))


def measured(path, expected_seconds=None, expected_peak=None):
    report = read(path)
    seconds, peak = report.get("runtime_seconds"), report.get("peak_memory_mb")
    complete = report.get("measurement_complete") is True and all(
        isinstance(value, (int, float)) and math.isfinite(value) and value > 0 for value in (seconds, peak))
    if not complete:
        return {"measurement_complete": False, "runtime_seconds": seconds, "peak_memory_mib": peak,
                "performance": bind(path), "missing_measurement_retained": True}
    if expected_seconds is not None and not math.isclose(seconds, expected_seconds, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"Cost changed between QA and measured output: {path}")
    if expected_peak is not None and not math.isclose(peak, expected_peak, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"Peak changed between QA and measured output: {path}")
    floors = [report.get("sampled_tree_peak_working_set_mib")]
    floors += [process.get("native_peak_working_set_mib") for process in report.get("processes", [])]
    floors += [report.get("parent_native_peak_working_set_mib")]
    floors = [float(value) for value in floors if isinstance(value, (int, float)) and math.isfinite(value)]
    if not floors or not math.isclose(max(floors), peak, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"Published peak is not the measured tree/native floor: {path}")
    if report.get("sample_interval_seconds") != .1:
        raise ValueError(f"The declared observer period changed: {path}")
    return {"measurement_complete": True, "runtime_seconds": seconds, "peak_memory_mib": peak,
            "performance": bind(path), "construction_scope": report.get("construction_scope", report.get("runtime_scope")),
            "common_final_QA_is_not_new_method_time": True}


def quality(row):
    output = {key: float(row[key]) for key in METRICS}
    if not all(math.isfinite(value) for value in output.values()):
        raise ValueError("Nonfinite quality/storage value")
    return output


def output_binding(uv, png, *, expected_uv=None, expected_png=None):
    from PIL import Image
    document = read(uv)
    with Image.open(png) as image:
        if image.mode != "RGB" or image.size != (document["atlas_width"], document["atlas_height"]):
            raise ValueError(f"Actual stored RGB8 dimensions/mode mismatch: {png}")
    return {"uv": bind(uv, expected_uv), "rgb8": bind(png, expected_png),
            "actual_width": document["atlas_width"], "actual_height": document["atlas_height"],
            "actual_stored_texels": document["atlas_width"] * document["atlas_height"],
            "physical_faces": len(document["faces"])}


def from_pipeline(row):
    uv = Path(row["provenance"]).parent / "uv.json"
    metrics = read(row["quality_metrics"])
    return uv, metrics["artifacts"]["atlas"]


def semantic_output_proof(a, b):
    """Compare actual outputs, allowing only JSON/provenance serialization changes."""
    import numpy as np
    from PIL import Image
    from sharedatlas.stored_texture import geometry_sha256
    auv, apng = from_pipeline(a)
    buv, bpng = from_pipeline(b)
    adoc, bdoc = read(auv), read(buv)

    def partition(doc):
        groups = {}
        for face in doc["faces"]:
            groups.setdefault(face["chart"], []).append(face["face"])
        return sorted(tuple(sorted(group)) for group in groups.values())

    with Image.open(apng) as ai, Image.open(bpng) as bi:
        pixels = ai.mode == bi.mode == "RGB" and np.array_equal(np.asarray(ai), np.asarray(bi))
    checks = {"status": a["status"] == b["status"] == "ok",
        "geometry": geometry_sha256(adoc) == geometry_sha256(bdoc),
        "UV_partition": partition(adoc) == partition(bdoc),
        "WH": (adoc["atlas_width"], adoc["atlas_height"]) == (bdoc["atlas_width"], bdoc["atlas_height"]),
        "all_actual_RGB8_pixels": pixels,
        "quality_storage": all(math.isclose(a[key], b[key], rel_tol=1e-9, abs_tol=1e-8) for key in METRICS)}
    if not all(checks.values()):
        raise ValueError(f"Final Abra baseline reference differs from the table baseline: {checks}")
    return {"checks": checks, "a_uv": bind(auv), "b_uv": bind(buv), "a_png": bind(apng), "b_png": bind(bpng)}


def source_binding(plan):
    result = {"mesh": bind(plan["mesh"], plan.get("mesh_sha256")),
              "input_resolution": plan["input_resolution"], "input_texture_texels": plan["input_texture_texels"]}
    if plan.get("source_texture"):
        result["source_texture"] = bind(plan["source_texture"], plan.get("source_texture_sha256"))
    return result


def independent_certificate(path, gutter, reported, output, allocation=None):
    from sharedatlas.carved_lineage_qa import validate_native_certificate
    certificate = read(path)
    validate_native_certificate(certificate, gutter_px=gutter)
    if (certificate["atlas_width"], certificate["atlas_height"], certificate["triangle_count"]) != (
            output["actual_width"], output["actual_height"], output["physical_faces"]):
        raise ValueError("Independent certificate does not bind the selected geometry dimensions/faces")
    divisor = allocation if allocation is not None else reported["texture_texels"]
    if not math.isclose(certificate["unique_covered_pixels"] / divisor, reported["occupancy"], rel_tol=1e-9, abs_tol=1e-8):
        raise ValueError("Reported occupancy is not the independent actual native coverage")
    return {"certificate": bind(path), "required_gutter_px": gutter,
            "minimum_gutter_px": certificate["minimum_gutter_px"],
            "actual_unique_covered_pixels": certificate["unique_covered_pixels"]}


def fixed_records():
    config, summary = read(FIXED / "configuration.json"), read(FIXED / "summary.json")
    qa_rows = {row["index"]: row for row in summary["results"]}
    records = []
    if set(qa_rows) != set(range(235)):
        raise ValueError("Final fixed-budget cases are incomplete")
    for entry in sorted(config["plans"], key=lambda row: row["index"]):
        qa = qa_rows[entry["index"]]
        plan = read(entry["plan"])
        worker = Path(entry["worker"])
        outcome = read(worker / "outcome.json")
        bind(worker / "frozen_manifest.json", qa["worker_manifest_sha256"])
        result = {"mode": "fixed-budget", "dataset": entry["dataset"], "asset_id": entry["asset_id"],
                  "method": entry["method"], "status": qa["status"], "source": source_binding(plan),
                  "qa": bind(FIXED / "q" / f"{entry['index']:03d}.json"),
                  "selection_origin": "authorized_complete_supplement" if entry["fresh_supplement"] else "original_uncensored_execution",
                  "cost": measured(worker / "performance.json", qa.get("runtime_seconds"), qa.get("peak_memory_mib")),
                  "quality": None, "output": None}
        if qa["status"] == "ok":
            result["quality"] = quality(qa["selected"])
            result["output"] = output_binding(qa["actual_uv"], qa["actual_png"],
                expected_uv=qa["actual_uv_sha256"], expected_png=qa["actual_png_sha256"])
            if not all(qa["algorithm_vs_common_QA_checks"].values()):
                raise ValueError("Common fixed-budget QA did not bind intrinsic selection metrics")
            for filename, expected in qa["same_new_output_complete_cost_binding"].items():
                bind(filename, expected)
            result["native_QA"] = independent_certificate(FIXED / "q" / f"{entry['index']:03d}" / "native.json",
                4, result["quality"], result["output"], plan["input_resolution"] ** 2)
            result["allocated_width"] = result["allocated_height"] = plan["input_resolution"]
        else:
            result["failure_reason"] = qa.get("error", "No independently accepted selected output")
            result["algorithm_outcome"] = bind(worker / "outcome.json")
            result["algorithm_error"] = outcome.get("error")
            result["intrinsic_candidate_failure_statuses"] = [
                {k: candidate.get(k) for k in ("id", "status", "error", "native_returncode", "native_error")}
                for candidate in outcome["rows"] if candidate.get("status") != "ok"]
            if outcome.get("selected") and outcome["selected"].get("status") == "ok":
                result["rejected_selected_output"] = output_binding(outcome["selected"]["uv_path"], outcome["selected"]["png_path"])
        records.append(result)
    return records


def texture_records():
    config = read(D / "configuration.json")
    jar = read("build/experiments/jar_xatlas_supplement_20261031/summary.json")
    jar_cost = jar["supplement"]["matched_construction_cost"]
    if not jar["supplement"]["same_current_output_and_quality"] or not jar["supplement"]["semantic_proof"]["same_output_verified"]:
        raise ValueError("The new Jar baseline has no exact current-output construction proof")
    records, outcomes = [], {}
    for entry in config["plans"]:
        index, asset_id = entry["index"], entry["asset_id"]
        plan = read(entry["plan"])
        manifest(Path(entry["worker"]) / "frozen_manifest.json")
        outcome = read(Path(entry["worker"]) / "outcome.json")
        outcomes[asset_id] = outcome
        original_qa = read(D / "q" / f"{index:02d}" / "result.json")
        for method in BASES:
            evidence = original_qa["baselines"][method]
            actual = evidence["actual"]
            proof = evidence.get("previous_construction_proof", {})
            cost = proof.get("reuse_construction_cost")
            if method == "xatlas_official" and asset_id == "jar_with_dragon":
                cost = jar_cost
            elif cost and not proof.get("all_exact"):
                raise ValueError("Baseline cost reuse lacks the exact current-output proof")
            record = {"mode": "texture-size", "dataset": entry["dataset"], "asset_id": asset_id, "method": method,
                      "status": actual["status"], "source": source_binding(plan), "quality": None, "output": None,
                      "qa": bind(D / "q" / f"{index:02d}" / "result.json"),
                      "cost": {"measurement_complete": False, "runtime_seconds": None, "peak_memory_mib": None,
                               "reason": "No exact-output standalone constructor cost for this actual failed status"}}
            if cost:
                record["cost"] = measured(cost["performance_path"], cost["runtime_seconds"], cost["peak_memory_mb"])
            if actual["status"] == "ok":
                uv, png = from_pipeline(actual)
                record.update(quality=quality(actual), output=output_binding(uv, png),
                              exact_constructor_output_proof=proof if asset_id != "jar_with_dragon" or method != "xatlas_official"
                              else jar["supplement"]["semantic_proof"])
            records.append(record)
        construction_selected = outcome["selected"]
        if asset_id == "abra":
            qa_path = PILOT / "q/22/result.json"
            qa = read(qa_path)
            if qa["status"] != "ok" or not all(qa["fresh_baseline_guard"][key] for key in ("quality_pass", "storage_pass")):
                raise ValueError("Abra repaired output has not passed its own full independent QA")
            baseline_linkage = {name: semantic_output_proof(qa["initial_baselines"][name], original_qa["baselines"][name]["actual"])
                               for name in BASES}
            original_selected = qa["algorithm_outcome"]["selected"]
            construction_selected = original_selected
            selected, worker = qa["selected"], ROOT / "build/g4p2/w22"
            uv, png = from_pipeline(original_selected)
            output = output_binding(uv, png, expected_uv=qa["new_selected_uv_sha256"], expected_png=qa["new_selected_actual_png_sha256"])
            bind(worker / "frozen_manifest.json", qa["worker_manifest_sha256"])
            cost = measured(worker / "performance.json", qa["runtime_seconds"], qa["peak_memory_mib"])
            native = independent_certificate(PILOT / "q/22/native_validity.json", 4, selected, output)
            origin, gutter = "own_measured_native4_repair_output", 4
        elif asset_id == "saw_bidenhander_sword":
            qa_path = SAW / "result.json"
            qa = read(qa_path)
            if qa["status"] != "accepted_posthoc_gutter3_only_not_g4" or not qa["immutable_inputs_unchanged"]:
                raise ValueError("Saw existing-output fallback has not passed every unchanged non-gutter gate")
            selected, worker = qa["selected_qa"]["selected"], Path(entry["worker"])
            uv, png = from_pipeline(outcome["selected"])
            output = output_binding(uv, png, expected_uv=qa["selected_qa"]["original_uv_sha256"], expected_png=selected["actual_rgb8_sha256"])
            native = independent_certificate(SAW / "selected_g3/independent_native_validity.json", 3, selected, output)
            bind(worker / "frozen_manifest.json", original_qa["worker_manifest_sha256"])
            cost = measured(worker / "performance.json", original_qa["runtime_seconds"], original_qa["peak_memory_mib"])
            origin, gutter = "original_D_output_posthoc_g3_no_new_method_time", 3
        else:
            qa_path = POSTHOC / "q" / f"{index:02d}" / "result.json"
            qa = read(qa_path)
            if not qa["accepted"]:
                raise ValueError(f"Unexpected non-repaired D rejection: {asset_id}")
            selected, worker = qa["selected"], Path(entry["worker"])
            uv, png = from_pipeline(outcome["selected"])
            binding = qa["same_D_selected_output_cost_binding"]
            output = output_binding(uv, png, expected_uv=binding["selected_uv_sha256"], expected_png=binding["actual_selected_rgb8_sha256"])
            bind(worker / "performance.json", binding["performance_sha256"])
            bind(worker / "frozen_manifest.json", binding["D_worker_manifest_sha256"])
            cost = measured(worker / "performance.json", binding["runtime_seconds"], binding["peak_memory_mib"])
            if qa["is_carved"]:
                if not all(qa["fresh_baseline_guard_rechecked"].values()):
                    raise ValueError("Uniform carved QA did not recheck the original quality/storage guard")
                native_path = qa_path.parent / "native_validity.json"
            else:
                native_path = D / "q" / f"{index:02d}" / "independent_native_validity.json"
            native = independent_certificate(native_path, 4, selected, output)
            origin, gutter = "original_D_output_uniform_v2_QA", 4
        records.append({"mode": "texture-size", "dataset": entry["dataset"], "asset_id": asset_id,
            "method": "conditioned", "status": "ok", "source": source_binding(plan), "output": output,
            "quality": quality(selected), "cost": cost,
            "qa": bind(qa_path), "selection_origin": origin, "accepted_gutter_px": gutter,
            "selected_candidate_id": construction_selected.get("selected_candidate_id", construction_selected.get("id")),
            "candidate_provenance": bind(construction_selected["provenance"]),
            "texel_exact_splitting_selected": bool(construction_selected.get("packing_aware_carving")),
            "original_D_status": original_qa["status"], "original_D_status_overwritten": False})
        records[-1]["native_QA"] = native
        if asset_id == "abra":
            records[-1]["repair_fresh_baselines_match_final_table_references"] = baseline_linkage
    for dataset, root in (("boxcutter67", ROOT / "build/experiments/perf22v2"),
                          ("sketchfab64", ROOT / "build/experiments/s25a")):
        summary = read(root / "summary.json")
        for entry in summary["assets"]:
            worker, verify = Path(entry["worker"]), entry["verification"]
            if verify.get("worker_manifest_sha256"):
                bind(worker / "frozen_manifest.json", verify["worker_manifest_sha256"])
            manifest(worker / "frozen_manifest.json")
            selection = read(worker / "selection.json")
            row = dict(selection["selected"])
            if dataset == "boxcutter67":
                if not verify["verified"] or not verify["geometry_identical_to_n22"] or not verify["selected_RGB8_pixels_identical_to_n22"]:
                    raise ValueError("Box standalone did not independently bind its actual measured output")
                row.update(verify["quality_metrics_reused"])
                png = selection["output_texture"]
            else:
                if not verify["measurement_complete"] or not verify["actual_selected_RGB8_exact"]:
                    raise ValueError("Sketch standalone actual RGB8/output binding missing")
                row.update(verify["selected"])
                png = selection["texture_path"]
            source = next(e for e in config["plans"] if e["asset_id"] == entry["asset_id"] and e["dataset"] == dataset)
            plan = read(source["plan"])
            output = output_binding(row["uv_path"], png)
            records.append({"mode": "texture-size", "dataset": dataset, "asset_id": entry["asset_id"], "method": "standalone",
                "status": "ok", "source": source_binding(plan), "output": output,
                "quality": quality(row), "cost": measured(worker / "performance.json", verify["runtime_seconds"], verify["peak_memory_mb"]),
                "native_QA": independent_certificate(row["validity_path"], 4, row, output),
                "qa": bind(root / "summary.json"), "selection_origin": "audited_frozen_standalone_integer_and_fitted_study"})
    return records, outcomes


def aggregate(records):
    valid = [row for row in records if row["status"] == "ok"]
    complete = [row for row in records if row["cost"]["measurement_complete"]]
    valid_complete = [row for row in valid if row["cost"]["measurement_complete"]]
    result = {"attempted_n": len(records), "valid_n": len(valid), "complete_measurement_n": len(complete),
              "valid_complete_measurement_n": len(valid_complete),
              "failed_assets": [{"asset_id": row["asset_id"], "status": row["status"], "reason": row.get("failure_reason")} for row in records if row["status"] != "ok"]}
    result["quality_means"] = {key: statistics.mean(max(1., row["quality"][key]) if key.startswith("l2_") or key.startswith("linf_")
        else row["quality"][key] for row in valid) for key in METRICS} if valid else None
    for field in ("runtime_seconds", "peak_memory_mib"):
        result[field] = statistics.mean(row["cost"][field] for row in valid_complete) if valid and len(valid) == len(valid_complete) else None
        result[field + "_all_attempts"] = statistics.mean(row["cost"][field] for row in complete) if len(complete) == len(records) else None
    return result


def rankings(rows, full_n, fixed):
    result = {}
    for key in (*METRICS, "runtime_seconds", "peak_memory_mib"):
        if fixed and key in ("texture_texels", "texture_texel_ratio"):
            result[key] = {"not_ranked": "controlled equal allocation"}
            continue
        eligible = [row for row in rows if row["valid_n"] == full_n and row.get(key) is not None]
        eligible.sort(key=lambda row: -row[key] if key == "occupancy" else row[key])
        tiers = []
        for row in eligible:
            if not tiers or abs(row[key] - tiers[-1][0][key]) > TOL[key]:
                tiers.append([])
            tiers[-1].append(row)
        result[key] = {"best_bold": [row["method"] for row in tiers[0]] if tiers else [],
                       "second_underline": [row["method"] for row in tiers[1]] if len(tiers) > 1 else [],
                       "full_population_n": full_n, "absolute_tolerance": TOL[key]}
    return result


def paired(a, b):
    a = {row["asset_id"]: row for row in a if row["status"] == "ok"}
    b = {row["asset_id"]: row for row in b if row["status"] == "ok"}
    ids = sorted(a.keys() & b.keys())
    result = {"n": len(ids), "asset_ids": ids, "metrics": {}}
    def value(row, key):
        raw = row["quality"][key]
        return max(1., raw) if key in ("l2_stretch", "linf_stretch") else raw
    for key in METRICS:
        better = -1 if key == "occupancy" else 1
        diffs = [better * (value(a[k], key) - value(b[k], key)) for k in ids]
        result["metrics"][key] = {"own_mean": statistics.mean(value(a[k], key) for k in ids),
                                  "baseline_mean": statistics.mean(value(b[k], key) for k in ids),
                                  "wins": sum(value < -TOL[key] for value in diffs),
                                  "ties": sum(abs(value) <= TOL[key] for value in diffs),
                                  "losses": sum(value > TOL[key] for value in diffs)}
    result["summed_texel_reduction"] = 1 - sum(a[k]["quality"]["texture_texels"] for k in ids) / sum(b[k]["quality"]["texture_texels"] for k in ids)
    return result


def ablation_records(texture, outcomes):
    """Quality/storage only: initialization counters are not full-method costs."""
    records, summaries = [], {}
    entries = {(e["dataset"], e["asset_id"]): e for e in read(D / "configuration.json")["plans"]}
    for dataset in ("boxcutter67", "sketchfab64"):
        full = [r for r in texture if r["dataset"] == dataset and r["method"] == "conditioned" and r["status"] == "ok"]
        common, excluded = [], []
        for result in full:
            entry = entries[dataset, result["asset_id"]]
            qa = read(D / "q" / f"{entry['index']:02d}" / "result.json")
            linked = all(outcomes[result["asset_id"]]["own_initial"][name]["status"] == "ok"
                and qa["own_initial"][name]["old_output_proof"]["all_semantic_fields_match"]
                and all(qa["own_initial"][name]["old_output_proof"]["checks"].values())
                for name in ("sharedatlas_8start", "sharedatlas_8start_adaptive"))
            if linked:
                common.append(result)
            else:
                excluded.append({"asset_id": result["asset_id"],
                    "reason": "No exact historical initialization-output linkage for the predeclared common ablation subset; not an invalid input or a failed final method output",
                    "current_own_initial_statuses": {name: outcomes[result["asset_id"]]["own_initial"][name]["status"]
                        for name in ("sharedatlas_8start", "sharedatlas_8start_adaptive")},
                    "proof": qa["own_initial"]})
        if len(common) != (22 if dataset == "boxcutter67" else 24):
            raise ValueError("The common valid ablation population changed; investigate before publication")
        for result in common:
            asset = result["asset_id"]
            entry = entries[dataset, asset]
            qa = read(D / "q" / f"{entry['index']:02d}" / "result.json")
            for variant, name in (("core", "sharedatlas_8start"), ("adaptive", "sharedatlas_8start_adaptive")):
                proof = qa["own_initial"][name]["old_output_proof"]
                if not proof["all_semantic_fields_match"] or not all(proof["checks"].values()) or proof["old_cost_reused"]:
                    raise ValueError("Ablation initial-output semantic linkage is not established")
                row = outcomes[asset]["own_initial"][name]
                uv, png = from_pipeline(row)
                records.append({"mode": "texture-size-ablation", "dataset": dataset, "asset_id": asset,
                    "method": variant, "status": "ok", "quality": quality(row), "output": output_binding(uv, png),
                    "source": result["source"], "qa": bind(D / "q" / f"{entry['index']:02d}" / "result.json"),
                    "old_initial_output_semantic_proof": proof,
                    "cost": {"measurement_complete": False, "runtime_seconds": None, "peak_memory_mib": None,
                             "reason": "No isolated full raw-to-RGB8 ablation-constructor measurement; intrinsic native counters not reused"}})
            records.append({**result, "mode": "texture-size-ablation", "method": "full"})
        rows = [{"method": variant, **aggregate([r for r in records if r["dataset"] == dataset and r["method"] == variant])}
                for variant in ("core", "adaptive", "full")]
        for row in rows:
            row.update(row["quality_means"])
        core, adaptive, complete = rows
        summaries[dataset] = {"common_valid_n": len(common), "asset_ids": sorted(r["asset_id"] for r in common),
            "excluded_from_historical_matched_initialization_ablation": excluded,
            "rows": rows, "quality_storage_only_no_partial_cost_comparison": True,
            "adaptive_reduction_relative_to_core": 1 - adaptive["texture_texels"] / core["texture_texels"],
            "full_reduction_relative_to_core": 1 - complete["texture_texels"] / core["texture_texels"],
            "core_description": "uniform density, eight-start quality ensemble and its existing silhouette compaction",
            "adaptive_description": "same initialization plus adaptive chart density",
            "full_description": "additional quality-conditioned phase/global refinement and texel-exact splitting"}
    return records, summaries


def main():
    progress = read(FIXED / "progress.json")
    if progress.get("state") != "completed_frozen" or progress.get("algorithm_completed") != 5 or progress.get("final_QA_completed") != 235:
        raise RuntimeError("Wait for ALL5 method clocks and the235-entry common QA to finish and freeze")
    if read(SAW / "result.json")["status"] != "accepted_posthoc_gutter3_only_not_g4":
        raise RuntimeError("Saw fallback is not independently accepted")
    if TARGET.exists():
        raise FileExistsError("Never overwrite the authoritative final evidence ledger")
    bind(Path(__file__))
    bind(ROOT / "python/tests/test_finalize_sharedatlas_results_20261031.py")
    bind(ROOT / "python/tools/verify_saw_gutter3_fallback.py")
    # Independent integrity validation, now strictly outside every method clock.
    for root in (FIXED, ROOT / "build/experiments/fixed_budget_full47_v1", D, POSTHOC, PILOT,
                 SAW, ROOT / "build/experiments/jar_xatlas_supplement_20261031"):
        manifest(root / "frozen_manifest.json")
    for index in (22, 38):
        manifest(ROOT / "build/g4p2" / f"w{index}" / "frozen_manifest.json")
    fixed = fixed_records()
    texture, outcomes = texture_records()
    records = fixed + texture
    identities = {(r["mode"], r["dataset"], r["asset_id"], r["method"]) for r in records}
    if len(records) != 470 or len(identities) != 470:
        raise ValueError("Exactly47 cases ×5 methods ×2 modes must be retained once")
    tables, pairings, claims = {}, {}, {}
    for mode in ("fixed-budget", "texture-size"):
        tables[mode], pairings[mode] = {}, {}
        for dataset, n in (("boxcutter67", 22), ("sketchfab64", 25)):
            group = [row for row in records if row["mode"] == mode and row["dataset"] == dataset]
            rows = []
            for method in METHODS:
                subset = [row for row in group if row["method"] == method]
                if len(subset) != n:
                    raise ValueError("An attempted case disappeared")
                values = aggregate(subset)
                rows.append({"method": method, **values, **(values["quality_means"] or {})})
            tables[mode][dataset] = {"rows": rows, "rankings": rankings(rows, n, mode == "fixed-budget")}
            pairings[mode][dataset] = {method: {baseline: paired([r for r in group if r["method"] == method],
                [r for r in group if r["method"] == baseline]) for baseline in BASES} for method in ("conditioned", "standalone")}
    for dataset in ("boxcutter67", "sketchfab64"):
        claims[dataset] = {}
        for method in ("conditioned", "standalone"):
            ours = [r for r in texture if r["dataset"] == dataset and r["method"] == method and r["status"] == "ok"]
            denominator = sum(min(r["quality"]["texture_texels"] for r in texture if r["asset_id"] == own["asset_id"]
                and r["dataset"] == dataset and r["method"] in BASES and r["status"] == "ok") for own in ours)
            numerator = sum(r["quality"]["texture_texels"] for r in ours)
            claims[dataset][method] = {"n": len(ours), "sum_texels": numerator, "sum_per_asset_smallest_baseline_texels": denominator,
                                       "summed_texel_reduction": 1 - numerator / denominator}
    claims["total"] = {method: {"n": sum(claims[d][method]["n"] for d in ("boxcutter67", "sketchfab64")),
        "summed_texel_reduction": 1 - sum(claims[d][method]["sum_texels"] for d in ("boxcutter67", "sketchfab64")) /
        sum(claims[d][method]["sum_per_asset_smallest_baseline_texels"] for d in ("boxcutter67", "sketchfab64"))}
        for method in ("conditioned", "standalone")}
    claims["selected_splitting"] = {dataset: sum(bool(r.get("texel_exact_splitting_selected")) for r in texture
        if r["dataset"] == dataset and r["method"] == "conditioned" and r["status"] == "ok")
        for dataset in ("boxcutter67", "sketchfab64")}
    campaign = read(FIXED / "campaign_240_attempts.json")
    if campaign["attempted_n"] != 240 or len(campaign["attempts"]) != 240:
        raise ValueError("Original fixed-budget censored attempts were not retained")
    campaign_ids = {(r["attempt_kind"], r["index"]) for r in campaign["attempts"]}
    if campaign_ids != ({("original", i) for i in range(235)} |
                        {("supplement", i) for i in (117, 118, 158, 182, 183)}):
        raise ValueError("The 240-attempt campaign no longer matches the predeclared supplement scope")
    for attempt in campaign["attempts"]:
        bind(attempt["performance"], attempt["performance_sha256"])
        bind(attempt["outcome"], attempt["outcome_sha256"])
        resource = measured(attempt["performance"], attempt["runtime_seconds"], attempt["peak_memory_mib"])
        if resource["measurement_complete"] != attempt["measurement_complete"]:
            raise ValueError("Historical attempt resource completeness was altered")
    # Every accepted final output needs its own complete cost, never an imputed old cost.
    gaps = [{k: r[k] for k in ("mode", "dataset", "asset_id", "method", "status", "cost")}
            for r in records if r["status"] == "ok" and not r["cost"]["measurement_complete"]]
    if gaps:
        raise ValueError(f"Accepted output-cost bindings missing: {gaps}")
    ablation_cases, ablation = ablation_records(texture, outcomes)
    report = {"version": "authoritative-per-output-paper-ledger-v1", "no_algorithm_or_method_measurement_run": True,
        "records": records, "tables": tables, "pairings": pairings, "claims": claims,
        "ablation_records": ablation_cases, "ablation_quality_storage_only": ablation,
        "fixed_campaign": campaign, "texture_conditioned_campaign": {"original47": bind(D / "summary.json"),
            "two_g4_repair_attempts_including_failed_Saw": bind(PILOT / "summary.json"),
            "Saw_posthoc_QA_not_a_new_algorithm_attempt": bind(SAW / "result.json")},
        "counts": {"final_records": 470, "fixed_method_attempts_including_censored_history": 240,
                   "texture_conditioned_attempts_including_repair_history": 49,
                   "accepted_gutter3_cases": [r["asset_id"] for r in texture if r.get("accepted_gutter_px") == 3]},
        "rank_policy": "Only same full22/full25 cohorts, distinct numerical-tolerance tiers, controlled fixed allocations not ranked",
        "integrity": {"unique_files_hashed": len(SEEN), "manifests_verified": len(MANIFESTS)}, "input_bindings": SEEN}
    for filename, snapshot in SEEN.items():
        stat = Path(filename).stat()
        if (stat.st_size, stat.st_mtime_ns) != (snapshot["bytes"], snapshot["mtime_ns"]):
            raise ValueError(f"Evidence changed before final report write: {filename}")
    TARGET.mkdir(parents=True)
    with (TARGET / "results.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"counts": report["counts"], "claims": claims, "tables": tables, "integrity": report["integrity"]}, indent=2))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
