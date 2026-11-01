"""One supplemental Saw QA only; never construct/repack a layout or rewrite old results."""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import inspect
import json
from pathlib import Path
import time
import traceback

from tools import run_conditioned_current_cohort as original

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "build/experiments/saw_gutter3_fallback_20261031"
SOURCE = ROOT / "python/tools/run_conditioned_current_cohort.py"
SOURCE_SHA256 = "ce7077b7519261a3f797a454938a321b7b38f0b98590791391aad214e3c4fcfd"
ASSET = "saw_bidenhander_sword"
CANDIDATE = "sharedatlas_similarity_density_sharedatlas_8start_ap0d00000_2577of64_pxp0d00000_pyp0d00000"
BASELINES = ("chameleon_reference", "fastatlas_official_shader_port", "xatlas_official")
QUALITY = dict(sae_samples=200000, render_size=512, pixels_per_degree=67., padding=2,
               comparison_absolute_tolerance=1e-8, comparison_relative_tolerance=1e-9)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def map_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check_hashes(hashes):
    for path, expected in hashes.items():
        if digest(path) != expected:
            raise ValueError(f"Immutable input changed: {path}")


def gutter3_helper():
    """Compile a private function with exactly two literal mutations; leave source untouched."""
    if digest(SOURCE) != SOURCE_SHA256:
        raise ValueError("Frozen QA source digest differs")
    tree = ast.parse(inspect.getsource(original.certify_selected))
    before = copy.deepcopy(tree)
    command, threshold = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.List):
            for left, right in zip(node.elts, node.elts[1:]):
                if isinstance(left, ast.Constant) and left.value == "--gutter":
                    if not isinstance(right, ast.Constant) or right.value != "4":
                        raise ValueError("Unexpected original gutter command")
                    command.append(right)
        if (isinstance(node, ast.Compare) and isinstance(node.left, ast.Subscript)
                and isinstance(node.left.slice, ast.Constant) and node.left.slice.value == "minimum_gutter_px"
                and len(node.comparators) == 1 and isinstance(node.comparators[0], ast.BinOp)):
            expression = node.comparators[0]
            if not (isinstance(expression.op, ast.Sub) and isinstance(expression.left, ast.Constant)
                    and expression.left.value == 4 and isinstance(expression.right, ast.Constant)
                    and expression.right.value == 1e-9):
                raise ValueError("Unexpected original gutter threshold")
            threshold.append(expression.left)
    if len(command) != 1 or len(threshold) != 1:
        raise ValueError("Expected exactly one command and one gutter threshold")
    command[0].value, threshold[0].value = "3", 3
    namespace = dict(original.__dict__)
    exec(compile(ast.fix_missing_locations(tree), str(SOURCE) + ":private-g3", "exec"), namespace)
    return namespace["certify_selected"], before, tree


def audit_inputs():
    """Read-only freeze/identity audit; no algorithm, native validator, renderer or output writes."""
    from sharedatlas.stored_texture import geometry_sha256
    import numpy as np
    from PIL import Image

    control, worker = ROOT / "build/experiments/guarded47d", ROOT / "build/g47d/w38"
    lock, frozen = load(control / "lock.json"), load(worker / "frozen_manifest.json")
    hashes = dict(lock["implementations"])
    for path in (SOURCE, Path(__file__), control / "lock.json", control / "configuration.json",
                 control / "p/38.json", worker / "frozen_manifest.json", control / "q/38/result.json",
                 ROOT / "build/experiments/guarded_native_g4_pilot_v2/summary.json",
                 ROOT / "python/sharedatlas/carved_lineage_qa.py"):
        hashes[str(path.resolve())] = digest(path)
    if digest(SOURCE) != SOURCE_SHA256 or hashes[str(SOURCE)] != SOURCE_SHA256:
        raise ValueError("Original QA implementation changed")
    check_hashes(hashes)
    outcome, plan, old = load(worker / "outcome.json"), load(control / "p/38.json"), load(control / "q/38/result.json")
    config, selected = load(control / "configuration.json"), outcome["selected"]
    if digest(control / "lock.json") != "730cb79565a242394135c15fd8a4e6fb1480862810425d01cc7dfea05562e107":
        raise ValueError("Original D lock digest differs")
    if (digest(worker / "frozen_manifest.json") != "c5365787305a602c262a45e22062937a44b8b72a3c2b732a4c40243d3458f005"
            or digest(control / "q/38/result.json") != "777c85377b0a5766e400781af1f1dacf79fd4e3b27aa49a97058432efcc6e538"):
        raise ValueError("Original D freeze or final status record changed")
    if (plan["index"], plan["asset_id"], plan["dataset"]) != (38, ASSET, "sketchfab64"):
        raise ValueError("Only the original Saw38 input is permitted")
    if (outcome["asset_id"] != ASSET or selected.get("status") != "ok"
            or selected.get("selected_candidate_id") != CANDIDATE or old["status"] != "final_qa_failed"
            or old["worker_manifest_sha256"] != digest(worker / "frozen_manifest.json")
            or config["quality_reporting"] != QUALITY):
        raise ValueError("Unexpected selected identity, source freeze, status or quality protocol")
    for key in ("mesh", "source_texture"):
        hashes[plan[key]] = plan[key + "_sha256"]
    for row in (selected, *(outcome["initial_baselines"][name] for name in BASELINES)):
        if row.get("status") != "ok":
            raise ValueError("All original baseline and selected outputs must be present")
        directory = Path(row["provenance"]).parent
        for path in (directory / "uv.json", Path(row["provenance"]), Path(row["quality_metrics"]),
                     Path(load(row["quality_metrics"])["artifacts"]["atlas"])):
            hashes[str(path)] = frozen["artifacts"][str(path)]
    hashes[str(worker / "outcome.json")] = frozen["artifacts"][str(worker / "outcome.json")]
    check_hashes(hashes)
    proofs = {}
    source_uv = Path(selected["provenance"]).parent / "uv.json"
    source_png = Path(load(selected["quality_metrics"])["artifacts"]["atlas"])
    document = load(source_uv)
    if (len(document["faces"]) != 6002 or document.get("repeat_groups") or document.get("merged_boundary_orbits")
            or document.get("texture_retiling") or any(f.get("canonical_face", f["face"]) != f["face"] for f in document["faces"])):
        raise ValueError("Unexpected reuse, carving or physical face count")
    for label, prefix in (("old_v10", ROOT / "build/experiments/paper_corpora/sketchfab64/texture-size-final-v10"),
                          ("D", worker / "o"), ("g4_pilot", ROOT / "build/g4p2/w38/o")):
        directory = prefix / "assets" / ASSET / CANDIDATE
        uv, png = directory / "uv.json", Path(load(directory / "quality_metrics.json")["artifacts"]["atlas"])
        for path in (uv, png, directory / "quality_metrics.json", directory / "run_provenance.json"):
            hashes[str(path)] = digest(path)
        with Image.open(source_png) as a, Image.open(png) as b:
            same_pixels = a.mode == b.mode == "RGB" and np.array_equal(np.asarray(a), np.asarray(b))
        proofs[label] = dict(uv=str(uv), png=str(png), geometry_equal=geometry_sha256(document) == geometry_sha256(load(uv)),
                             actual_rgb8_equal=same_pixels, uv_sha256=digest(uv), png_sha256=digest(png))
        if not proofs[label]["geometry_equal"] or not same_pixels:
            raise ValueError(f"Selected output identity mismatch: {label}")
    pilot = load(ROOT / "build/experiments/guarded_native_g4_pilot_v2/summary.json")
    if next(row for row in pilot["assets"] if row["index"] == 38)["status"] != "no_certified_feasible_final":
        raise ValueError("Original g4 pilot status changed")
    check_hashes(hashes)
    return dict(plan=plan, selected=selected, baselines=outcome["initial_baselines"], proofs=proofs, hashes=hashes)


def prepare():
    inputs = audit_inputs()
    TARGET.mkdir(parents=True, exist_ok=False)
    save(TARGET / "configuration.json", dict(version="Saw-existing-output-posthoc-g3-v1", quality_reporting=QUALITY,
         output_root=str(TARGET), inputs=inputs["hashes"], inputs_sha256=map_digest(inputs["hashes"])))


def run():
    from sharedatlas.carved_lineage_qa import validate_native_certificate

    config, auth = load(TARGET / "configuration.json"), load(TARGET / "root_authorization.json")
    inputs = audit_inputs()
    if (config["quality_reporting"] != QUALITY or config["output_root"] != str(TARGET)
            or config["inputs"] != inputs["hashes"] or config["inputs_sha256"] != map_digest(inputs["hashes"])
            or auth != dict(approved_by="root", config_sha256=digest(TARGET / "configuration.json"),
                            inputs_sha256=config["inputs_sha256"], action="one_Saw_existing_output_g3_QA_only")):
        raise ValueError("Root authorization must bind this exact config and current immutable inputs")
    marker = TARGET / "started.json"
    with marker.open("x", encoding="utf-8") as stream:
        json.dump(dict(algorithm_rerun=False, native_packing_permitted=False), stream)
    begun = time.perf_counter()
    result = dict(status="failed", algorithm_rerun=False, new_method_time=None, old_status_rewritten=False,
                  original_D_status="final_qa_failed", original_g4_pilot_status="no_certified_feasible_final",
                  required_selected_gutter_px=3, baseline_gutter_px=4, same_output_proofs=inputs["proofs"], baselines={})
    try:
        helper, _, _ = gutter3_helper()
        for name in BASELINES:
            directory = TARGET / name
            directory.mkdir()
            qa = original.certify_selected(config, inputs["plan"], inputs["baselines"][name], directory)
            qa["strict_native_certificate"] = validate_native_certificate(load(directory / "independent_native_validity.json"), gutter_px=4)
            result["baselines"][name] = {**qa, "selected": {**qa["selected"], "id": name, "status": "ok"}}
        directory = TARGET / "selected_g3"
        directory.mkdir()
        result["selected_qa"] = helper(config, inputs["plan"], inputs["selected"], directory)
        result["selected_qa"]["strict_native_certificate"] = validate_native_certificate(load(directory / "independent_native_validity.json"), gutter_px=3)
        from sharedatlas.run_sota_dataset import dominance_guard_checks, quality_guard_targets
        baselines = [result["baselines"][name]["selected"] for name in BASELINES]
        candidate = {**result["selected_qa"]["selected"], "status": "ok"}
        quality, storage = dominance_guard_checks(baselines, candidate)
        result["fresh_baseline_guard"] = dict(quality_pass=quality, storage_pass=storage,
            targets=quality_guard_targets(baselines), maximum_texture_texels=min(b["texture_texels"] for b in baselines),
            minimum_occupancy=max(b["occupancy"] for b in baselines))
        if not quality or not storage:
            raise ValueError("Unchanged independent baseline dominance guard rejected fallback")
        result["status"] = "accepted_posthoc_gutter3_only_not_g4"
    except Exception:
        result["error"] = traceback.format_exc()
    finally:
        try:
            check_hashes(inputs["hashes"])
            result["immutable_inputs_unchanged"] = True
        except Exception:
            result.update(status="failed", immutable_inputs_unchanged=False, input_error=traceback.format_exc())
        result["supplemental_QA_seconds_not_method_time"] = time.perf_counter() - begun
        save(TARGET / "result.json", result)
        save(TARGET / "frozen_manifest.json", dict(inputs=inputs["hashes"], artifacts={str(p): digest(p)
            for p in TARGET.rglob("*") if p.is_file() and p.name != "frozen_manifest.json"}))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif run()["status"] != "accepted_posthoc_gutter3_only_not_g4":
        raise SystemExit(1)
