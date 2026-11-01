"""One-shot dependent original-xatlas comparison, strictly after final freeze.

This process never generates candidates or influences their selection. An
interrupted/failed resumer produces only an execution-failure report and never
opens the external baseline file.
"""
from __future__ import annotations

import argparse
import ctypes
from pathlib import Path
import subprocess
import time

from tools.standalone_small_experiment import (
    METRICS, PROTECTED, aggregate_fixed, checked_manifest, clamped, digest, load,
    pair_counts, quality_passes, save_new,
)


def verify_frozen(root: Path) -> tuple[dict,dict,dict,dict]:
    status = load(root/"resume_status.json")
    if status.get("state") != "completed_and_frozen":
        raise ValueError("The repaired batch has not completed and frozen")
    manifest = checked_manifest(root)
    ids = manifest["asset_ids"]
    if (status.get("pending") or set(status.get("completed",[])) != set(ids)
            or any(status.get("results",{}).get(i,{}).get("state") != "completed" for i in ids)):
        raise ValueError("Every declared asset must complete execution before comparison")
    directory = root/"reports/cpu_short_final_v2"
    frozen = load(directory/"frozen_selection.json")
    report = load(directory/"standalone_results.json")
    if frozen["report_sha256"] != digest(directory/"standalone_results.json") or report.get("audit_passed") is not True:
        raise ValueError("Frozen report changed or lacks a passing provenance audit")
    if frozen["asset_ids"] != ids or [r["asset_id"] for r in report["assets"]] != ids:
        raise ValueError("Frozen result omitted or reordered declared inputs")
    if load(directory/"analysis_inputs.json")["compact_sha256"] != digest(root/"quality_compact/dataset_results.json"):
        raise ValueError("Candidate portfolio changed after freeze")
    for path,expected in frozen["artifacts"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Frozen selected artifact changed: {path}")
    return status,manifest,frozen,report


def metric_outcomes(ours: dict, other: dict) -> dict[str,str]:
    if ours.get("status") != "ok" or other.get("status") != "ok":
        return {key:"unavailable" for key in PROTECTED}
    left,right = clamped(ours),clamped(other)
    results = {}
    for key,_,direction,tolerance in METRICS:
        if key not in PROTECTED:
            continue
        if key not in left or key not in right:
            results[key] = "unavailable"
            continue
        delta = float(left[key])-float(right[key])
        results[key] = ("tie" if abs(delta) <= tolerance else
            "win" if (direction == "lower" and delta < 0) or (direction == "higher" and delta > 0) else "loss")
    return results


def compare_original_xatlas(root: Path, baseline_path: Path) -> Path:
    status,manifest,frozen,report = verify_frozen(root)
    # Intentionally the first baseline open in this process.
    baselines = {a["id"]:a for a in load(baseline_path)["assets"]}
    anchors = {a["asset_id"]:a for a in manifest["anchors"]}
    per_asset,ours_rows,baseline_rows = [],[],[]
    for ours in report["assets"]:
        asset_id = ours["asset_id"]
        asset = baselines.get(asset_id)
        entry = anchors[asset_id]
        mesh_hash = ((asset.get("common_input",{}).get("physical_obj_sha256")
                     or asset.get("common_input",{}).get("native_obj_sha256")) if asset else None)
        method = next((m for m in asset.get("methods",[]) if m["id"] == "xatlas_official"),None) if asset else None
        baseline = dict(method) if method else {"status":"missing_baseline"}
        if mesh_hash != entry["mesh_sha256"]:
            baseline["status"] = "input_hash_mismatch"
        outcomes = metric_outcomes(ours,baseline)
        losses = [key for key,result in outcomes.items() if result == "loss"]
        overall = ("unavailable" if "unavailable" in outcomes.values() else "loss" if losses
                   else "win" if outcomes["texture_texels"] == "win" else "tie")
        ours_rows.append(ours)
        baseline_rows.append(baseline)
        per_asset.append({"asset_id":asset_id,"overall_all_win_criterion":overall,
            "texel_result":outcomes["texture_texels"],"metric_outcomes":outcomes,"metric_losses":losses,
            "ours_constraints_pass":quality_passes(ours,entry["anchor"],manifest["profile"]["constraints"]),
            "baseline_passes_own_anchor_limits":quality_passes(baseline,entry["anchor"],manifest["profile"]["constraints"]),
            "input_hash_matches":mesh_hash == entry["mesh_sha256"],
            "ours":{**clamped(ours),"runtime_seconds":None,"peak_memory_mb":None},
            "original_xatlas":clamped(baseline),"execution_state":status["results"][asset_id]["state"]})
    count = len(manifest["asset_ids"])
    means = [aggregate_fixed("SharedAtlas standalone current",ours_rows,count),
             aggregate_fixed("Original xatlas official",baseline_rows,count)]
    means[0].update(runtime_seconds=None,peak_memory_mb=None)
    pairs = {key:value for key,value in pair_counts(ours_rows,baseline_rows).items() if key in PROTECTED}
    payload = {"asset_ids":manifest["asset_ids"],"declared_n":count,"means":means,"per_asset":per_asset,
        "wins_ties_losses":pairs,"assets_with_metric_losses":[r["asset_id"] for r in per_asset if r["metric_losses"]],
        "assets_losing_texels":[r["asset_id"] for r in per_asset if r["texel_result"] == "loss"],
        "unavailable_assets":[r["asset_id"] for r in per_asset if r["overall_all_win_criterion"] == "unavailable"],
        "baseline_path":str(baseline_path.resolve()),"baseline_sha256":digest(baseline_path),
        "frozen_selection":str(root/"reports/cpu_short_final_v2/frozen_selection.json"),
        "frozen_selection_sha256":digest(root/"reports/cpu_short_final_v2/frozen_selection.json"),
        "baseline_read_only_after_frozen_selection":True,
        "quality_note":"Post-hoc same-input comparison against original xatlas outputs, which used different quality targets; not an equal-quality controlled experiment.",
        "decision_note":"Win means fewer texels without a protected-metric loss. Any protected-metric loss is flagged, even if other metrics improve. Raw stretch is clamped to 1 only for paper-style reporting/comparison.",
        "measurement_scope":"Current standalone runtime and peak MB are N/A: inherited per-candidate values are not complete measurements of this batch. CPU-only construction/carving; no failed QAT/dither recipe is used.",
        "execution_repair_note":"Original deep-path native I/O failures were infrastructure failures, not algorithm-quality losses. Final comparison uses only the fully completed short-path recovery.",
        "original_interruption":str(root/"launcher_interruption.json")}
    directory = root/"reports/cpu_short_final_v2"
    target = directory/"original_xatlas_comparison.json"
    save_new(target,payload)
    lines = ["# Remaining 17: frozen standalone versus original xatlas", "",payload["quality_note"],"",
        "| Asset | Ours texels | Original xatlas texels | Texel result | All-win criterion | Metric losses |",
        "|---|---:|---:|---|---|---|"]
    for row in per_asset:
        lines.append(f"| {row['asset_id']} | {row['ours'].get('texture_texels','N/A')} | {row['original_xatlas'].get('texture_texels','N/A')} | {row['texel_result']} | {row['overall_all_win_criterion']} | {', '.join(row['metric_losses']) or 'none'} |")
    lines += ["",payload["decision_note"],"",payload["measurement_scope"],"",payload["execution_repair_note"]]
    with (directory/"original_xatlas_comparison.md").open("x",encoding="utf-8") as stream:
        stream.write("\n".join(lines)+"\n")
    return target


def main():
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--wait-pid",type=int,required=True)
    parser.add_argument("--baselines",type=Path,default=repository/"build/experiments/paper_corpora/boxcutter67/texture-size-final-v10/dataset_results.json")
    args = parser.parse_args()
    root = args.root.resolve()
    save_new(root/"finalizer_started.json",{"pid":args.wait_pid,"implementation":str(Path(__file__).resolve()),
        "implementation_sha256":digest(Path(__file__)),"baseline_opened":False})
    kernel = ctypes.WinDLL("kernel32",use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_ulong,ctypes.c_int,ctypes.c_ulong]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p,ctypes.c_ulong]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = None
    try:
        query = subprocess.run(["powershell","-NoProfile","-Command",
            f"(Get-CimInstance Win32_Process -Filter 'ProcessId={args.wait_pid}').CommandLine"],capture_output=True,text=True,check=True)
        if query.stdout.strip():
            if "tools.resume_standalone_remaining_batch" not in query.stdout:
                raise ValueError("Waiting PID is not the explicitly named resumer")
            handle = kernel.OpenProcess(0x00100000 | 0x1000,False,args.wait_pid)
        while True:
            status = load(root/"resume_status.json")
            if status.get("state") == "execution_failed":
                raise RuntimeError("Repaired batch has execution failures; baseline remains unopened")
            if status.get("state") == "completed_and_frozen":
                break
            if not handle or kernel.WaitForSingleObject(handle,0) != 258:
                raise RuntimeError("Resumer exited without final freeze; baseline remains unopened")
            time.sleep(10)
        result = compare_original_xatlas(root,args.baselines.resolve())
        save_new(root/"finalizer_completed.json",{"report":str(result),"report_sha256":digest(result),"baseline_opened_after_freeze":True})
        print(result,flush=True)
    except Exception as error:
        save_new(root/"finalizer_failure.json",{"error":f"{type(error).__name__}: {error}",
            "resume_status":load(root/"resume_status.json"),"no_algorithm_loss_claimed_for_execution_failure":True})
        raise
    finally:
        if handle:
            kernel.CloseHandle(handle)


if __name__ == "__main__":
    main()
