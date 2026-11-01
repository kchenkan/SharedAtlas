"""Uniform no-own-A-quality cohort, isolated CPU workers, freeze then compare.

The coordinator never selects a candidate. Each complete worker follows its
own declared min-WH rule. Interrupted or failed workers stay unavailable even
if some partial candidates had valid measurements. No baseline file is read
until every declared asset is terminal and the full cohort has been frozen.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback
from typing import Any


IMPLEMENTATIONS = (
    "python/tools/run_independent_cohort.py",
    "python/tools/run_independent_size_search.py",
    "python/tools/compare_independent_freeze.py",
    "python/tools/inventory_standalone_reconstruction_sources.py",
    "python/tools/inventory_standalone_cohort.py",
    "python/sharedatlas/independent_atlas.py",
    "python/sharedatlas/packing_aware_carving.py",
    "python/sharedatlas/paper_surface_metrics.py",
    "python/sharedatlas/paper_l2_stretch.py",
    "python/sharedatlas/stored_texture.py",
    "build_fill/sharedatlas_eval.exe",
)
TERMINAL = {"completed", "no_admissible_source", "execution_failed"}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    import hashlib
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            value.update(block)
    return value.hexdigest()


def save_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
        stream.write("\n")


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(temporary,path)


def assert_hashes(hashes: dict[str,str]) -> None:
    for path,expected in hashes.items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Frozen input/implementation changed: {path}")


def validate_population(fixed: dict, definition: dict, expected: list[str], dataset_id: str) -> None:
    declared = next(d["source_valid_assets"] for d in definition["datasets"] if d["id"] == dataset_id)
    observed = [a["id"] for a in fixed["assets"] if a.get("input_validity",{}).get("valid") is True]
    if (expected != sorted(expected) or len(expected) != len(set(expected))
            or sorted(declared) != expected or sorted(observed) != expected
            or len(observed) != len(set(observed))):
        raise ValueError("Cohort must equal every originally declared valid input, sorted by ID")


def validate_inventory_index(index: dict, expected: list[str]) -> list[dict]:
    if (index.get("completed") is not True or index.get("finalized") is not True
            or index.get("asset_count") != len(expected)):
        raise ValueError("Full declared inventory must be completed and finalized before cohort preparation")
    rows = index["assets"]
    if [r["id"] for r in rows] != expected:
        raise ValueError("Inventory does not cover the exact ordered cohort")
    for i,row in enumerate(rows):
        if row["index"] != i or row["short_index"] != f"{i:02d}":
            raise ValueError("Inventory short-index mapping changed")
        if row["status"] not in ("ready","no_sources","audit_failed"):
            raise ValueError("Inventory contains a nonterminal asset")
    return rows


def prepare(repository: Path, config_path: Path) -> Path:
    config = load(config_path)
    if config.get("external_baseline_inputs_during_generation") != [] or config["workers"] != 2:
        raise ValueError("This frozen protocol requires two workers and no external generation input")
    root = (repository/config["output_root"]).resolve()
    if root != (repository/"build/experiments/n22").resolve():
        raise ValueError("This cohort uses the explicit new short n22 root")
    fixed_path = (repository/config["fixed_input"]).resolve()
    definition_path = (repository/config["cohort_definition"]).resolve()
    index_path = (repository/config["inventory_index"]).resolve()
    fixed,index = load(fixed_path),load(index_path)
    validate_population(fixed,load(definition_path),config["expected_assets"],config["dataset_id"])
    rows = validate_inventory_index(index,config["expected_assets"])
    if index["fixed_sha256"] != digest(fixed_path):
        raise ValueError("Inventory and cohort own input bytes differ")
    # Inventory may already own this root. Never overwrite its files or an
    # earlier coordinator; only exclusive new control files are created.
    if (root/"coordinator_configuration.json").exists():
        raise FileExistsError("Cohort already prepared")
    for name in ("w","p","logs","coordinator_snapshot"):
        (root/name).mkdir(exist_ok=False)
    save_new(root/"coordinator_configuration.json",config)
    watched = {str(p):digest(p) for p in (fixed_path,definition_path,index_path,config_path.resolve())}
    implementations = {str((repository/p).resolve()):digest(repository/p) for p in IMPLEMENTATIONS}
    snapshots = {}
    for i,relative in enumerate(IMPLEMENTATIONS):
        if relative.endswith(".py"):
            target = root/"coordinator_snapshot"/f"{i:02d}_{Path(relative).name}"
            shutil.copy2(repository/relative,target)
            snapshots[str((repository/relative).resolve())] = {"path":str(target),"sha256":digest(target)}
    plans = []
    for row in rows:
        inventory = Path(row["inventory"]).resolve() if row.get("inventory") else None
        inventory_error = None
        if row["status"] == "audit_failed":
            inventory_error = row.get("error","Inventory audit failed")
        elif inventory is None or not inventory.is_file() or digest(inventory) != row["inventory_sha256"]:
            raise ValueError("Completed inventory bytes are missing or changed")
        if inventory and inventory.is_file():
            watched[str(inventory)] = digest(inventory)
        worker = root/"w"/row["short_index"]
        command = [sys.executable,"-B","-m","tools.run_independent_size_search",
            "--asset",row["id"],"--fixed",str(fixed_path),"--inventory",str(inventory),
            "--output",str(worker),"--maximum-source-geometries",str(config["maximum_source_geometries"])]
        plan = {"asset_id":row["id"],"index":row["index"],"worker_root":str(worker),
            "inventory":str(inventory) if inventory else None,"inventory_status":row["status"],
            "inventory_error":inventory_error,"command":command,"log":str(root/"logs"/f"{row['short_index']}.log"),
            "external_baseline_inputs":[]}
        path = root/"p"/f"{row['short_index']}.json"
        save_new(path,plan)
        watched[str(path)] = digest(path)
        plans.append(plan)
    save_new(root/"coordinator_lock.json",{"input_hashes":watched,"implementations":implementations,
        "implementation_snapshots":snapshots,"config_sha256":digest(root/"coordinator_configuration.json"),
        "asset_ids":config["expected_assets"],"plans":plans,"external_baselines_read":False})
    save_new(root/"progress.json",{"state":"prepared","assets":[{"asset_id":i,"state":"pending"} for i in config["expected_assets"]],
        "completed_count":0,"total":len(plans),"external_baselines_read":False})
    return root


def merge_artifact_hashes(target: dict[str,str], incoming: dict[str,str]) -> None:
    for path,value in incoming.items():
        resolved = str(Path(path).resolve())
        if resolved in target and target[resolved] != value:
            raise ValueError(f"Workers observed different bytes for a shared artifact: {resolved}")
        target[resolved] = value


def aggregate_workers(root: Path, config: dict, lock: dict, results: dict[str,dict]) -> Path:
    fixed = load((Path(__file__).resolve().parents[2]/config["fixed_input"]).resolve())
    input_assets = {a["id"]:a for a in fixed["assets"]}
    candidates,assets,artifacts,protocols = [],[],{},[]
    merge_artifact_hashes(artifacts,lock["input_hashes"])
    for asset_id in config["expected_assets"]:
        result = results[asset_id]
        if result["execution_state"] not in TERMINAL:
            raise ValueError("Cannot freeze a nonterminal asset")
        worker = Path(result["worker_root"])
        frozen_path = worker/"frozen_manifest.json"
        source_asset = input_assets[asset_id]
        mesh = Path(source_asset["mesh"]).resolve()
        texture = source_asset.get("common_input",{}).get("source_texture")
        input_resolution = int(source_asset.get("input_resolution",1024))
        entry = {"asset_id":asset_id,"mesh_path":str(mesh),"mesh_sha256":digest(mesh),
            "source_texture_path":str(Path(texture).resolve()) if texture else None,
            "input_resolution":input_resolution,
            "input_texture_texels":int(source_asset.get("input_texture_texels",input_resolution**2)),
            "execution_state":result["execution_state"],
            "selected":{"status":"execution_failed" if result["execution_state"] == "execution_failed" else "no_feasible_output"}}
        merge_artifact_hashes(artifacts,{str(mesh):digest(mesh)})
        if texture:
            merge_artifact_hashes(artifacts,{str(Path(texture).resolve()):digest(Path(texture))})
        if frozen_path.is_file():
            frozen = load(frozen_path)
            if frozen["asset_ids"] != [asset_id] or frozen.get("external_baselines_read") is not False:
                raise ValueError("Worker freeze identity/external-read declaration mismatch")
            assert_hashes(frozen["artifacts"])
            merge_artifact_hashes(artifacts,frozen["artifacts"])
            artifacts[str(frozen_path.resolve())] = digest(frozen_path)
            protocols.append(frozen["protocol"])
            child = frozen["assets"][0]
            if child["mesh_sha256"] != entry["mesh_sha256"]:
                raise ValueError("Worker input mesh differs from declared original input")
            if result["execution_state"] != "execution_failed":
                entry["selected"] = child.get("selected") or {"status":"no_feasible_output"}
            selection = frozen["selection_candidates"]
            document = load(Path(selection["path"]))
            if digest(Path(selection["path"])) != selection["sha256"]:
                raise ValueError("Worker candidate selection changed")
            child_records = document["candidates"] if isinstance(document,dict) else document
        else:
            # Preserve partial candidates and artifacts verbatim. They remain
            # unavailable at cohort level, rather than selecting after a crash.
            child_records = []
            if worker.is_dir():
                for record_path in sorted(worker.rglob("record.json")):
                    child_records.append(load(record_path))
                for path in worker.rglob("*"):
                    if path.is_file():
                        artifacts[str(path.resolve())] = digest(path)
        if any(c.get("asset_id") != asset_id for c in child_records):
            raise ValueError("Worker candidate has an incorrect or missing asset ID")
        candidates.extend(child_records)
        assets.append(entry)
    if not protocols:
        raise ValueError("No worker produced a frozen protocol; preserve failure report without comparison")
    protocol = protocols[0]
    if any(p != protocol for p in protocols[1:]):
        raise ValueError("Worker protocols differ; do not combine incompatible experiments")
    if protocol.get("own_anchor_quality_constraints") is not False or protocol.get("selection_rule") != config["policy"]["selection_rule"]:
        raise ValueError("Worker protocol retained an undeclared own-A quality gate")
    cohort_status = {"schema_version":1,"assets":[results[i] for i in config["expected_assets"]],
        "all_assets_terminal":True,"all_executions_succeeded":all(results[i]["execution_state"] != "execution_failed" for i in results),
        "external_baselines_read":False}
    save_new(root/"cohort_status.json",cohort_status)
    save_new(root/"protocol.json",protocol)
    save_new(root/"plan.json",{"asset_ids":config["expected_assets"],"worker_plans":lock["plans"],
        "coordinator_configuration":str(root/"coordinator_configuration.json"),
        "uniform_new_worker_execution":True,"preexisting_sources_reused":True,
        "old_results_relabelled_as_new":False,"external_baselines_read":False})
    save_new(root/"selection_candidates.json",{"candidates":candidates,"selection_rule":config["policy"]["selection_rule"],
        "per_asset_selection":True,"external_baselines_read":False})
    for name in ("cohort_status.json","protocol.json","plan.json","selection_candidates.json",
                 "coordinator_configuration.json","coordinator_lock.json"):
        artifacts[str((root/name).resolve())] = digest(root/name)
    for snapshot in lock["implementation_snapshots"].values():
        artifacts[snapshot["path"]] = snapshot["sha256"]
    # No root.rglob here: logs and live progress may still change after freeze.
    assert_hashes(artifacts)
    target = root/"frozen_manifest.json"
    save_new(target,{"schema_version":1,"protocol":protocol,"asset_ids":config["expected_assets"],
        "assets":assets,"selection_candidates":{"path":str(root/"selection_candidates.json"),"sha256":digest(root/"selection_candidates.json")},
        "cohort_status":{"path":str(root/"cohort_status.json"),"sha256":digest(root/"cohort_status.json")},
        "artifacts":artifacts,"external_baselines_read":False,"selection_rule":config["policy"]["selection_rule"]})
    return target


def summarize_comparison(root: Path) -> Path:
    # This reads only the already emitted post-freeze comparison, never a
    # baseline itself. It cannot affect any candidate or selected output.
    from tools.compare_independent_freeze import METRICS, clamped
    comparison = load(root/"comparison/comparison.json")
    others = {r["asset_id"]:r for r in comparison["baselines"]["xatlas_official"]}
    rows = []
    for raw in comparison["ours"]:
        ours,other = clamped(raw),clamped(others[raw["asset_id"]])
        outcomes = {}
        for key,_,direction,tolerance in METRICS:
            if ours.get("status") != "ok" or other.get("status") != "ok":
                outcomes[key] = "unavailable"
            else:
                delta = ours[key]-other[key]
                outcomes[key] = ("tie" if abs(delta) <= tolerance else "win"
                    if (direction == "lower" and delta < 0) or (direction == "higher" and delta > 0) else "loss")
        losses = [key for key,value in outcomes.items() if value == "loss"]
        rows.append({"asset_id":raw["asset_id"],"ours_status":ours["status"],"texel_result":outcomes["texture_texels"],
            "metric_outcomes":outcomes,"metric_losses":losses,"strict_all_win":not losses and outcomes["texture_texels"] == "win",
            "ours_texels":ours.get("texture_texels"),"xatlas_texels":other.get("texture_texels")})
    target = root/"comparison/per_asset_outcomes.json"
    save_new(target,{"asset_ids":comparison["asset_ids"],"rows":rows,"means":comparison["means"],
        "wins_ties_losses":comparison["wins_ties_losses"],"protocol_note":comparison["protocol_note"],
        "quality_preservation_claim":False,"runtime_and_peak_memory":"N/A"})
    lines = ["# Independent size-first: all 22 inputs", "",comparison["protocol_note"],"",
        "| Asset | Ours texels | Original xatlas texels | Texel result | Metrics with losses |",
        "|---|---:|---:|---|---|"]
    for row in rows:
        lines.append(f"| {row['asset_id']} | {row['ours_texels'] if row['ours_texels'] is not None else 'N/A'} | {row['xatlas_texels'] if row['xatlas_texels'] is not None else 'N/A'} | {row['texel_result']} | {', '.join(row['metric_losses']) if row['metric_losses'] else ('unavailable' if row['texel_result']=='unavailable' else 'none')} |")
    with (root/"comparison/per_asset_outcomes.md").open("x",encoding="utf-8") as stream:
        stream.write("\n".join(lines)+"\n")
    return target


def run(repository: Path, root: Path) -> None:
    config,lock = load(root/"coordinator_configuration.json"),load(root/"coordinator_lock.json")
    if digest(root/"coordinator_configuration.json") != lock["config_sha256"]:
        raise ValueError("Prepared cohort configuration changed")
    assert_hashes({**lock["input_hashes"],**lock["implementations"]})
    save_new(root/"coordinator_started.json",{"pid":os.getpid(),"command":sys.argv,"workers":2})
    state_lock = threading.Lock()
    states = {i:{"asset_id":i,"state":"pending"} for i in config["expected_assets"]}
    results = {}

    def update(asset_id: str, state: str):
        with state_lock:
            states[asset_id]["state"] = state
            atomic_json(root/"progress.json",{"state":"running","assets":[states[i] for i in config["expected_assets"]],
                "completed_count":sum(v["state"] in TERMINAL for v in states.values()),"total":len(states),"external_baselines_read":False})

    def worker(plan):
        asset_id = plan["asset_id"]
        result = {"asset_id":asset_id,"worker_root":plan["worker_root"],"execution_state":"execution_failed",
                  "inventory_status":plan["inventory_status"],"log":plan["log"],"runtime_seconds":None,"peak_memory_mb":None}
        update(asset_id,"running")
        started = time.perf_counter()
        try:
            assert_hashes({**lock["input_hashes"],**lock["implementations"]})
            if plan["inventory_error"]:
                raise ValueError(plan["inventory_error"])
            environment = dict(os.environ,PYTHONPATH=str(repository/"python"),PYTHONUNBUFFERED="1")
            for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
                environment[name] = str(config["blas_threads_per_worker"])
            with Path(plan["log"]).open("x",encoding="utf-8") as stream:
                completed = subprocess.run(plan["command"],cwd=repository,env=environment,stdout=stream,stderr=subprocess.STDOUT)
            result["exit_code"] = completed.returncode
            if completed.returncode:
                raise RuntimeError(f"Worker exited {completed.returncode}; see preserved log")
            frozen = load(Path(plan["worker_root"])/"frozen_manifest.json")
            if frozen["asset_ids"] != [asset_id]:
                raise ValueError("Worker returned a different asset")
            selected = frozen["assets"][0].get("selected")
            result["execution_state"] = "completed" if selected and selected.get("status") == "ok" else "no_admissible_source"
        except Exception as error:
            result.update(error=f"{type(error).__name__}: {error}",traceback=traceback.format_exc())
        result["observed_worker_wall_seconds_not_full_pipeline"] = time.perf_counter()-started
        update(asset_id,result["execution_state"])
        print(f"{asset_id}: {result['execution_state']}",flush=True)
        return result

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {pool.submit(worker,p):p["asset_id"] for p in lock["plans"]}
            for future in as_completed(futures):
                results[futures[future]] = future.result()
        assert_hashes({**lock["input_hashes"],**lock["implementations"]})
        frozen = aggregate_workers(root,config,lock,results)
        atomic_json(root/"progress.json",{"state":"frozen_awaiting_comparison","total":len(results),"completed_count":len(results),
            "assets":[states[i] for i in config["expected_assets"]],"frozen_manifest":str(frozen),"external_baselines_read":False})
        command = [sys.executable,"-B","-m","tools.compare_independent_freeze","--root",str(root),
            "--baselines",str(repository/config["comparison_after_all_terminal_and_frozen"]["path"]),
            "--method","xatlas_official","--expected-assets",str(len(config["expected_assets"])),
            "--expected-asset-ids",*config["expected_assets"]]
        with (root/"logs/comparison.log").open("x",encoding="utf-8") as stream:
            completed = subprocess.run(command,cwd=repository,env=dict(os.environ,PYTHONPATH=str(repository/"python")),
                                       stdout=stream,stderr=subprocess.STDOUT)
        if completed.returncode:
            raise RuntimeError("Post-freeze comparison failed verification; see logs/comparison.log")
        summary = summarize_comparison(root)
        atomic_json(root/"progress.json",{"state":"completed_frozen_and_compared","total":len(results),"completed_count":len(results),
            "assets":[states[i] for i in config["expected_assets"]],"summary":str(summary),"baseline_read_only_after_freeze":True})
        print(f"COMPLETE {summary}",flush=True)
    except Exception as error:
        save_new(root/"coordinator_failure.json",{"error":f"{type(error).__name__}: {error}","traceback":traceback.format_exc(),
            "results":results,"all_declared_assets":config["expected_assets"]})
        raise


def main():
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("prepare","run"))
    parser.add_argument("--config",type=Path,default=repository/"configs/independent_boxcutter22_v1.json")
    parser.add_argument("--root",type=Path,default=repository/"build/experiments/n22")
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(repository,args.config.resolve()),flush=True)
    else:
        run(repository,args.root.resolve())


if __name__ == "__main__":
    main()
