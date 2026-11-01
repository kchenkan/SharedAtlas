"""Explicit short-path recovery of the frozen remaining-17 CPU protocol.

The original launcher and failed native-path logs remain immutable. Existing
completed reconstruction manifests and registrations are reused without fitting
again. Only new work is written below build/experiments/r17w/<index>.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from tools.run_standalone_remaining_batch import assert_hashes, atomic_json, lowest_covered, midpoint_bracket
from tools.standalone_small_experiment import analyze, digest, freeze, load, save_new


def wait_for_generation_children(pids: list[int], root: Path) -> None:
    """Bind handles to the observed processes, avoiding PID-reuse ambiguity."""
    if not pids:
        return
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    for pid in pids:
        query = subprocess.run(["powershell", "-NoProfile", "-Command",
            f"(Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}').CommandLine"],
            capture_output=True, text=True, check=True)
        command = query.stdout.strip()
        if not command:
            continue
        if "tools.refine_standalone_texture_reconstruction" not in command or str(root) not in command:
            raise ValueError("Observed generation PID no longer identifies this batch")
        handle = kernel.OpenProcess(0x00100000 | 0x1000, False, pid)
        if not handle:
            continue  # The verified process may have finished during the query.
        try:
            while kernel.WaitForSingleObject(handle, 1000) == 258:
                pass
        finally:
            kernel.CloseHandle(handle)


def check_native_paths(worker: Path, asset_id: str, tiles: list[int]) -> list[str]:
    """Check actual chosen source names, not an optimistic placeholder path."""
    from tools.refine_complex10_standalone_carving import fixed_target, select_sources
    from sharedatlas.run_sota_dataset import density_repair_source_token
    fixed, compact = load(worker/"f.json"), load(worker/"c.json")
    asset, target = compact["assets"][0], fixed_target(fixed["assets"][0])
    sources = select_sources(asset, target, asset_directory=worker/"assets"/asset_id,
        maximum_l2=1.55, maximum_linf=3., maximum_sources=1, source_policy="sampling-diverse")
    paths = [str(Path(asset["mesh"]).resolve())]
    for source in sources:
        token = density_repair_source_token(source["id"])
        for tile in tiles:
            candidate_id = f"sharedatlas_packing_aware_carving_tile{tile}_o8_b1x2_{token}_k2_cert2"
            directory = worker/"assets"/asset_id/candidate_id
            paths.extend(str(directory/"provisional_01"/name) for name in ("uv.json", "validity.json"))
    if any(len(p) >= 240 for p in paths):
        raise ValueError(f"Native paths must be shorter than 240 characters: {[(len(p),p) for p in paths]}")
    return paths


def reusable_manifest(path: Path) -> dict | None:
    if not path.is_file():
        return None
    manifest = load(path)
    if manifest.get("completed") is not True:
        return None
    configuration = Path(manifest["configuration"])
    if digest(configuration) != manifest["configuration_sha256"]:
        raise ValueError("Existing reconstruction configuration changed")
    config = load(configuration)
    assert_hashes({p: config["input_hashes"][key] for key,p in config["input_paths"].items()})
    if (config.get("external_baseline_inputs") != [] or config["solver"]["quadrature_per_axis"] != 4
            or config["solver"]["maximum_iterations"] != 96 or config["solver"]["quantization_passes"] != 4
            or config["solver"]["training_domain"] != "quadrature"):
        raise ValueError("Existing reconstruction is not the declared frozen CPU protocol")
    for candidate in manifest["candidates"]:
        if candidate.get("uv") and digest(Path(candidate["uv"])) != candidate["uv_sha256"]:
            raise ValueError("Existing candidate UV changed")
        texture = candidate.get("stored_texture")
        if texture and digest(Path(texture["path"])) != texture["sha256"]:
            raise ValueError("Existing candidate RGB8 changed")
    return manifest


def resume_asset(repository: Path, root: Path, worker: Path, asset_id: str, fingerprints: dict) -> dict:
    original = root/"asset_runs"/asset_id
    pipeline = load(root/"batch_configuration.json")["pipeline"]
    fixed, compact = worker/"f.json", worker/"c.json"
    anchor_hash = digest(fixed)
    outcome = {"asset_id": asset_id, "state": "running", "short_root": str(worker), "stages": [],
               "reused_manifests": [], "external_baselines_read": False}
    started = time.perf_counter()
    environment = dict(os.environ, PYTHONPATH=str(repository/"python"), PYTHONUNBUFFERED="1")
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        environment[name] = str(pipeline["blas_threads_per_worker"])
    records, manifests = [], []

    def checkpoint():
        outcome["wall_seconds"] = time.perf_counter()-started
        atomic_json(worker/"resume_status.json",outcome)

    def run(module, arguments, label):
        assert_hashes(fingerprints)
        if digest(fixed) != anchor_hash:
            raise ValueError("Frozen own A changed")
        argv = [sys.executable,"-B","-m",module,*arguments]
        logfile = worker/"logs"/f"{label}.log"
        print(f"{asset_id}: {label}",flush=True)
        before = time.perf_counter()
        with logfile.open("x",encoding="utf-8") as stream:
            result = subprocess.run(argv,cwd=repository,env=environment,stdout=stream,stderr=subprocess.STDOUT)
        outcome["stages"].append({"label":label,"command":argv,"exit_code":result.returncode,
                                   "log":str(logfile),"wall_seconds":time.perf_counter()-before})
        checkpoint()
        if result.returncode:
            raise RuntimeError(f"Execution stage {label} failed; see {logfile}")

    def generate(label, factors=None):
        old_manifest = original/"reconstruction"/label/"search_manifest.json"
        manifest = reusable_manifest(old_manifest)
        path = old_manifest
        if manifest is not None:
            outcome["reused_manifests"].append({"path":str(path),"sha256":digest(path)})
        else:
            directory = worker/"generation"/label
            arguments = ["--fixed",str(original/"generation_inputs/fixed.json"),
                "--compact",str(original/"generation_inputs/compact.json"),"--asset",asset_id,
                "--output",str(directory),"--candidate-namespace","r17s2"+label,
                "--maximum-iterations","96","--quadrature-per-axis","4","--quantization-passes","4",
                "--training-domain","quadrature","--generic-view-weight","0",
                "--sae-samples","200000","--quality-render-size","512"]
            arguments += ["--intrinsic-stretch-frontier"] if factors is None else ["--relative-scales",*map(str,factors)]
            run("tools.refine_standalone_texture_reconstruction",arguments,label)
            path = directory/"search_manifest.json"
            manifest = reusable_manifest(path)
            if manifest is None:
                raise ValueError("Generation did not complete")
        batch = [{**c,"batch_manifest":str(path)} for c in manifest["candidates"]]
        records.extend(batch)
        manifests.append({"path":str(path),"search_seconds":manifest.get("search_seconds",0.)})
        return batch

    checkpoint()
    try:
        initial = generate("initial")
        minimum = min(float(c["relative_factor"]) for c in initial)
        bracket = midpoint_bracket(initial,minimum)
        for index in range(pipeline["maximum_quality_boundary_midpoints"]):
            if bracket is None:
                break
            low,high = bracket
            middle = (low+high)/2
            batch = generate(f"boundary{index+1}",[1.,middle])
            measured = next(c for c in batch if c.get("relative_factor") == middle)
            if measured.get("certified") is True:
                bracket = (low,middle)
            elif measured.get("status") == "quality_rejected":
                bracket = (middle,high)
            else:
                break
        chosen = lowest_covered(records)
        outcome.update(attempted_candidates=len(records),certified_intermediates=sum(c.get("certified") is True for c in records),
                       generation_manifests=manifests,reconstruction_source=chosen["candidate_id"] if chosen else None)
        if chosen:
            existing = next((m for m in load(compact)["assets"][0]["methods"] if m["id"] == chosen["candidate_id"]),None)
            if existing:
                provenance = load(Path(existing["provenance"]))
                if (provenance.get("candidate_metadata") != chosen["batch_manifest"]
                        or provenance.get("candidate_metadata_sha256") != digest(Path(chosen["batch_manifest"]))):
                    raise ValueError("Existing registration is not bound to the reused reconstruction")
                outcome["reused_registration"] = existing["id"]
            else:
                run("tools.register_standalone_candidate",["--fixed",str(fixed),"--compact",str(compact),
                    "--asset",asset_id,"--source-method",chosen["source_method_id"],"--candidate-id",chosen["candidate_id"],
                    "--candidate-label","SharedAtlas CPU reconstruction source","--candidate-uv",chosen["uv"],
                    "--candidate-metadata",chosen["batch_manifest"],"--generator","standalone_reconstruction_density",
                    "--quality-target","own-fixed","--preserve-fixed-anchor","--retain-only",
                    "--prepared-root",str(worker/"no_repeats"),"--search-seconds",str(sum(m["search_seconds"] for m in manifests)),
                    "--sae-samples","200000","--quality-render-size","512"],"register")
        outcome["native_paths"] = check_native_paths(worker,asset_id,pipeline["tile_sizes"])
        run("tools.refine_complex10_standalone_carving",["--fixed",str(fixed),"--compact",str(compact),
            "--only-asset",asset_id,"--source-policy","sampling-diverse","--maximum-sources","1",
            "--maximum-orders","8","--maximum-provisional-candidates","2","--maximum-carved-pieces","1024",
            "--timeout","1800","--require-texel-improvement","--tile-size","128","--tile-size","256",
            "--prepared-root",str(worker/"no_repeats"),"--sae-samples","200000","--quality-render-size","512"],"carving")
        outcome["state"] = "completed"
    except Exception as error:
        outcome.update(state="execution_failed",error=f"{type(error).__name__}: {error}",traceback=traceback.format_exc())
    outcome["fixed_anchor_unchanged"] = digest(fixed) == anchor_hash
    checkpoint()
    return outcome


def main():
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=repository/"build/experiments/standalone_remaining17_20261029")
    parser.add_argument("--short-root",type=Path,default=repository/"build/experiments/r17w")
    parser.add_argument("--wait-generation-pid",type=int,action="append",default=[])
    args = parser.parse_args()
    root, short = args.root.resolve(),args.short_root.resolve()
    if short.exists() or not short.is_relative_to(repository/"build/experiments"):
        raise ValueError("Short worker root must be new and below build/experiments")
    config,lock = load(root/"batch_configuration.json"),load(root/"batch_lock.json")
    fingerprints = {**lock["implementations"],str(Path(__file__).resolve()):digest(Path(__file__))}
    assert_hashes(fingerprints)
    save_new(root/"resume_protocol_v2.json",{"reason":"Native Windows path-length repair, no algorithm/quality change",
        "short_root":str(short),"source":str(Path(__file__).resolve()),"implementations":fingerprints,
        "original_configuration_sha256":digest(root/"batch_configuration.json"),"wait_generation_pids":args.wait_generation_pid,
        "reuse_completed_reconstruction":True,"external_baselines_read":False})
    atomic_json(root/"resume_status.json",{"state":"waiting_for_original_generation","completed":[],"pending":config["expected_assets"]})
    wait_for_generation_children(args.wait_generation_pid,root)
    short.mkdir()
    workers = {}
    for index,asset_id in enumerate(config["expected_assets"]):
        worker = short/f"{index:02d}"
        worker.mkdir()
        (worker/"logs").mkdir()
        (worker/"no_repeats").mkdir()
        original = root/"asset_runs"/asset_id
        shutil.copy2(original/"fixed_1024/dataset_results.json",worker/"f.json")
        compact = load(original/"quality_compact/dataset_results.json")
        compact["experiment"].update(standalone_quality_target_path=str(worker/"f.json"),
                                    standalone_quality_target_sha256=digest(worker/"f.json"))
        save_new(worker/"c.json",compact)
        save_new(worker/"input_lineage.json",{"original_fixed":str(original/"fixed_1024/dataset_results.json"),
            "original_fixed_sha256":digest(worker/"f.json"),"original_compact":str(original/"quality_compact/dataset_results.json"),
            "original_compact_sha256":digest(original/"quality_compact/dataset_results.json"),
            "changes":"Only compact own-anchor path metadata; all method rows and artifact references retained."})
        workers[asset_id] = worker
    ids,results = config["expected_assets"],{}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(resume_asset,repository,root,workers[i],i,fingerprints):i for i in ids}
        for future in as_completed(futures):
            asset_id = futures[future]
            try:
                results[asset_id] = future.result()
            except Exception as error:
                results[asset_id] = {"asset_id":asset_id,"state":"execution_failed","error":repr(error)}
            atomic_json(root/"resume_status.json",{"state":"running","results":results,
                "completed":list(results),"pending":[i for i in ids if i not in results],"external_baselines_read":False})
            print(f"RESUME {len(results)}/{len(ids)} {asset_id}: {results[asset_id]['state']}",flush=True)
    if any(r["state"] != "completed" or not r.get("fixed_anchor_unchanged") for r in results.values()):
        atomic_json(root/"resume_status.json",{"state":"execution_failed","results":results,
            "completed":list(results),"pending":[],"external_baselines_read":False})
        raise RuntimeError("One or more execution stages failed; no external comparison is authorized")
    compact_path = root/"quality_compact/dataset_results.json"
    compact = load(compact_path)
    compact["assets"] = [load(workers[i]/"c.json")["assets"][0] for i in ids]
    compact["experiment"]["short_path_resume"] = {"protocol":str(root/"resume_protocol_v2.json"),
        "results":results,"external_baseline_inputs":[],"measurement_scope":config["pipeline"]["measurement_scope"]}
    atomic_json(compact_path,compact)
    analyze(root,"cpu_short_final_v2")
    frozen = freeze(root,"cpu_short_final_v2")
    atomic_json(root/"resume_status.json",{"state":"completed_and_frozen","results":results,
        "completed":ids,"pending":[],"frozen_selection":str(frozen),"external_baselines_read":False})
    print(f"FROZEN {frozen}",flush=True)


if __name__ == "__main__":
    main()
