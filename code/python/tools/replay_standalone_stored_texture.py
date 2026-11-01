"""Recertify an unchanged own rigid layout using a same-geometry stored texture."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from sharedatlas.stored_texture_retile import GENERATOR, VERSION, replay_stored_texture
from tools.standalone_small_experiment import checked_manifest, digest, load, save_new


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--asset", required=True)
    parser.add_argument("--source-method", required=True)
    parser.add_argument("--layout-method", required=True)
    parser.add_argument("--candidate-namespace", required=True)
    parser.add_argument("--search-seconds", type=float, default=0.0,
                        help="Additional already-completed own search cost not yet charged to the registered direct source.")
    parser.add_argument("--prepared-root", type=Path, default=repository / "data/external/boxcutter/prepared")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9]{1,24}", args.candidate_namespace):
        parser.error("namespace must contain 1-24 letters/digits")
    if not math.isfinite(args.search_seconds) or args.search_seconds < 0:
        parser.error("additional search seconds must be nonnegative and finite")
    root = args.root.resolve()
    if not root.is_relative_to((repository / "build/experiments").resolve()):
        parser.error("root must be a prepared experiment below build/experiments")
    manifest = checked_manifest(root)
    fixed = root / "fixed_1024/dataset_results.json"
    compact = root / "quality_compact/dataset_results.json"
    document = load(compact)
    asset = next(a for a in document["assets"] if a["id"] == args.asset)
    source = next(m for m in asset["methods"] if m["id"] == args.source_method)
    layout = next(m for m in asset["methods"] if m["id"] == args.layout_method)
    if any(m.get("status") != "ok" or m.get("standalone_no_external_oracle") is not True for m in (source, layout)):
        raise ValueError("both parents must be successful independent own candidates")
    source_uv = Path(source["provenance"]).resolve().parent / "uv.json"
    layout_uv = Path(layout["provenance"]).resolve().parent / "uv.json"
    tracked = [fixed, compact, source_uv, layout_uv, Path(source["provenance"]), Path(layout["provenance"])]
    hashes = {str(p.resolve()): digest(p) for p in tracked}
    artifact = replay_stored_texture(load(layout_uv), load(source_uv))
    implementation = {"helper": digest(repository / "python/sharedatlas/stored_texture_retile.py"),
                      "tool": digest(Path(__file__)),
                      "registrar": digest(repository / "python/tools/register_standalone_candidate.py")}
    identity = {"version": VERSION, "source_uv_sha256": digest(source_uv), "layout_uv_sha256": digest(layout_uv),
                "implementation": implementation, "namespace": args.candidate_namespace}
    token = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    candidate_id = f"sharedatlas_standalone_stored_retile_{args.candidate_namespace}_{token}"
    staging = root / "stored_texture_replay" / candidate_id
    destination = root / "quality_compact/assets" / args.asset / candidate_id
    if staging.exists() or destination.exists() or any(m["id"] == candidate_id for m in asset["methods"]):
        raise FileExistsError("Refusing to overwrite a replay candidate or staging directory")
    for p, expected in hashes.items():
        if digest(Path(p)) != expected:
            raise ValueError(f"Replay input changed: {p}")
    staging.mkdir(parents=True, exist_ok=False)
    uv = staging / "uv.json"
    metadata = staging / "search_manifest.json"
    save_new(uv, artifact)
    command = [sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:]]
    save_new(metadata, {"version": VERSION, "external_baseline_inputs": [], "input_hashes": hashes,
                        "implementation_hashes": implementation, "candidates": [{
                            "candidate_id": candidate_id, "uv": str(uv), "uv_sha256": digest(uv),
                            "command": command, "generator": GENERATOR, "external_baseline_inputs": [],
                            "source_method_id": args.source_method, "layout_parent_method_id": args.layout_method,
                            "source_geometry_sha256": artifact["stored_texture_retile"]["source_geometry_sha256"],
                            "layout_geometry_sha256": artifact["stored_texture_retile"]["layout_geometry_sha256"]}]})
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, (str(repository / "python"), environment.get("PYTHONPATH"))))
    subprocess.run([sys.executable, "-B", str(repository / "python/tools/register_standalone_candidate.py"),
                    "--fixed", str(fixed), "--compact", str(compact), "--asset", args.asset,
                    "--source-method", args.source_method, "--layout-parent-method", args.layout_method,
                    "--candidate-id", candidate_id, "--candidate-label", "SharedAtlas same-geometry RGB8 rigid retiling",
                    "--candidate-uv", str(uv), "--candidate-metadata", str(metadata), "--generator", GENERATOR,
                    "--quality-target", "own-fixed", "--preserve-fixed-anchor", "--prepared-root", str(args.prepared_root.resolve()),
                    "--sae-samples", str(document["experiment"].get("sae_samples", 200000)),
                    "--quality-render-size", str(document["experiment"].get("quality_render_size", 512)),
                    "--search-seconds", str(args.search_seconds)], cwd=repository, env=environment, check=True)
    for p, expected in hashes.items():
        if Path(p) != compact and digest(Path(p)) != expected:
            raise ValueError(f"Protected replay input changed: {p}")
    if digest(fixed) != manifest["frozen_fixed_json_sha256"]:
        raise ValueError("Frozen own anchor changed")
    updated = load(compact)
    selected_asset = next(a for a in updated["assets"] if a["id"] == args.asset)
    result = next(m for m in selected_asset["methods"] if m["id"] == candidate_id)
    save_new(staging / "completed.json", {"completed": True, "candidate_id": candidate_id,
                                           "fixed_sha256": digest(fixed), "candidate": result,
                                           "old_inputs_unchanged": True, "external_baseline_inputs": []})
    print(json.dumps({"candidate_id": candidate_id, "completed": str(staging / "completed.json")}, indent=2))


if __name__ == "__main__":
    main()
