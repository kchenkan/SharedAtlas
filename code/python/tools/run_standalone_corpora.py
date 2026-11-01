"""Run the frozen standalone SharedAtlas profile on the paper corpora."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--profile",
        type=Path,
        default=repository / "configs" / "standalone_corpora_v1.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repository / "build" / "experiments" / "standalone_corpora_v1",
    )
    parser.add_argument(
        "--executable",
        type=Path,
        default=repository / "build_fill" / "sharedatlas_eval.exe",
    )
    parser.add_argument(
        "--uvatlas-tool",
        type=Path,
        default=(
            repository
            / "build"
            / "external"
            / "UVAtlas-build"
            / "bin"
            / "Release"
            / "uvatlastool.exe"
        ),
    )
    parser.add_argument("--dataset", action="append", default=[])
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--allow-implementation-update",
        action="store_true",
        help="Record and resume changed implementations in an existing corpus tree.",
    )
    parser.add_argument("--skip-runs", action="store_true")
    parser.add_argument("--skip-quality-refinement", action="store_true")
    parser.add_argument("--skip-layout-refinement", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    profile_path = args.profile.resolve()
    profile = load_json(profile_path)
    if profile.get("external_oracles_during_generation_or_selection") != []:
        parser.error("standalone profile declares an external optimization oracle")
    constraints = profile["constraints"]
    search = profile["search"]
    if float(constraints["maximum_sander_l2"]) != 1.55:
        parser.error("runner v1 requires the frozen L2 limit 1.55")
    if float(constraints["maximum_sander_linf"]) != 3.0:
        parser.error("runner v1 requires the frozen Linf limit 3.0")

    requested = set(args.dataset)
    environment = dict(os.environ)
    python_root = str((repository / "python").resolve())
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in (python_root, environment.get("PYTHONPATH", "")) if value
    )
    records: list[dict[str, Any]] = []
    for dataset in profile["datasets"]:
        dataset_id = str(dataset["id"])
        if requested and dataset_id not in requested:
            continue
        config = (repository / dataset["config"]).resolve()
        prepared_root = (repository / dataset["prepared_root"]).resolve()
        output = args.output.resolve() / dataset_id
        assets = list(map(str, dataset["source_valid_assets"]))
        if len(assets) != int(dataset["source_valid_count"]):
            raise ValueError(f"{dataset_id}: frozen valid count does not match asset list")
        command = [
            sys.executable,
            str((repository / "python" / "tools" / "run_complex10_standalone.py").resolve()),
            "--config",
            str(config),
            "--prepared-root",
            str(prepared_root),
            "--executable",
            str(args.executable.resolve()),
            "--uvatlas-tool",
            str(args.uvatlas_tool.resolve()),
            "--output",
            str(output),
            "--timeout",
            str(args.timeout),
            "--sae-samples",
            str(int(search["sae_samples"])),
            "--quality-render-size",
            str(int(search["quality_render_size"])),
            "--gutter",
            str(int(constraints["gutter_px"])),
            "--maximum-output-dimension",
            str(int(search["maximum_output_dimension"])),
            "--minimum-texture-scale",
            str(float(search["minimum_texture_scale"])),
            "--texture-scale-steps",
            str(int(search["texture_scale_steps"])),
            "--maximum-sander-l2",
            str(float(constraints["maximum_sander_l2"])),
            "--maximum-sander-linf",
            str(float(constraints["maximum_sander_linf"])),
            "--phase-steps",
            str(int(search["chart_phase_refinement"]["phase_steps"])),
            "--phase-maximum-sources",
            str(int(search["chart_phase_refinement"]["maximum_sources"])),
            "--phase-maximum-source-texel-ratio",
            str(
                float(
                    search["chart_phase_refinement"].get(
                        "maximum_source_texel_ratio", 1.25
                    )
                )
            ),
            "--phase-maximum-charts",
            str(int(search["chart_phase_refinement"]["maximum_charts"])),
            "--phase-maximum-phase-charts",
            str(int(search["chart_phase_refinement"]["maximum_phase_charts"])),
            "--boundary-maximum-axis-reduction",
            str(int(search["exact_boundary_compaction"]["maximum_axis_reduction"])),
        ]
        for weight in search["chart_phase_refinement"]["render_weights"]:
            command.extend(["--phase-render-weight", str(float(weight))])
        for asset_id in assets:
            command.extend(["--only-asset", asset_id])
        if search["chart_phase_refinement"]["enabled"]:
            command.append("--run-chart-phase-refinement")
        if search["exact_boundary_compaction"]["enabled"]:
            command.append("--run-exact-boundary-refinement")
        carving = search.get("packing_aware_carving", {})
        if carving.get("enabled"):
            command.extend(
                [
                    "--run-packing-aware-carving-refinement",
                    "--carving-maximum-sources",
                    str(int(carving.get("maximum_sources", 2))),
                    "--carving-maximum-pieces",
                    str(int(carving.get("maximum_carved_pieces", 1024))),
                    "--carving-source-policy",
                    str(carving.get("source_policy", "quality-anchor")),
                    "--carving-maximum-orders",
                    str(int(carving.get("maximum_orders", 32))),
                    "--carving-placement-beam-width",
                    str(int(carving.get("placement_beam_width", 1))),
                    "--carving-placement-branching",
                    str(int(carving.get("placement_branching", 2))),
                ]
            )
            large_chart = carving.get("large_chart_hybrid", {})
            if large_chart.get("enabled"):
                command.extend(
                    [
                        "--carving-large-chart-threshold",
                        str(int(large_chart["minimum_source_charts"])),
                        "--carving-large-chart-maximum-sources",
                        str(int(large_chart["maximum_sources"])),
                        "--carving-large-chart-maximum-orders",
                        str(int(large_chart["maximum_orders"])),
                    ]
                )
                for tile_size in large_chart["tile_sizes_px"]:
                    command.extend(
                        ["--carving-large-chart-tile-size", str(int(tile_size))]
                    )
        if args.force:
            command.append("--force")
        if args.allow_implementation_update:
            command.append("--allow-implementation-update")
        if args.skip_runs:
            command.append("--skip-runs")
        if args.skip_quality_refinement:
            command.append("--skip-quality-refinement")
        if args.skip_layout_refinement:
            command.append("--skip-layout-refinement")
        print("+", subprocess.list2cmdline(command), flush=True)
        returncode = 0
        status = "planned"
        log_path = output / "standalone_corpus_run.log"
        if not args.dry_run:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8", buffering=1) as log:
                log.write(
                    "\n=== corpus resume "
                    + datetime.now(timezone.utc).isoformat()
                    + " ===\n"
                )
                process = subprocess.Popen(
                    command,
                    cwd=repository,
                    env=environment,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )
                echo_output = True
                assert process.stdout is not None
                for line in process.stdout:
                    log.write(line)
                    if echo_output:
                        try:
                            sys.stdout.write(line)
                            sys.stdout.flush()
                        except BrokenPipeError:
                            echo_output = False
                returncode = process.wait()
            status = "complete" if returncode == 0 else "failed"
        records.append(
            {
                "dataset_id": dataset_id,
                "returncode": returncode,
                "status": status,
                "output": str(output),
                "source_valid_assets": assets,
                "command": command,
                "log": str(log_path),
            }
        )
        if returncode != 0:
            break

    manifest_path = args.output.resolve() / "run_manifest.json"
    previous_records: list[dict[str, Any]] = []
    if manifest_path.is_file():
        try:
            previous = load_json(manifest_path)
        except (OSError, json.JSONDecodeError):
            previous = {}
        if previous.get("profile_id") == profile["profile_id"]:
            previous_records = list(previous.get("records", []))
    records_by_dataset = {
        str(record["dataset_id"]): record
        for record in previous_records
        if "dataset_id" in record
    }
    records_by_dataset.update(
        {str(record["dataset_id"]): record for record in records}
    )
    manifest = {
        "profile": str(profile_path),
        "profile_id": profile["profile_id"],
        "tuning_dataset": profile["tuning_dataset"],
        "external_oracles_during_generation_or_selection": [],
        "records": list(records_by_dataset.values()),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary_manifest, manifest_path)
    print(f"wrote {manifest_path}", flush=True)
    if not args.dry_run and any(record["status"] != "complete" for record in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
