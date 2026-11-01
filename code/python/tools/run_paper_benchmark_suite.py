"""Run the two predeclared paper modes over every locally ready corpus."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite",
        type=Path,
        default=repository / "configs" / "paper_benchmark_suite.json",
    )
    parser.add_argument(
        "--executable",
        type=Path,
        default=repository / "build" / "sharedatlas_eval.exe",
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
    parser.add_argument(
        "--output",
        type=Path,
        default=repository / "build" / "experiments" / "paper_corpora",
    )
    parser.add_argument("--dataset", action="append", default=[])
    parser.add_argument(
        "--mode", action="append", choices=("fixed-budget", "texture-size"), default=[]
    )
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--sae-samples", type=int, default=200_000)
    parser.add_argument("--quality-render-size", type=int, default=512)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    suite_path = args.suite.resolve()
    suite = load_json(suite_path)
    requested_datasets = set(args.dataset)
    requested_modes = set(args.mode) or set(suite["modes"])
    output_root = args.output.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    python_root = str((repository / "python").resolve())
    environment["PYTHONPATH"] = os.pathsep.join(
        value
        for value in [python_root, environment.get("PYTHONPATH", "")]
        if value
    )
    records: list[dict[str, Any]] = []

    for dataset in suite["datasets"]:
        if requested_datasets and dataset["id"] not in requested_datasets:
            continue
        config = (repository / dataset["config"]).resolve()
        prepared_root = (repository / dataset["prepared_root"]).resolve()
        if not config.is_file() or not prepared_root.is_dir():
            records.append(
                {
                    "dataset_id": dataset["id"],
                    "status": "blocked",
                    "reason": dataset["availability"],
                    "config": str(config),
                    "prepared_root": str(prepared_root),
                }
            )
            continue
        for mode_id in suite["modes"]:
            if mode_id not in requested_modes:
                continue
            mode = suite["modes"][mode_id]
            output = output_root / dataset["id"] / mode_id
            command = [
                sys.executable,
                "-m",
                "sharedatlas.run_sota_dataset",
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
                "--protocol",
                mode["protocol"],
                "--resolution",
                str(mode["resolution"]),
                "--gutter",
                str(mode["gutter_px"]),
                "--timeout",
                str(args.timeout),
                "--sae-samples",
                str(args.sae_samples),
                "--quality-render-size",
                str(args.quality_render_size),
                "--paper-core",
            ]
            if mode_id == "texture-size":
                command.extend(
                    [
                        "--max-output-dimension",
                        str(mode["maximum_output_dimension"]),
                        "--texture-scale",
                        str(mode["minimum_texture_scale"]),
                        "--texture-scale-steps",
                        str(mode["texture_scale_steps"]),
                        "--max-paper-l2",
                        str(mode["maximum_sander_l2"]),
                        "--max-paper-linf",
                        str(mode["maximum_sander_linf"]),
                    ]
                )
            if args.force:
                command.append("--force")
            print("+", subprocess.list2cmdline(command), flush=True)
            record = {
                "dataset_id": dataset["id"],
                "mode": mode_id,
                "output": str(output),
                "command": command,
            }
            if args.dry_run:
                record["status"] = "planned"
            else:
                completed = subprocess.run(
                    command, cwd=repository, env=environment, check=False
                )
                record["returncode"] = completed.returncode
                record["status"] = "complete" if completed.returncode == 0 else "failed"
                summary = output / "paper_metric_summary.json"
                if summary.is_file():
                    record["summary"] = str(summary)
            records.append(record)

    manifest = {
        "suite": str(suite_path),
        "methods": suite["methods"],
        "validity_policy": suite["validity_policy"],
        "records": records,
    }
    manifest_path = output_root / "suite_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {manifest_path}")


if __name__ == "__main__":
    main()
