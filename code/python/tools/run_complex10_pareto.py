"""Run the frozen, baseline-independent Complex-10 Pareto development study."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


QUALITY_LEVELS = (
    ("quality_strict", 1.10, 1.50),
    ("quality_balanced", 1.30, 2.00),
    ("quality_compact", 1.55, 3.00),
)


def run(command: list[str], environment: dict[str, str]) -> None:
    print(" ".join(command), flush=True)
    subprocess.run(command, env=environment, check=True)


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=repository / "configs" / "sota_complex10.json",
    )
    parser.add_argument(
        "--prepared-root",
        type=Path,
        default=repository / "data" / "external" / "partobjaverse_tiny" / "prepared",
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
    parser.add_argument(
        "--output",
        type=Path,
        default=repository / "build" / "experiments" / "complex10_pareto_v1",
    )
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--sae-samples", type=int, default=200_000)
    parser.add_argument("--quality-render-size", type=int, default=512)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--skip-runs",
        action="store_true",
        help="Only rebuild the Pareto reports from already completed run directories.",
    )
    args = parser.parse_args()

    for required in (args.config, args.executable, args.uvatlas_tool, args.prepared_root):
        if not required.exists():
            raise FileNotFoundError(required)

    environment = dict(os.environ)
    python_root = str((repository / "python").resolve())
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in (python_root, environment.get("PYTHONPATH", "")) if value
    )
    common = [
        sys.executable,
        "-m",
        "sharedatlas.run_sota_dataset",
        "--config",
        str(args.config.resolve()),
        "--prepared-root",
        str(args.prepared_root.resolve()),
        "--executable",
        str(args.executable.resolve()),
        "--uvatlas-tool",
        str(args.uvatlas_tool.resolve()),
        "--resolution",
        "1024",
        "--gutter",
        "4",
        "--timeout",
        str(args.timeout),
        "--sae-samples",
        str(args.sae_samples),
        "--quality-render-size",
        str(args.quality_render_size),
        "--paper-core",
        "--independent-pareto",
    ]
    if args.force:
        common.append("--force")

    runs: list[tuple[str, Path]] = [("fixed_1024", args.output / "fixed_1024")]
    runs.extend((name, args.output / name) for name, _, _ in QUALITY_LEVELS)

    if not args.skip_runs:
        run(
            [
                *common,
                "--protocol",
                "paper-max-quality",
                "--output",
                str((args.output / "fixed_1024").resolve()),
            ],
            environment,
        )
        for name, maximum_l2, maximum_linf in QUALITY_LEVELS:
            run(
                [
                    *common,
                    "--frozen-input-root",
                    str((args.output / "fixed_1024").resolve()),
                    "--protocol",
                    "texture-size",
                    "--max-output-dimension",
                    "2048",
                    "--texture-scale",
                    "0.5",
                    "--texture-scale-steps",
                    "64",
                    "--max-paper-l2",
                    str(maximum_l2),
                    "--max-paper-linf",
                    str(maximum_linf),
                    "--output",
                    str((args.output / name).resolve()),
                ],
                environment,
            )

    report_inputs: list[str] = []
    for run_id, directory in runs:
        result = directory / "dataset_results.json"
        if not result.is_file():
            raise FileNotFoundError(result)
        report_inputs.extend(("--input", f"{run_id}={result.resolve()}"))
    run(
        [
            sys.executable,
            "-m",
            "sharedatlas.pareto_analysis",
            *report_inputs,
            "--budget-run",
            "fixed_1024",
            "--texture-primary-reuse",
            "sharedatlas_reuse_8start",
            "--texture-primary-control",
            "sharedatlas_8start_adaptive",
            "--dataset-label",
            "Complex-10",
            "--output",
            str((args.output / "report").resolve()),
        ],
        environment,
    )


if __name__ == "__main__":
    main()
