"""Run external Complex-10 baselines only after standalone SharedAtlas freezes.

The standalone result directory is read-only input to this driver.  External
methods are written to a separate tree, using the exact frozen physical input
from the standalone fixed-budget run.  The final Pareto report may match the
already-frozen independent SharedAtlas frontier to external quality points,
but no external metric is available during SharedAtlas generation or
selection.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from sharedatlas.standalone_analysis import audit_standalone


QUALITY_LEVELS = (
    ("quality_strict", 1.10, 1.50),
    ("quality_balanced", 1.30, 2.00),
    ("quality_compact", 1.55, 3.00),
)

EXTERNAL_METHODS = (
    "chameleon_reference",
    "fastatlas_official_shader_port",
    "xatlas_official",
)


def run(command: list[str], environment: dict[str, str]) -> None:
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True, env=environment)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--standalone-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--frozen-input-root",
        type=Path,
        default=None,
        help=(
            "Physical-input run to reuse for every external method. Defaults "
            "to <standalone-root>/fixed_1024 when inputs were materialized "
            "inside the standalone result."
        ),
    )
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
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--sae-samples", type=int, default=200_000)
    parser.add_argument("--quality-render-size", type=int, default=512)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    standalone_root = args.standalone_root.resolve()
    frozen_input_root = (
        args.frozen_input_root.resolve()
        if args.frozen_input_root is not None
        else (standalone_root / "fixed_1024").resolve()
    )
    own_fixed = standalone_root / "fixed_1024" / "dataset_results.json"
    own_quality = standalone_root / "quality_compact" / "dataset_results.json"
    for required in (
        own_fixed,
        own_quality,
        args.config,
        args.prepared_root,
        args.executable,
        args.uvatlas_tool,
        frozen_input_root,
    ):
        if not required.exists():
            raise FileNotFoundError(required)
    audit_errors = audit_standalone(load_json(own_fixed)) + audit_standalone(
        load_json(own_quality)
    )
    if audit_errors:
        raise RuntimeError(
            "Standalone provenance audit failed before baseline execution:\n"
            + "\n".join(audit_errors)
        )

    output = args.output.resolve()
    environment = dict(os.environ)
    python_root = str((repository / "python").resolve())
    environment["PYTHONPATH"] = os.pathsep.join(
        value
        for value in (python_root, environment.get("PYTHONPATH", ""))
        if value
    )
    common = [
        sys.executable,
        "-m",
        "sharedatlas.run_sota_dataset",
        "--config",
        str(args.config.resolve()),
        "--prepared-root",
        str(args.prepared_root.resolve()),
        "--frozen-input-root",
        str(frozen_input_root),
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
        "--independent-pareto",
    ]
    if args.force:
        common.append("--force")

    run_specs = [("fixed_1024", "paper-max-quality", None, None)]
    run_specs.extend(
        (name, "texture-size", maximum_l2, maximum_linf)
        for name, maximum_l2, maximum_linf in QUALITY_LEVELS
    )
    for run_name, protocol, maximum_l2, maximum_linf in run_specs:
        directory = output / run_name
        for method_index, method_id in enumerate(EXTERNAL_METHODS):
            command = [
                *common,
                "--protocol",
                protocol,
                "--output",
                str(directory),
                "--only-method",
                method_id,
            ]
            if method_index == 0:
                command.append("--replace-methods")
            if protocol == "texture-size":
                command.extend(
                    [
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
                    ]
                )
            run(command, environment)

    report_inputs = [
        "--input",
        f"fixed_1024={own_fixed}",
        "--input",
        f"fixed_1024={output / 'fixed_1024' / 'dataset_results.json'}",
        "--input",
        f"standalone_frontier={own_quality}",
    ]
    for name, _, _ in QUALITY_LEVELS:
        report_inputs.extend(
            [
                "--input",
                f"{name}={output / name / 'dataset_results.json'}",
            ]
        )
    run(
        [
            sys.executable,
            "-m",
            "sharedatlas.pareto_analysis",
            *report_inputs,
            "--budget-run",
            "fixed_1024",
            "--use-all-independent-sharedatlas-points-for-quality",
            "--dataset-label",
            "Complex-10",
            "--output",
            str(output / "report"),
        ],
        environment,
    )


if __name__ == "__main__":
    main()
