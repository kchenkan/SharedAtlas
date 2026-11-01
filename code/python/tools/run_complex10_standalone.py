"""Run SharedAtlas on Complex-10 without executing external packing methods."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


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
        default=repository / "build" / "experiments" / "complex10_standalone_v2",
    )
    parser.add_argument(
        "--frozen-input-root",
        type=Path,
        default=None,
        help=(
            "Reuse the physical input meshes from an earlier fixed-budget "
            "run while regenerating every SharedAtlas result."
        ),
    )
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--sae-samples", type=int, default=200_000)
    parser.add_argument("--quality-render-size", type=int, default=512)
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--gutter", type=int, default=4)
    parser.add_argument("--maximum-output-dimension", type=int, default=2048)
    parser.add_argument("--minimum-texture-scale", type=float, default=0.5)
    parser.add_argument("--texture-scale-steps", type=int, default=64)
    parser.add_argument("--maximum-sander-l2", type=float, default=1.55)
    parser.add_argument("--maximum-sander-linf", type=float, default=3.0)
    parser.add_argument("--phase-steps", type=int, default=4)
    parser.add_argument("--phase-render-weight", type=float, action="append", default=[])
    parser.add_argument("--phase-maximum-sources", type=int, default=2)
    parser.add_argument(
        "--phase-maximum-source-texel-ratio", type=float, default=1.25
    )
    parser.add_argument("--phase-maximum-charts", type=int, default=1024)
    parser.add_argument("--phase-maximum-phase-charts", type=int, default=128)
    parser.add_argument("--boundary-maximum-axis-reduction", type=int, default=32)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--allow-implementation-update",
        action="store_true",
        help=(
            "Resume an existing result tree after recording changed "
            "implementation fingerprints in its provenance history."
        ),
    )
    parser.add_argument(
        "--only-asset",
        action="append",
        default=[],
        help="Run only the named asset ID; useful for a protocol smoke test.",
    )
    parser.add_argument("--skip-runs", action="store_true")
    parser.add_argument("--skip-quality-refinement", action="store_true")
    parser.add_argument("--skip-clearance-density-refinement", action="store_true")
    parser.add_argument("--skip-layout-refinement", action="store_true")
    parser.add_argument("--clearance-extra-px", type=int, default=1)
    parser.add_argument("--clearance-scale", type=float, action="append", default=[])
    parser.add_argument("--clearance-packing-starts", type=int, default=16)
    parser.add_argument(
        "--run-chart-phase-refinement",
        action="store_true",
        help="Run the expensive exact SAE/FLIP chart-phase portfolio.",
    )
    parser.add_argument(
        "--run-exact-boundary-refinement",
        action="store_true",
        help="Run exact integer chart moves that compact atlas boundaries.",
    )
    parser.add_argument(
        "--run-packing-aware-carving-refinement",
        action="store_true",
        help=(
            "Carve and rigidly repack the final standalone quality-feasible "
            "layouts without reading any external packing result."
        ),
    )
    parser.add_argument("--carving-maximum-sources", type=int, default=2)
    parser.add_argument("--carving-maximum-pieces", type=int, default=1024)
    parser.add_argument("--carving-maximum-orders", type=int, default=32)
    parser.add_argument("--carving-placement-beam-width", type=int, default=1)
    parser.add_argument("--carving-placement-branching", type=int, default=2)
    parser.add_argument("--carving-large-chart-threshold", type=int, default=0)
    parser.add_argument("--carving-large-chart-maximum-sources", type=int, default=0)
    parser.add_argument("--carving-large-chart-maximum-orders", type=int, default=0)
    parser.add_argument(
        "--carving-large-chart-tile-size", type=int, action="append", default=[]
    )
    parser.add_argument(
        "--carving-source-policy",
        choices=("quality-anchor", "pareto-diverse"),
        default="quality-anchor",
    )
    parser.add_argument(
        "--prior",
        type=Path,
        default=None,
        help="Optional post-hoc diagnostic loaded only after standalone selection.",
    )
    args = parser.parse_args()

    for required in (args.config, args.prepared_root, args.executable, args.uvatlas_tool):
        if not required.exists():
            raise FileNotFoundError(required)
    if args.frozen_input_root is not None and not args.frozen_input_root.exists():
        raise FileNotFoundError(args.frozen_input_root)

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
        str(args.resolution),
        "--gutter",
        str(args.gutter),
        "--timeout",
        str(args.timeout),
        "--sae-samples",
        str(args.sae_samples),
        "--quality-render-size",
        str(args.quality_render_size),
        "--standalone",
    ]
    if args.force:
        common.append("--force")
    if args.allow_implementation_update:
        common.append("--allow-implementation-update")
    for asset_id in args.only_asset:
        common.extend(["--only-asset", asset_id])

    fixed = args.output / "fixed_1024"
    compact = args.output / "quality_compact"
    physical_input_root = (
        args.frozen_input_root.resolve()
        if args.frozen_input_root is not None
        else fixed.resolve()
    )
    if not args.skip_runs:
        fixed_command = [*common]
        if args.frozen_input_root is not None:
            fixed_command.extend(
                [
                    "--frozen-input-root",
                    str(args.frozen_input_root.resolve()),
                ]
            )
        run(
            [
                *fixed_command,
                "--protocol",
                "paper-max-quality",
                "--output",
                str(fixed.resolve()),
            ],
            environment,
        )
        run(
            [
                *common,
                "--frozen-input-root",
                str(physical_input_root),
                "--protocol",
                "texture-size",
                "--max-output-dimension",
                str(args.maximum_output_dimension),
                "--texture-scale",
                str(args.minimum_texture_scale),
                "--texture-scale-steps",
                str(args.texture_scale_steps),
                "--max-paper-l2",
                str(args.maximum_sander_l2),
                "--max-paper-linf",
                str(args.maximum_sander_linf),
                "--output",
                str(compact.resolve()),
            ],
            environment,
        )

    if not args.skip_quality_refinement:
        refinement = [
            sys.executable,
            str(
                (
                    repository
                    / "python"
                    / "tools"
                    / "refine_complex10_standalone_quality.py"
                ).resolve()
            ),
            "--fixed",
            str((fixed / "dataset_results.json").resolve()),
            "--compact",
            str((compact / "dataset_results.json").resolve()),
            "--executable",
            str(args.executable.resolve()),
            "--prepared-root",
            str(args.prepared_root.resolve()),
            "--timeout",
            str(args.timeout),
            "--sae-samples",
            str(args.sae_samples),
            "--quality-render-size",
            str(args.quality_render_size),
        ]
        if args.force:
            refinement.append("--force")
        for asset_id in args.only_asset:
            refinement.extend(["--only-asset", asset_id])
        run(refinement, environment)

    if not args.skip_clearance_density_refinement:
        clearance = [
            sys.executable,
            str(
                (
                    repository
                    / "python"
                    / "tools"
                    / "refine_complex10_standalone_clearance_density.py"
                ).resolve()
            ),
            "--fixed",
            str((fixed / "dataset_results.json").resolve()),
            "--compact",
            str((compact / "dataset_results.json").resolve()),
            "--executable",
            str(args.executable.resolve()),
            "--prepared-root",
            str(args.prepared_root.resolve()),
            "--timeout",
            str(args.timeout),
            "--sae-samples",
            str(args.sae_samples),
            "--quality-render-size",
            str(args.quality_render_size),
            "--clearance-extra-px",
            str(args.clearance_extra_px),
            "--packing-starts",
            str(args.clearance_packing_starts),
        ]
        for scale in args.clearance_scale:
            clearance.extend(["--scale", str(scale)])
        for asset_id in args.only_asset:
            clearance.extend(["--only-asset", asset_id])
        if args.force:
            clearance.append("--force")
        run(clearance, environment)

    if not args.skip_layout_refinement:
        run(
            [
                sys.executable,
                str(
                    (
                        repository
                        / "python"
                        / "tools"
                        / "refine_complex10_standalone_recrop.py"
                    ).resolve()
                ),
                "--fixed",
                str((fixed / "dataset_results.json").resolve()),
                "--compact",
                str((compact / "dataset_results.json").resolve()),
                "--executable",
                str(args.executable.resolve()),
                "--prepared-root",
                str(args.prepared_root.resolve()),
                "--sae-samples",
                str(args.sae_samples),
                "--quality-render-size",
                str(args.quality_render_size),
            ],
            environment,
        )
        run(
            [
                sys.executable,
                str(
                    (
                        repository
                        / "python"
                        / "tools"
                        / "refine_complex10_standalone_microcharts.py"
                    ).resolve()
                ),
                "--fixed",
                str((fixed / "dataset_results.json").resolve()),
                "--compact",
                str((compact / "dataset_results.json").resolve()),
                "--executable",
                str(args.executable.resolve()),
                "--prepared-root",
                str(args.prepared_root.resolve()),
                "--sae-samples",
                str(args.sae_samples),
                "--quality-render-size",
                str(args.quality_render_size),
            ],
            environment,
        )

    if args.run_chart_phase_refinement:
        chart_phase = [
            sys.executable,
            str(
                (
                    repository
                    / "python"
                    / "tools"
                    / "refine_complex10_standalone_chart_phase.py"
                ).resolve()
            ),
            "--fixed",
            str((fixed / "dataset_results.json").resolve()),
            "--compact",
            str((compact / "dataset_results.json").resolve()),
            "--executable",
            str(args.executable.resolve()),
            "--prepared-root",
            str(args.prepared_root.resolve()),
            "--sae-samples",
            str(args.sae_samples),
            "--quality-render-size",
            str(args.quality_render_size),
            "--phase-steps",
            str(args.phase_steps),
            "--maximum-sources",
            str(args.phase_maximum_sources),
            "--maximum-source-texel-ratio",
            str(args.phase_maximum_source_texel_ratio),
            "--maximum-charts",
            str(args.phase_maximum_charts),
            "--maximum-phase-charts",
            str(args.phase_maximum_phase_charts),
        ]
        for weight in args.phase_render_weight:
            chart_phase.extend(["--render-weight", str(weight)])
        for asset_id in args.only_asset:
            chart_phase.extend(["--only-asset", asset_id])
        run(chart_phase, environment)
        # Phase candidates reserve one extra border pixel while testing
        # fractional moves.  Remove that border afterward with an integer-only
        # translation, which preserves the accepted sampling phase exactly.
        run(
            [
                sys.executable,
                str(
                    (
                        repository
                        / "python"
                        / "tools"
                        / "refine_complex10_standalone_recrop.py"
                    ).resolve()
                ),
                "--fixed",
                str((fixed / "dataset_results.json").resolve()),
                "--compact",
                str((compact / "dataset_results.json").resolve()),
                "--executable",
                str(args.executable.resolve()),
                "--prepared-root",
                str(args.prepared_root.resolve()),
                "--sae-samples",
                str(args.sae_samples),
                "--quality-render-size",
                str(args.quality_render_size),
            ],
            environment,
        )

    if args.run_packing_aware_carving_refinement:
        carving = [
            sys.executable,
            str(
                (
                    repository
                    / "python"
                    / "tools"
                    / "refine_complex10_standalone_carving.py"
                ).resolve()
            ),
            "--fixed",
            str((fixed / "dataset_results.json").resolve()),
            "--compact",
            str((compact / "dataset_results.json").resolve()),
            "--executable",
            str(args.executable.resolve()),
            "--prepared-root",
            str(args.prepared_root.resolve()),
            "--timeout",
            str(args.timeout),
            "--sae-samples",
            str(args.sae_samples),
            "--quality-render-size",
            str(args.quality_render_size),
            "--maximum-sources",
            str(args.carving_maximum_sources),
            "--maximum-carved-pieces",
            str(args.carving_maximum_pieces),
            "--source-policy",
            args.carving_source_policy,
            "--maximum-orders",
            str(args.carving_maximum_orders),
            "--placement-beam-width",
            str(args.carving_placement_beam_width),
            "--placement-branching",
            str(args.carving_placement_branching),
        ]
        if args.carving_large_chart_threshold > 0:
            carving.extend(
                [
                    "--large-chart-threshold",
                    str(args.carving_large_chart_threshold),
                    "--large-chart-maximum-sources",
                    str(args.carving_large_chart_maximum_sources),
                    "--large-chart-maximum-orders",
                    str(args.carving_large_chart_maximum_orders),
                ]
            )
            for tile_size in args.carving_large_chart_tile_size:
                carving.extend(["--large-chart-tile-size", str(tile_size)])
        for asset_id in args.only_asset:
            carving.extend(["--only-asset", asset_id])
        run(carving, environment)

    if args.run_exact_boundary_refinement:
        boundary = [
            sys.executable,
            str(
                (
                    repository
                    / "python"
                    / "tools"
                    / "refine_complex10_standalone_boundary.py"
                ).resolve()
            ),
            "--fixed",
            str((fixed / "dataset_results.json").resolve()),
            "--compact",
            str((compact / "dataset_results.json").resolve()),
            "--executable",
            str(args.executable.resolve()),
            "--prepared-root",
            str(args.prepared_root.resolve()),
            "--sae-samples",
            str(args.sae_samples),
            "--quality-render-size",
            str(args.quality_render_size),
            "--maximum-axis-reduction",
            str(args.boundary_maximum_axis_reduction),
        ]
        for asset_id in args.only_asset:
            boundary.extend(["--only-asset", asset_id])
        run(boundary, environment)

    run(
        [
            sys.executable,
            str(
                (
                    repository
                    / "python"
                    / "tools"
                    / "rebase_standalone_lineage.py"
                ).resolve()
            ),
            "--document",
            str((fixed / "dataset_results.json").resolve()),
            "--document",
            str((compact / "dataset_results.json").resolve()),
        ],
        environment,
    )

    report_command = [
        sys.executable,
        "-m",
        "sharedatlas.standalone_analysis",
        "--fixed",
        str((fixed / "dataset_results.json").resolve()),
        "--compact",
        str((compact / "dataset_results.json").resolve()),
        "--output",
        str((args.output / "report").resolve()),
    ]
    if args.prior is not None and args.prior.is_file():
        report_command.extend(["--prior", str(args.prior.resolve())])
    run(report_command, environment)


if __name__ == "__main__":
    main()
