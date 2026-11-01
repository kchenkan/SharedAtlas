from __future__ import annotations

import argparse
import json

from .cli import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SharedAtlas evaluator")
    parser.add_argument("--mesh", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--executable", default="sharedatlas_eval")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--gutter", type=int, default=4)
    parser.add_argument("--repeat-manifest")
    parser.add_argument("--uv-output")
    parser.add_argument("--merge-orbit", type=int)
    parser.add_argument("--merge-orbits")
    parser.add_argument("--orbit-output")
    parser.add_argument("--comparison-output")
    parser.add_argument("--local-search", action="store_true")
    parser.add_argument("--max-search-iterations", type=int, default=20)
    parser.add_argument("--search-log")
    parser.add_argument("--pareto-beam", action="store_true")
    parser.add_argument("--beam-width", type=int, default=16)
    parser.add_argument("--oracle-interval", type=int, default=2)
    parser.add_argument("--final-local-iterations", type=int, default=20)
    parser.add_argument("--beam-log")
    parser.add_argument("--disable-merge-decisions", action="store_true")
    parser.add_argument("--disable-reuse-decisions", action="store_true")
    parser.add_argument("--disable-pareto-pruning", action="store_true")
    parser.add_argument("--disable-packing-feedback", action="store_true")
    parser.add_argument("--disable-final-local", action="store_true")
    parser.add_argument("--start-unshared", action="store_true")
    parser.add_argument("--disable-packing-rotation", action="store_true")
    parser.add_argument("--max-conformal", type=float, default=10.0)
    parser.add_argument("--max-area-stretch", type=float, default=10.0)
    arguments = parser.parse_args()
    report = evaluate(
        arguments.mesh,
        arguments.output,
        executable=arguments.executable,
        resolution=arguments.resolution,
        gutter=arguments.gutter,
        repeat_manifest=arguments.repeat_manifest,
        uv_output=arguments.uv_output,
        merge_orbit=arguments.merge_orbit,
        merge_orbits=(
            [int(value) for value in arguments.merge_orbits.split(",")]
            if arguments.merge_orbits
            else None
        ),
        orbit_output=arguments.orbit_output,
        comparison_output=arguments.comparison_output,
        local_search=arguments.local_search,
        max_search_iterations=arguments.max_search_iterations,
        search_log=arguments.search_log,
        pareto_beam=arguments.pareto_beam,
        beam_width=arguments.beam_width,
        oracle_interval=arguments.oracle_interval,
        final_local_iterations=arguments.final_local_iterations,
        beam_log=arguments.beam_log,
        disable_merge_decisions=arguments.disable_merge_decisions,
        disable_reuse_decisions=arguments.disable_reuse_decisions,
        disable_pareto_pruning=arguments.disable_pareto_pruning,
        disable_packing_feedback=arguments.disable_packing_feedback,
        disable_final_local=arguments.disable_final_local,
        start_unshared=arguments.start_unshared,
        disable_packing_rotation=arguments.disable_packing_rotation,
        max_conformal=arguments.max_conformal,
        max_area_stretch=arguments.max_area_stretch,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
