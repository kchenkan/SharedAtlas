"""Thin, deterministic wrapper around the C++ SharedAtlas evaluator."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


def evaluate(
    mesh: str | Path,
    output: str | Path,
    *,
    executable: str | Path = "sharedatlas_eval",
    resolution: int = 1024,
    gutter: int = 4,
    repeat_manifest: str | Path | None = None,
    uv_output: str | Path | None = None,
    merge_orbit: int | None = None,
    merge_orbits: list[int] | tuple[int, ...] | None = None,
    orbit_output: str | Path | None = None,
    comparison_output: str | Path | None = None,
    local_search: bool = False,
    max_search_iterations: int = 20,
    search_log: str | Path | None = None,
    pareto_beam: bool = False,
    beam_width: int = 16,
    oracle_interval: int = 2,
    final_local_iterations: int = 20,
    beam_log: str | Path | None = None,
    disable_merge_decisions: bool = False,
    disable_reuse_decisions: bool = False,
    disable_pareto_pruning: bool = False,
    disable_packing_feedback: bool = False,
    disable_final_local: bool = False,
    start_unshared: bool = False,
    disable_packing_rotation: bool = False,
    timeout_seconds: float | None = None,
    max_conformal: float = 10.0,
    max_area_stretch: float = 10.0,
) -> dict[str, Any]:
    """Run the evaluator and return its metric JSON.

    Exit code 2 means the evaluator produced a report whose validity checks
    failed. The JSON is still returned so experiment drivers can record the
    failure rather than silently dropping the asset.
    """

    mesh_path = Path(mesh)
    output_path = Path(output)
    command = [
        str(executable),
        "--mesh",
        str(mesh_path),
        "--resolution",
        str(resolution),
        "--gutter",
        str(gutter),
        "--output",
        str(output_path),
    ]
    if repeat_manifest is not None:
        command.extend(["--repeat-manifest", str(Path(repeat_manifest))])
    if uv_output is not None:
        command.extend(["--uv-output", str(Path(uv_output))])
    if merge_orbit is not None:
        command.extend(["--merge-orbit", str(merge_orbit)])
    if merge_orbits is not None:
        command.extend(["--merge-orbits", ",".join(str(value) for value in merge_orbits)])
    if local_search:
        command.extend(
            ["--local-search", "--max-search-iterations",
             str(max_search_iterations)]
        )
    if pareto_beam:
        command.extend(
            ["--pareto-beam", "--beam-width", str(beam_width),
             "--oracle-interval", str(oracle_interval),
             "--final-local-iterations", str(final_local_iterations)]
        )
        for enabled, flag in (
            (disable_merge_decisions, "--disable-merge-decisions"),
            (disable_reuse_decisions, "--disable-reuse-decisions"),
            (disable_pareto_pruning, "--disable-pareto-pruning"),
            (disable_packing_feedback, "--disable-packing-feedback"),
            (disable_final_local, "--disable-final-local"),
        ):
            if enabled:
                command.append(flag)
    if merge_orbit is not None or merge_orbits is not None or local_search or pareto_beam:
        command.extend(
            ["--max-conformal", str(max_conformal),
             "--max-area-stretch", str(max_area_stretch)]
        )
    if start_unshared:
        command.append("--start-unshared")
    if disable_packing_rotation:
        command.append("--disable-packing-rotation")
    if orbit_output is not None:
        command.extend(["--orbit-output", str(Path(orbit_output))])
    if comparison_output is not None:
        command.extend(["--comparison-output", str(Path(comparison_output))])
    if search_log is not None:
        command.extend(["--search-log", str(Path(search_log))])
    if beam_log is not None:
        command.extend(["--beam-log", str(Path(beam_log))])
    try:
        completed = subprocess.run(
            command,
            check=False,
            text=True,
            capture_output=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"SharedAtlas evaluator exceeded the {timeout_seconds}-second timeout"
        ) from error
    if completed.returncode not in (0, 2):
        raise RuntimeError(
            f"SharedAtlas evaluator failed ({completed.returncode}): "
            f"{completed.stderr.strip()}"
        )
    with output_path.open("r", encoding="utf-8") as stream:
        return json.load(stream)
