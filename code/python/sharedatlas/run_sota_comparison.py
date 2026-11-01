"""Run the audited executable turtle packing comparison.

xatlas is the pinned official library. FastAtlas is a deterministic CPU host
port of the authors' hash-pinned supplemental shader stages. Chameleon is an
independent paper reconstruction. TABI is represented by an experimental
independent CPU port and, separately, by the older incomplete diagnostic proxy;
neither is an execution of the authors' unreleased GPU code.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


MERGE_ORBITS = "2,4,8,9,14,17,20,23,30,33,34"


def run(command: list[str], env: dict[str, str] | None = None) -> None:
    print("+", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, check=True, env=env)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--repeat-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--gutter", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "input_mesh": str(args.mesh.resolve()),
        "repeat_manifest": str(args.repeat_manifest.resolve()),
        "resolution": args.resolution,
        "requested_gutter_px": args.gutter,
        "scale_grid": [index / 64.0 for index in range(1, 65)],
        "metric": "Sander input-area-weighted L2 stretch",
        "fastatlas": {
            "classification": "official-shader deterministic CPU host port",
            "official_shader_url": "https://www.cs.ubc.ca/labs/imager/tr/2025/fastatlas/data/shaders.zip",
            "official_shader_archive_sha256": "00ce31f745a65d85867dd1d695fdbadedf82a63c124b3d1cacf5c16433cbe43a",
        },
        "xatlas": {
            "classification": "pinned official library, one brute-force start",
            "commit": "f700c7790aaa030e794b52ba7791a05c085faf0c",
        },
        "chameleon": {"classification": "independent paper CPU port"},
        "tabi_cpu_port": {
            "classification": "experimental independent paper CPU port",
            "official_implementation": False,
            "ranking_comparable": False,
        },
        "tabi_inspired_proxy": {
            "classification": "incomplete diagnostic, not TABI",
            "ranking_comparable": False,
        },
    }
    (args.output / "protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8"
    )

    common = [
        "--mesh",
        str(args.mesh),
        "--resolution",
        str(args.resolution),
        "--gutter",
        str(args.gutter),
        # Match the FastAtlas/TABI protocol: retain the source chart sizes and
        # search only scales in (0, 1], where 1 means no downscaling.
        "--paper-l2-protocol",
        # The UVAtlas input contains a few pre-existing high-distortion faces.
        # These permissive limits isolate packing validity for this benchmark.
        "--max-conformal",
        "2000",
        "--max-area-stretch",
        "2000",
    ]
    runs = [
        ("chameleon_reference", ["--packing-oracle", "chameleon-reference", "--packing-starts", "1"]),
        (
            "fastatlas_official_shader_port",
            ["--packing-oracle", "fastatlas-official-shader", "--packing-starts", "1"],
        ),
        (
            "tabi_cpu_port",
            [
                "--packing-oracle",
                "tabi-cpu-port",
                "--free-rotation",
                "--packing-starts",
                "1",
            ],
        ),
        (
            "tabi_inspired_proxy",
            ["--packing-oracle", "tabi-inspired-proxy", "--packing-starts", "1"],
        ),
        (
            "xatlas_official",
            # One start executes xatlas's official brute-force search without
            # turning it into SharedAtlas's custom chart-order ensemble.  Keep
            # xatlas's default OBB-axis alignment enabled as well.
            [
                "--packing-oracle",
                "xatlas-common",
                "--free-rotation",
                "--packing-starts",
                "1",
            ],
        ),
        (
            "sharedatlas_pack_only",
            ["--packing-oracle", "integer", "--silhouette-compaction", "--packing-starts", "4"],
        ),
        (
            "sharedatlas_reuse",
            [
                "--repeat-manifest",
                str(args.repeat_manifest),
                "--packing-oracle",
                "integer",
                "--silhouette-compaction",
                "--packing-starts",
                "4",
            ],
        ),
        (
            "sharedatlas_reuse_merge",
            [
                "--repeat-manifest",
                str(args.repeat_manifest),
                "--packing-oracle",
                "integer",
                "--silhouette-compaction",
                "--packing-starts",
                "4",
                "--merge-orbits",
                MERGE_ORBITS,
            ],
        ),
    ]

    for run_id, extra in runs:
        directory = args.output / run_id
        directory.mkdir(parents=True, exist_ok=True)
        command = [
            str(args.executable),
            *common,
            *extra,
            "--output",
            str(directory / "metrics.json"),
            "--uv-output",
            str(directory / "uv.json"),
            "--diagnostic-output",
            str(directory / "validity.json"),
        ]
        if run_id in {"sharedatlas_reuse", "sharedatlas_reuse_merge"}:
            command.extend(["--orbit-output", str(directory / "orbits.json")])
        run(command)

    environment = dict(os.environ)
    python_root = str(Path(__file__).resolve().parents[1])
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in [python_root, environment.get("PYTHONPATH", "")] if value
    )
    for run_id, _ in runs:
        directory = args.output / run_id
        run(
            [
                sys.executable,
                "-m",
                "sharedatlas.paper_l2_stretch",
                str(args.mesh),
                str(directory / "uv.json"),
                str(directory / "paper_metrics.json"),
                "--input-resolution",
                str(args.resolution),
            ],
            environment,
        )
        run(
            [
                sys.executable,
                "-m",
                "sharedatlas.render_atlas",
                str(directory / "uv.json"),
                str(directory / "atlas.png"),
                "--size",
                "768",
                "--supersample",
                "1",
            ],
            environment,
        )
    run(
        [
            sys.executable,
            "-m",
            "sharedatlas.compare_packer_atlases",
            str(args.output),
            str(args.output / "comparison_atlases.png"),
            "--summary",
            str(args.output / "comparison.json"),
        ],
        environment,
    )


if __name__ == "__main__":
    main()
