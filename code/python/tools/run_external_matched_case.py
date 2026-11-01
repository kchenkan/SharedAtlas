"""Run one reproducible PartObjaverse-Tiny / UVAtlas matched comparison.

The baseline and candidate use the same UVAtlas-generated chart topology and
the same SharedAtlas fixed-resolution packing search.  The candidate additionally
applies the strictly validated exact-repeat manifest produced during conversion.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run(command: list[str], *, cwd: Path) -> None:
    print("+", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def run_if_missing(
    outputs: list[Path], command: list[str], *, cwd: Path, force: bool
) -> None:
    if not force and all(path.is_file() for path in outputs):
        print("reuse", ", ".join(str(path) for path in outputs), flush=True)
        return
    for output in outputs:
        output.parent.mkdir(parents=True, exist_ok=True)
    run(command, cwd=cwd)


def load_valid_metric(path: Path) -> dict[str, object]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not document.get("valid", False):
        raise RuntimeError(f"Matched comparison excludes invalid report: {path}")
    return document


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("asset_id")
    parser.add_argument("--label")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--gutter", type=int, default=4)
    parser.add_argument("--max-conformal", type=float, default=1_000_000.0)
    parser.add_argument("--max-area-stretch", type=float, default=1_000_000.0)
    parser.add_argument(
        "--mesh-root",
        type=Path,
        default=repository
        / "data"
        / "external"
        / "partobjaverse_tiny"
        / "meshes"
        / "PartObjaverse-Tiny_mesh",
    )
    parser.add_argument(
        "--prepared-root",
        type=Path,
        default=repository / "data" / "external" / "partobjaverse_tiny" / "prepared",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=repository / "build" / "experiments" / "external" / "matched",
    )
    parser.add_argument(
        "--uvatlas-tool",
        type=Path,
        default=repository
        / "build"
        / "external"
        / "UVAtlas-build"
        / "bin"
        / "Release"
        / "uvatlastool.exe",
    )
    parser.add_argument(
        "--evaluator",
        type=Path,
        default=repository / "build" / "sharedatlas_eval.exe",
    )
    parser.add_argument(
        "--silhouette-compaction",
        action="store_true",
        help=(
            "run the certified integer silhouette/free-rotation follow-up "
            "instead of the original rectangle-led matched protocol"
        ),
    )
    parser.add_argument("--packing-starts", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.resolution <= 0 or args.gutter < 0:
        raise ValueError("resolution must be positive and gutter non-negative")
    if args.max_conformal < 1.0 or args.max_area_stretch < 1.0:
        raise ValueError("distortion limits must be at least one")
    if args.packing_starts <= 0:
        raise ValueError("packing starts must be positive")

    asset_id = args.asset_id
    label = args.label or asset_id
    source = args.mesh_root.resolve() / f"{asset_id}.glb"
    prepared = args.prepared_root.resolve() / f"{asset_id}.obj"
    metadata = args.prepared_root.resolve() / f"{asset_id}.json"
    repeats = args.prepared_root.resolve() / f"{asset_id}_repeats.json"
    case_directory = args.results_root.resolve() / asset_id
    native_directory = case_directory / "uvatlas_native"
    native_obj = native_directory / "uvatlas.obj"
    physical_obj = case_directory / "uvatlas_physical.obj"
    if args.silhouette_compaction:
        baseline_directory = case_directory / "uvatlas_integer_silhouette_search"
        candidate_directory = (
            case_directory / "sharedatlas_reuse_integer_silhouette_search"
        )
    else:
        baseline_directory = case_directory / "uvatlas_common_pack_integer"
        candidate_directory = case_directory / "sharedatlas_reuse_integer"

    for required in (source, args.uvatlas_tool.resolve(), args.evaluator.resolve()):
        if not required.is_file():
            raise FileNotFoundError(required)

    run_if_missing(
        [prepared, metadata, repeats],
        [
            sys.executable,
            str(repository / "python" / "tools" / "convert_gltf_obj.py"),
            str(source),
            str(prepared),
            "--metadata",
            str(metadata),
            "--repeat-manifest",
            str(repeats),
        ],
        cwd=repository,
        force=args.force,
    )
    repeat_document = json.loads(repeats.read_text(encoding="utf-8"))
    if not repeat_document.get("repeat_groups"):
        raise RuntimeError(f"No strict exact-repeat groups accepted for {asset_id}")

    run_if_missing(
        [native_obj],
        [
            str(args.uvatlas_tool.resolve()),
            "-q",
            "QUALITY",
            "-st",
            "0.16667",
            "-g",
            str(args.gutter),
            "-w",
            str(args.resolution),
            "-h",
            str(args.resolution),
            "-ft",
            "obj",
            "-o",
            str(native_obj),
            "-y",
            str(prepared),
        ],
        cwd=repository,
        force=args.force,
    )
    run_if_missing(
        [physical_obj],
        [
            sys.executable,
            str(repository / "python" / "tools" / "transfer_obj_uv.py"),
            str(prepared),
            str(native_obj),
            str(physical_obj),
        ],
        cwd=repository,
        force=args.force,
    )

    common = [
        str(args.evaluator.resolve()),
        "--mesh",
        str(physical_obj),
        "--resolution",
        str(args.resolution),
        "--gutter",
        str(args.gutter),
        "--max-conformal",
        str(args.max_conformal),
        "--max-area-stretch",
        str(args.max_area_stretch),
    ]
    if args.silhouette_compaction:
        common += [
            "--packing-oracle",
            "integer",
            "--free-rotation",
            "--packing-starts",
            str(args.packing_starts),
            "--silhouette-compaction",
        ]
    baseline_metric = baseline_directory / "metrics.json"
    baseline_uv = baseline_directory / "uv.json"
    baseline_diagnostic = baseline_directory / "validity.json"
    run_if_missing(
        [baseline_metric, baseline_uv, baseline_diagnostic],
        common
        + [
            "--output",
            str(baseline_metric),
            "--uv-output",
            str(baseline_uv),
            "--orbit-output",
            str(baseline_directory / "orbits.json"),
            "--diagnostic-output",
            str(baseline_diagnostic),
        ],
        cwd=repository,
        force=args.force,
    )
    candidate_metric = candidate_directory / "metrics.json"
    candidate_uv = candidate_directory / "uv.json"
    candidate_diagnostic = candidate_directory / "validity.json"
    run_if_missing(
        [candidate_metric, candidate_uv, candidate_diagnostic],
        common
        + [
            "--repeat-manifest",
            str(repeats),
            "--output",
            str(candidate_metric),
            "--uv-output",
            str(candidate_uv),
            "--orbit-output",
            str(candidate_directory / "orbits.json"),
            "--diagnostic-output",
            str(candidate_diagnostic),
        ],
        cwd=repository,
        force=args.force,
    )

    baseline = load_valid_metric(baseline_metric)
    candidate = load_valid_metric(candidate_metric)
    if baseline["resolution"] != candidate["resolution"]:
        raise RuntimeError("baseline/candidate resolution mismatch")
    if baseline["gutter_px"] != candidate["gutter_px"]:
        raise RuntimeError("baseline/candidate gutter mismatch")

    for directory, uv_path in (
        (baseline_directory, baseline_uv),
        (candidate_directory, candidate_uv),
    ):
        run_if_missing(
            [directory / "atlas.png"],
            [
                sys.executable,
                str(repository / "python" / "sharedatlas" / "render_atlas.py"),
                str(uv_path),
                str(directory / "atlas.png"),
                "--size",
                str(args.resolution),
            ],
            cwd=repository,
            force=args.force,
        )
    run_if_missing(
        [candidate_directory / "atlas_mapping.png"],
        [
            sys.executable,
            str(repository / "python" / "sharedatlas" / "render_atlas_mapping.py"),
            str(physical_obj),
            str(candidate_uv),
            str(candidate_directory / "atlas_mapping.png"),
            "--atlas-size",
            str(args.resolution),
        ],
        cwd=repository,
        force=args.force,
    )

    baseline_scale = float(baseline["max_common_texel_scale"])
    candidate_scale = float(candidate["max_common_texel_scale"])
    summary = {
        "label": label,
        "asset_id": asset_id,
        "source": str(source),
        "metadata": json.loads(metadata.read_text(encoding="utf-8")),
        "baseline_metrics": str(baseline_metric),
        "candidate_metrics": str(candidate_metric),
        "scale_gain_percent": 100.0 * (candidate_scale / baseline_scale - 1.0),
        "density_gain_percent": 100.0
        * (
            float(candidate["effective_texel_density"])
            / float(baseline["effective_texel_density"])
            - 1.0
        ),
    }
    summary_name = (
        "matched_silhouette_summary.json"
        if args.silhouette_compaction
        else "matched_summary.json"
    )
    summary_path = case_directory / summary_name
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
