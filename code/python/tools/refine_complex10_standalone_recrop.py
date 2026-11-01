"""Apply certified integer-only cropping to standalone atlas candidates."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from sharedatlas.chart_phase_refinement import integer_recrop_document
from sharedatlas.run_sota_dataset import (
    FLIP_EQUIVALENCE_TOLERANCE,
    SANDER_REPORTING_EQUALITY_TOLERANCE,
    density_repair_source_token,
)


SAE_TOLERANCE = 1e-6


def successful(method: dict[str, Any]) -> bool:
    return (
        method.get("status") == "ok"
        and method.get("standalone_no_external_oracle") is True
    )


def fixed_target(asset: dict[str, Any]) -> dict[str, Any] | None:
    methods = [method for method in asset.get("methods", []) if successful(method)]
    primary = str(asset.get("primary_sharedatlas_method_id", ""))
    return next(
        (method for method in methods if str(method.get("id")) == primary),
        methods[0] if methods else None,
    )


def quality_passes(
    method: dict[str, Any],
    target: dict[str, Any],
    *,
    maximum_l2: float,
    maximum_linf: float,
) -> bool:
    return (
        successful(method)
        and float(method["l2_stretch"])
        <= maximum_l2 + SANDER_REPORTING_EQUALITY_TOLERANCE
        and float(method["linf_stretch"])
        <= maximum_linf + SANDER_REPORTING_EQUALITY_TOLERANCE
        and float(method["sae_rgb255"])
        <= float(target["sae_rgb255"]) + SAE_TOLERANCE
        and float(method["flip_mean"])
        <= float(target["flip_mean"]) + FLIP_EQUIVALENCE_TOLERANCE
    )


def source_uv_path(asset_directory: Path, method: dict[str, Any]) -> Path | None:
    direct = asset_directory / str(method["id"]) / "uv.json"
    if direct.is_file():
        return direct
    provenance_value = method.get("provenance")
    if provenance_value:
        inherited = Path(str(provenance_value)).resolve().parent / "uv.json"
        if inherited.is_file():
            return inherited
    return None


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument(
        "--executable",
        type=Path,
        default=repository / "build_fill" / "sharedatlas_eval.exe",
    )
    parser.add_argument(
        "--prepared-root",
        type=Path,
        default=repository / "data" / "external" / "partobjaverse_tiny" / "prepared",
    )
    parser.add_argument("--sae-samples", type=int, default=200_000)
    parser.add_argument("--quality-render-size", type=int, default=512)
    args = parser.parse_args()

    fixed_path = args.fixed.resolve()
    compact_path = args.compact.resolve()
    fixed = json.loads(fixed_path.read_text(encoding="utf-8"))
    compact = json.loads(compact_path.read_text(encoding="utf-8"))
    experiment = compact.get("experiment", {})
    if experiment.get("standalone_no_external_oracles") is not True:
        parser.error("compact result is not standalone")
    maximum_l2 = float(experiment.get("max_paper_l2", 1.55))
    maximum_linf = float(experiment.get("max_paper_linf", 3.0))
    gutter = int(experiment.get("gutter_px", 4))
    fixed_assets = {asset["id"]: asset for asset in fixed.get("assets", [])}
    environment = dict(os.environ)
    python_root = str((repository / "python").resolve())
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in (python_root, environment.get("PYTHONPATH", "")) if value
    )

    for asset in compact.get("assets", []):
        asset_id = str(asset["id"])
        fixed_asset = fixed_assets.get(asset_id)
        target = fixed_target(fixed_asset) if fixed_asset is not None else None
        if target is None:
            continue
        protected = [
            method
            for method in asset.get("methods", [])
            if quality_passes(
                method,
                target,
                maximum_l2=maximum_l2,
                maximum_linf=maximum_linf,
            )
        ]
        if not protected:
            continue
        incumbent_texels = min(int(method["texture_texels"]) for method in protected)
        asset_directory = compact_path.parent / "assets" / asset_id
        sources: list[tuple[int, dict[str, Any], Path]] = []
        for method in protected:
            if (
                method.get("standalone_layout_generator")
                == "standalone_integer_recrop"
            ):
                continue
            uv = source_uv_path(asset_directory, method)
            if uv is not None:
                sources.append((int(method["texture_texels"]), method, uv))
        if not sources:
            continue
        _, source, source_uv = min(sources, key=lambda item: (item[0], str(item[1]["id"])))
        document = json.loads(source_uv.read_text(encoding="utf-8"))
        candidate = integer_recrop_document(document, outer_padding=gutter)
        texels = int(candidate["atlas_width"]) * int(candidate["atlas_height"])
        if texels >= incumbent_texels:
            continue
        scratch = asset_directory / "_standalone_integer_recrop_scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        candidate_uv = scratch / "uv.json"
        candidate_uv.write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")
        candidate_id = (
            "sharedatlas_standalone_integer_recrop_"
            + density_repair_source_token(str(source["id"]))
        )
        print(
            f"{asset.get('label', asset_id)}: {incumbent_texels} -> {texels} texels",
            flush=True,
        )
        command = [
            sys.executable,
            str((repository / "python" / "tools" / "register_standalone_candidate.py").resolve()),
            "--fixed",
            str(fixed_path),
            "--compact",
            str(compact_path),
            "--asset",
            asset_id,
            "--source-method",
            str(source["id"]),
            "--candidate-id",
            candidate_id,
            "--candidate-label",
            "SharedAtlas standalone integer recrop",
            "--candidate-uv",
            str(candidate_uv.resolve()),
            "--generator",
            "standalone_integer_recrop",
            "--executable",
            str(args.executable.resolve()),
            "--prepared-root",
            str(args.prepared_root.resolve()),
            "--sae-samples",
            str(args.sae_samples),
            "--quality-render-size",
            str(args.quality_render_size),
        ]
        completed = subprocess.run(
            command,
            cwd=repository,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.stdout:
            print(completed.stdout, end="", flush=True)
        if completed.stderr:
            print(completed.stderr, end="", file=sys.stderr, flush=True)
        if completed.returncode == 0:
            continue
        quality_guard_message = "candidate failed the own-fixed quality guard"
        if quality_guard_message in completed.stderr:
            print(
                f"{asset.get('label', asset_id)}: excluded integer recrop "
                "because it failed the own-fixed quality guard",
                flush=True,
            )
            continue
        raise subprocess.CalledProcessError(
            completed.returncode,
            command,
            output=completed.stdout,
            stderr=completed.stderr,
        )


if __name__ == "__main__":
    main()
