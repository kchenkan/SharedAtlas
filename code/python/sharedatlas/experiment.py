"""M5 controlled benchmark runner and command-line entry point."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import traceback
from pathlib import Path
from typing import Any

from .baselines import NATIVE_METHOD_COVERAGE, all_methods, run_controlled_method
from .dataset import load_dataset
from .plots import write_benchmark_plots
from .report import (
    build_summary,
    write_results_csv,
    write_summary_json,
    write_summary_markdown,
)


def _read_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    if not isinstance(config, dict) or config.get("version") != 1:
        raise ValueError("Experiment config must be an object with version 1")
    return config


def _positive_integer_list(config: dict[str, Any], name: str) -> list[int]:
    values = config.get(name)
    if not isinstance(values, list) or not values or not all(
        isinstance(value, int) and value > 0 for value in values
    ):
        raise ValueError(f"{name} must be a non-empty array of positive integers")
    return values


def _nonnegative_integer_list(config: dict[str, Any], name: str) -> list[int]:
    values = config.get(name)
    if not isinstance(values, list) or not values or not all(
        isinstance(value, int) and value >= 0 for value in values
    ):
        raise ValueError(
            f"{name} must be a non-empty array of non-negative integers"
        )
    return values


def _distortion_budgets(config: dict[str, Any]) -> list[dict[str, float]]:
    raw = config.get("distortion_budgets", [
        {"max_conformal": 10.0, "max_area_stretch": 10.0}
    ])
    if not isinstance(raw, list) or not raw:
        raise ValueError("distortion_budgets must be a non-empty array")
    budgets: list[dict[str, float]] = []
    for index, value in enumerate(raw):
        if not isinstance(value, dict):
            raise ValueError(f"distortion_budgets[{index}] must be an object")
        conformal = float(value.get("max_conformal", 0.0))
        area = float(value.get("max_area_stretch", 0.0))
        if conformal < 1.0 or area < 1.0:
            raise ValueError("Distortion limits must be at least 1")
        budgets.append({"max_conformal": conformal, "max_area_stretch": area})
    return budgets


def _flatten_report(
    report: dict[str, Any], metadata: dict[str, Any]
) -> dict[str, Any]:
    row = dict(metadata)
    row.update(report)
    runtime = report.get("runtime_ms", {})
    for key, value in runtime.items():
        row[f"runtime_ms_{key}"] = value
    row.pop("runtime_ms", None)
    row["status"] = "ok"
    row["failure_reason"] = ""
    return row


def _safe_component(value: float | int | str) -> str:
    return str(value).replace(".", "p").replace("/", "_").replace("\\", "_")


def run_experiment(
    config_path: str | Path,
    *,
    output_directory: str | Path | None = None,
    executable: str | Path | None = None,
) -> dict[str, Any]:
    config_source = Path(config_path).resolve()
    config = _read_config(config_source)
    dataset_value = config.get("dataset")
    if not isinstance(dataset_value, str):
        raise ValueError("dataset must be a path string")
    dataset = load_dataset(config_source.parent / dataset_value)
    methods_by_id = all_methods()
    method_ids = config.get("methods", list(methods_by_id))
    if not isinstance(method_ids, list) or not method_ids:
        raise ValueError("methods must be a non-empty array")
    unknown = [value for value in method_ids if value not in methods_by_id]
    if unknown:
        raise ValueError(f"Unknown method IDs: {', '.join(unknown)}")
    resolutions = _positive_integer_list(config, "resolutions")
    gutters = _nonnegative_integer_list(config, "gutters")
    budgets = _distortion_budgets(config)

    configured_output = config.get("output_directory", "../build/experiments/m5")
    output = (
        Path(output_directory).resolve()
        if output_directory is not None
        else (config_source.parent / configured_output).resolve()
    )
    output.mkdir(parents=True, exist_ok=True)
    configured_executable = config.get("executable", "../build/sharedatlas_eval.exe")
    evaluator = (
        Path(executable).resolve()
        if executable is not None
        else (config_source.parent / configured_executable).resolve()
    )
    if not evaluator.is_file():
        raise ValueError(f"Evaluator executable does not exist: {evaluator}")

    beam_width = int(config.get("beam_width", 16))
    oracle_interval = int(config.get("oracle_interval", 2))
    final_local_iterations = int(config.get("final_local_iterations", 20))
    local_iterations = int(config.get("local_iterations", 20))
    bootstrap_samples = int(config.get("bootstrap_samples", 2000))
    timeout_value = config.get("timeout_seconds", 600.0)
    timeout_seconds = None if timeout_value is None else float(timeout_value)
    if min(beam_width, final_local_iterations, local_iterations, bootstrap_samples) <= 0:
        raise ValueError("Beam, local-search, and bootstrap counts must be positive")
    if oracle_interval < 0:
        raise ValueError("oracle_interval cannot be negative")
    if timeout_seconds is not None and timeout_seconds <= 0.0:
        raise ValueError("timeout_seconds must be positive or null")

    rows: list[dict[str, Any]] = []
    runs_root = output / "runs"
    for asset in dataset.assets:
        for resolution in resolutions:
            for gutter in gutters:
                for budget in budgets:
                    for method_id in method_ids:
                        method = methods_by_id[method_id]
                        run_directory = runs_root.joinpath(
                            asset.asset_id,
                            f"r{resolution}_g{gutter}",
                            f"k{_safe_component(budget['max_conformal'])}_a{_safe_component(budget['max_area_stretch'])}",
                            method_id,
                        )
                        metadata = {
                            "dataset_id": dataset.dataset_id,
                            "asset_id": asset.asset_id,
                            "repeat_bin": asset.repeat_bin,
                            "method_id": method.method_id,
                            "method_label": method.label,
                            "method_family": method.family,
                            "resolution": resolution,
                            "gutter_px": gutter,
                            "max_conformal": budget["max_conformal"],
                            "max_area_stretch": budget["max_area_stretch"],
                        }
                        try:
                            report = run_controlled_method(
                                method,
                                asset,
                                run_directory,
                                executable=evaluator,
                                resolution=resolution,
                                gutter=gutter,
                                max_conformal=budget["max_conformal"],
                                max_area_stretch=budget["max_area_stretch"],
                                beam_width=beam_width,
                                oracle_interval=oracle_interval,
                                final_local_iterations=final_local_iterations,
                                local_iterations=local_iterations,
                                timeout_seconds=timeout_seconds,
                            )
                            rows.append(_flatten_report(report, metadata))
                        except LookupError as error:
                            rows.append(
                                {
                                    **metadata,
                                    "status": "skipped",
                                    "failure_reason": str(error),
                                    "valid": False,
                                }
                            )
                        except Exception as error:  # preserve failures in the study
                            run_directory.mkdir(parents=True, exist_ok=True)
                            (run_directory / "failure.txt").write_text(
                                traceback.format_exc(), encoding="utf-8"
                            )
                            rows.append(
                                {
                                    **metadata,
                                    "status": "failed",
                                    "failure_reason": str(error),
                                    "valid": False,
                                }
                            )
                        write_results_csv(rows, output / "results.partial.csv")

    write_results_csv(rows, output / "results.csv")
    summary = build_summary(
        rows, method_ids, bootstrap_samples, NATIVE_METHOD_COVERAGE
    )
    summary["dataset_id"] = dataset.dataset_id
    summary["run_count"] = len(rows)
    summary["config"] = str(config_source)
    write_summary_json(summary, output / "summary.json")
    write_summary_markdown(summary, output / "summary.md")
    write_benchmark_plots(rows, output / "plots")
    def sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    manifest = {
        "version": 1,
        "dataset": str(dataset.source_path),
        "config": str(config_source),
        "evaluator": str(evaluator),
        "evaluator_sha256": sha256(evaluator),
        "config_sha256": sha256(config_source),
        "dataset_sha256": sha256(dataset.source_path),
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": sys.version,
        },
        "results": "results.csv",
        "summary_json": "summary.json",
        "summary_markdown": "summary.md",
        "plots": ["plots/scale_vs_seam.svg", "plots/scale_vs_conformal.svg"],
    }
    with (output / "manifest.json").open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run SharedAtlas controlled baselines and ablations"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-directory")
    parser.add_argument("--executable")
    arguments = parser.parse_args()
    summary = run_experiment(
        arguments.config,
        output_directory=arguments.output_directory,
        executable=arguments.executable,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
