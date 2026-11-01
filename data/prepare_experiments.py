"""Prepare NEW benchmark commands without executing algorithms or verification.

Uses only the Python standard library. Input contents are read/hash-checked only
with --check-inputs. The generated PowerShell scripts are explicitly opt-in:
all serial construction attempts finish before separate verification can start.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import re


DATASETS = {"boxcutter67": 22, "sketchfab64": 25}
SAFE_ID = re.compile(r"[A-Za-z0-9_-]+\Z")
SHA256 = re.compile(r"[0-9a-fA-F]{64}\Z")
RELEASE_ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def resolve_artifact(artifact: dict, input_root: Path) -> Path:
    identifier = artifact.get("artifact_id", "")
    if not isinstance(identifier, str) or not identifier.startswith("repo:data/"):
        raise ValueError(f"Expected a repo:data/ input identifier, got {identifier!r}")
    relative = PurePosixPath(identifier[5:])
    if "\\" in identifier or ":" in identifier[5:] or any(part in ("", ".", "..") for part in relative.parts):
        raise ValueError(f"Unsafe input identifier: {identifier!r}")
    target = input_root.joinpath(*relative.parts).resolve()
    if not target.is_relative_to(input_root):
        raise ValueError(f"Input identifier escapes --input-root: {identifier!r}")
    expected = artifact.get("sha256", "")
    if not isinstance(expected, str) or not SHA256.fullmatch(expected):
        raise ValueError(f"Missing or malformed existing SHA-256: {identifier!r}")
    return target


def read_inventory(path: Path) -> list[dict]:
    inventory = json.loads(path.read_text(encoding="utf-8"))
    assets = inventory.get("assets")
    if not isinstance(assets, list) or len(assets) != 47 or inventory.get("benchmark_assets") != 47:
        raise ValueError("The published input inventory must contain exactly 47 assets")
    counts = Counter(asset.get("dataset") for asset in assets)
    if counts != Counter(DATASETS):
        raise ValueError(f"Expected BoxCutter22 + Sketchfab25, got {dict(counts)}")
    identities = [(asset.get("dataset"), asset.get("asset_id")) for asset in assets]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate dataset/asset identity in inventory")
    for asset in assets:
        if not isinstance(asset.get("asset_id"), str) or not SAFE_ID.fullmatch(asset["asset_id"]):
            raise ValueError("Each asset_id must be a simple filesystem-safe identifier")
        if asset.get("input_resolution") not in (512, 1024, 2048):
            raise ValueError(f"Unsupported prepared resolution: {asset['asset_id']}")
        texels = asset.get("original_input_texture_texels")
        if not isinstance(texels, int) or isinstance(texels, bool) or texels <= 0:
            raise ValueError(f"Invalid original texel denominator: {asset['asset_id']}")
        if not isinstance(asset.get("mesh"), dict):
            raise ValueError(f"Missing actual prepared mesh: {asset['asset_id']}")
        texture = asset.get("source_texture")
        if asset["dataset"] == "sketchfab64" and not isinstance(texture, dict):
            raise ValueError(f"Missing actual prepared source albedo: {asset['asset_id']}")
    return assets


ALGORITHMS_PS1 = r'''# Explicit execution only. This script runs NEW complete constructions serially.
[CmdletBinding()]
param([string]$Python = "python")
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $false
$plan = Get-Content -LiteralPath (Join-Path $PSScriptRoot "jobs.json") -Raw | ConvertFrom-Json
$attempts = Join-Path $PSScriptRoot "algorithm_attempts"
$barrier = Join-Path $PSScriptRoot "all_algorithms_terminated.json"
if ((Test-Path -LiteralPath $attempts) -or (Test-Path -LiteralPath $barrier)) {
    throw "This plan has already been started. Preserve it; do not resume, retry, or overwrite it."
}
foreach ($job in $plan.jobs) {
    if (Test-Path -LiteralPath $job.output_directory) {
        throw "A declared algorithm output already exists: $($job.output_directory)"
    }
}
New-Item -ItemType Directory -Path $attempts | Out-Null
$receipts = @()
foreach ($job in $plan.jobs) {
    $started = [DateTime]::UtcNow.ToString("o")
    $code = -1
    $launchError = $null
    try {
        [string[]]$arguments = $job.algorithm.arguments
        $global:LASTEXITCODE = $null
        & $Python @arguments
        if ($null -ne $LASTEXITCODE) { $code = [int]$LASTEXITCODE }
    } catch {
        $launchError = $_.Exception.Message
    }
    $receipt = [ordered]@{ job_id = $job.job_id; dataset = $job.dataset;
        asset_id = $job.asset_id; started_utc = $started;
        terminated_utc = [DateTime]::UtcNow.ToString("o"); exit_code = $code;
        launch_error = $launchError; output_directory = $job.output_directory;
        automatic_retry = $false }
    $receipt | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $attempts "$($job.job_id).json") -Encoding UTF8
    $receipts += $receipt
}
# Reached only after every serial algorithm process returned, including failures.
[ordered]@{ state = "all_algorithm_attempts_terminated"; job_count = $plan.job_count;
    terminated_count = $receipts.Count; plan_sha256 = (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot "jobs.json") -Algorithm SHA256).Hash.ToLowerInvariant();
    verification_performed = $false; automatic_retry = $false } |
    ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $barrier -Encoding UTF8
Write-Host "All algorithm attempts terminated. Keep all failures. Verification is a separate explicit script."
'''


VERIFICATION_PS1 = r'''# Independent verification only; never starts/retries construction.
[CmdletBinding()]
param([string]$Python = "python")
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $false
$jobsPath = Join-Path $PSScriptRoot "jobs.json"
$plan = Get-Content -LiteralPath $jobsPath -Raw | ConvertFrom-Json
$barrierPath = Join-Path $PSScriptRoot "all_algorithms_terminated.json"
if (-not (Test-Path -LiteralPath $barrierPath)) {
    throw "No all-algorithms barrier. Do not verify while any construction is running."
}
$barrier = Get-Content -LiteralPath $barrierPath -Raw | ConvertFrom-Json
$planHash = (Get-FileHash -LiteralPath $jobsPath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($barrier.state -ne "all_algorithm_attempts_terminated" -or
    $barrier.terminated_count -ne $plan.job_count -or $barrier.plan_sha256 -ne $planHash) {
    throw "The completed construction barrier does not match this full plan."
}
foreach ($job in $plan.jobs) {
    $receiptPath = Join-Path (Join-Path $PSScriptRoot "algorithm_attempts") "$($job.job_id).json"
    if (-not (Test-Path -LiteralPath $receiptPath)) { throw "Missing algorithm attempt: $($job.job_id)" }
    $receipt = Get-Content -LiteralPath $receiptPath -Raw | ConvertFrom-Json
    if ($receipt.job_id -ne $job.job_id -or -not $receipt.terminated_utc) { throw "Incomplete algorithm attempt receipt" }
    if (Test-Path -LiteralPath (Join-Path $job.output_directory "independent_QA")) {
        throw "Independent QA already exists. Preserve it; no automatic repeat."
    }
}
$receiptsRoot = Join-Path $PSScriptRoot "verification_attempts"
if (Test-Path -LiteralPath $receiptsRoot) { throw "Verification has already been started; preserve existing records." }
New-Item -ItemType Directory -Path $receiptsRoot | Out-Null
foreach ($job in $plan.jobs) {
    $code = $null
    $failure = $null
    $state = "not_verifiable_incomplete_construction"
    # Failed/incomplete attempts remain in the plan and are not silently dropped.
    $hasInputs = $true
    foreach ($relative in @("construction_manifest.json", "completion.json", "plan.json", "selected.json", "worker/performance.json")) {
        if (-not (Test-Path -LiteralPath (Join-Path $job.output_directory $relative))) { $hasInputs = $false }
    }
    if ($hasInputs) {
        $state = "verification_attempted"
        try {
            [string[]]$arguments = $job.verification.arguments
            $global:LASTEXITCODE = $null
            & $Python @arguments
            $code = if ($null -ne $LASTEXITCODE) { [int]$LASTEXITCODE } else { -1 }
        } catch { $failure = $_.Exception.Message }
    }
    [ordered]@{ job_id = $job.job_id; dataset = $job.dataset; asset_id = $job.asset_id;
        state = $state; exit_code = $code; error = $failure;
        terminated_utc = [DateTime]::UtcNow.ToString("o");
        verification_is_method_time = $false; algorithm_rerun = $false } |
        ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $receiptsRoot "$($job.job_id).json") -Encoding UTF8
}
Write-Host "Verification attempts finished. Inspect each independent_QA report and every failed/missing attempt before aggregating."
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=Path(__file__).with_name("asset_inventory.json"))
    parser.add_argument("--input-root", type=Path, required=True, help="Root containing data/... corresponding to repo:data/... identifiers")
    parser.add_argument("--method", choices=("conditioned", "standalone"), required=True)
    parser.add_argument("--mode", choices=("fixed-budget", "texture-size"), required=True)
    parser.add_argument("--executable", type=Path, required=True, help="Path to the native evaluator; not invoked or checked by this planner")
    parser.add_argument("--output-root", type=Path, required=True, help="NEW plan/output directory; existing paths are never overwritten")
    parser.add_argument("--dataset", choices=tuple(DATASETS))
    parser.add_argument("--check-inputs", action="store_true", help="Explicitly read and SHA-256-check selected actual meshes/albedo files")
    args = parser.parse_args()
    inventory_path = args.inventory.resolve()
    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    executable = args.executable.resolve()
    if output_root.exists():
        raise FileExistsError("--output-root must be NEW; no overwrite, resume, retry, or force")
    runner = RELEASE_ROOT / "code" / "release_runner.py"
    if not runner.is_file():
        raise FileNotFoundError(f"Bundled public runner is missing: {runner}")
    all_assets = read_inventory(inventory_path)
    assets = [asset for asset in all_assets if args.dataset is None or asset["dataset"] == args.dataset]
    timeout = 21600 if args.mode == "fixed-budget" else 600
    jobs = []
    checked = []
    for index, asset in enumerate(assets):
        mesh = resolve_artifact(asset["mesh"], input_root)
        texture = resolve_artifact(asset["source_texture"], input_root) if asset.get("source_texture") else None
        for artifact, path in ((asset["mesh"], mesh), (asset.get("source_texture"), texture)):
            if artifact is not None and args.check_inputs:
                if path is None or not path.is_file():
                    raise FileNotFoundError(path)
                actual = digest(path)
                if actual.lower() != artifact["sha256"].lower():
                    raise ValueError(f"Actual prepared input hash mismatch: {artifact['artifact_id']}")
                checked.append({"artifact_id": artifact["artifact_id"], "sha256": actual})
        job_id = f"{index:03d}_{asset['dataset']}_{asset['asset_id']}"
        run_root = output_root / "runs" / job_id
        arguments = [str(runner), "--method", args.method, "--mode", args.mode,
                     "--mesh", str(mesh), "--resolution", str(asset["input_resolution"]),
                     "--input-texture-texels", str(asset["original_input_texture_texels"]),
                     "--asset-id", asset["asset_id"], "--executable", str(executable),
                     "--output", str(run_root), "--timeout", str(timeout)]
        if texture is not None:
            arguments += ["--texture", str(texture)]
        arguments.append("--execute")
        jobs.append({"job_id": job_id, "dataset": asset["dataset"], "asset_id": asset["asset_id"],
                     "input_resolution": asset["input_resolution"],
                     "original_input_texture_texels": asset["original_input_texture_texels"],
                     "mesh_binding": asset["mesh"], "source_texture_binding": asset.get("source_texture"),
                     "output_directory": str(run_root),
                     "algorithm": {"program": "python", "arguments": arguments},
                     "verification": {"program": "python", "arguments": [str(runner), "verify", "--run-dir", str(run_root), "--execute"]}})
    plan = {"schema_version": 1, "planner": "prepare-experiments-v1", "method": args.method, "mode": args.mode,
            "inventory_sha256": digest(inventory_path), "published_inventory_asset_count": 47,
            "job_count": len(jobs), "input_root": str(input_root), "native_timeout_seconds": timeout,
            "standalone_size_watchdog_note": "Original Standalone texture-size construction retains its no-watchdog native calls; --timeout 600 applies to its independent QA.",
            "input_hash_check_requested": args.check_inputs, "checked_inputs": checked,
            "algorithms_executed_by_planner": 0, "verification_executed_by_planner": 0,
            "historical_paper_ledger_replay": False, "automatic_retry": False,
            "gutter_px": 4, "automatic_gutter3_fallback": False,
            "execution_order": "All serial construction attempts terminate before any independent verification; failures and incomplete attempts are retained.",
            "jobs": jobs}
    readme = f"""# NEW {args.method} / {args.mode} execution plan

This directory contains {len(jobs)} planned assets, not experiment results. The
planner ran no algorithm, native check, renderer, test, or verification. Raw
input hashes were {'explicitly checked' if args.check_inputs else 'NOT read or checked (use --check-inputs during preparation to opt in)'}.

1. Review `jobs.json`, acquired input paths, executable, original texel
   denominators, and the public adapter's source-level validation qualification
   in the release `code_docs/REPRODUCTION.md`. These commands create a NEW batch,
   not a bitwise replay or replacement of the published ledger. Each generated
   algorithm command already contains `--execute`; the planner never invokes it.
2. With the required Windows Python environment active, explicitly run
   `./run_algorithms.ps1`. It serially waits for every construction, records all
   exit codes/errors in `algorithm_attempts/`, keeps unsuccessful outputs, and
   writes `all_algorithms_terminated.json` only after all attempts return. Do not
   run verification, rendering, tests, compilation, or competing experiments
   during this phase. `-Python <interpreter>` selects a different Python executable.
3. Only after that full barrier, explicitly run `./run_verification.ps1` in the
   same environment. It cannot launch/retry algorithms. Complete constructions
   receive separate actual-output QA; incomplete attempts remain listed with
   a missing-verification status. QA is excluded from construction time.
4. Inspect every run's `completion.json`, `construction_manifest.json`, measured
   resource record, `independent_QA/` report, and both receipt directories before
   reporting attempted/feasible/measured counts, all-attempt and feasible-output
   means. A zero algorithm exit is not a QA pass. Retain failures and null costs.

Both scripts refuse an already-started phase. An interruption is not permission
to delete artifacts, resume, or rerun automatically. Keep the existing attempt
and declare a separate new batch if another run is authorized. The generated
scripts are source-reviewed release utilities, not an executed benchmark smoke
test. Numerical search budgets and the four-pixel rule are unchanged; no automatic
three-pixel fallback is enabled. For Standalone texture-size, original construction
native calls have no watchdog; the declared 600 seconds governs independent QA.
"""
    output_root.mkdir(parents=True, exist_ok=False)
    for name, content in (("jobs.json", json.dumps(plan, indent=2, ensure_ascii=False, allow_nan=False) + "\n"),
                          ("run_algorithms.ps1", ALGORITHMS_PS1),
                          ("run_verification.ps1", VERIFICATION_PS1), ("README.md", readme)):
        with (output_root / name).open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
    print(json.dumps({"state": "plan_only_no_execution", "jobs": len(jobs),
                      "checked_input_files": len(checked), "output_root": str(output_root)}))


if __name__ == "__main__":
    main()
