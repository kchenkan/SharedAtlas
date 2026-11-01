# Benchmark data manifest

This public package includes **no third-party raw meshes or textures**. It contains a 47-asset manifest with existing audited SHA-256 hashes, preparation metadata, and acquisition references. The small synthetic examples in `examples/` are separate from these benchmark assets.

## Amount and representation

The measured benchmark uses 22 BoxCutter meshes and 25 Sketchfab meshes plus 25 prepared albedo image files: 72 primary files, 86,008,160 bytes (82.02 MiB). BoxCutter contributes 14,582,455 bytes; Sketchfab contributes 71,425,705 bytes. These are filesystem sizes, not new experimental measurements or a new hash audit. Image headers identify 18 PNG and 7 JPEG files; all prepared names end in `.png`, but original byte encoding and hashes are preserved.

The manifest describes the **actual prepared inputs**. Sketchfab preparation preserves surface/UV correspondence while triangulating polygons; nonsquare images are embedded in a square reference with corresponding UV scaling. The storage denominator remains the original image width times height. BoxCutter uses an analytic object-space RGB diagnostic signal rather than production albedo.

## Acquire locally

1. Follow the original paper/supplement links in `upstream_sources.json`. Obtain `BoxCutter_Results.zip` and the Knodt–Gao `tog-24-0100-File003.zip` supplement under their applicable terms. Expected archive hashes are in `asset_inventory.json`.
2. Retain upstream notices and confirm asset-specific redistribution/attribution requirements. The separate BoxCutter software MIT notice is not a blanket model-data license. The acquired Sketchfab supplement has source links but no per-asset license manifest.
3. Run the bundled deterministic preparation utilities as shown below, then select the 47 asset IDs listed in the manifest. The upstream collections contain 67 and 64 models respectively; this published benchmark uses their 22 and 25 source-valid inputs.
4. Match the prepared mesh/texture hashes and original texel denominators in the manifest before comparing results.

`repo:` values are stable provenance identifiers from the study workspace, not bundled downloads or private absolute paths. No license for third-party assets is inferred or assigned by this release.

## Prepare the acquired archives

From the release root, with the Python dependencies in `../code_docs/REPRODUCTION.md` installed, place the two acquired archives at the corresponding locations under `local_inputs/data/external/`. The following commands prepare inputs under the same `data/...` paths used by the manifest. They create local data and preparation configuration files; they do not run atlas experiments. Use a new local preparation directory rather than overwriting existing inputs.

```powershell
python code/python/tools/prepare_boxcutter67.py --archive ./local_inputs/data/external/boxcutter/BoxCutter_Results.zip --output ./local_inputs/data/external/boxcutter/prepared --config ./local_inputs/configs/boxcutter67.json
python code/python/tools/prepare_sketchfab64.py --archive ./local_inputs/data/external/knodt_gao_sketchfab64/tog-24-0100-File003.zip --raw-root ./local_inputs/data/external/knodt_gao_sketchfab64/official_raw --output ./local_inputs/data/external/knodt_gao_sketchfab64/prepared --config ./local_inputs/configs/sketchfab64.json
```

## Prepare a NEW experiment plan

`prepare_experiments.py` is a standard-library-only command generator for the two released methods and two modes. It does not execute algorithms or QA. It validates the 47-entry inventory and, only with explicit `--check-inputs`, reads and hashes the selected prepared meshes/albedo files. `--input-root` is the directory containing `data/...`; it is not the `prepared/` directory itself. Omit `--dataset` to plan all 47 assets, or select `boxcutter67` / `sketchfab64`.

```powershell
python data/prepare_experiments.py --input-root ./local_inputs --method conditioned --mode fixed-budget --executable ./code/build_release/sharedatlas_eval.exe --output-root ./new_runs/conditioned_fixed --check-inputs
python data/prepare_experiments.py --input-root ./local_inputs --method standalone --mode texture-size --dataset boxcutter67 --executable ./code/build_release/sharedatlas_eval.exe --output-root ./new_runs/standalone_size_box --check-inputs
```

Each NEW output root receives `jobs.json`, an execution README, `run_algorithms.ps1`, and `run_verification.ps1`. Review them before explicitly invoking either script. The first script records all serial construction attempts, including failures, before writing an all-algorithms-terminated barrier. The second refuses to run without that barrier, performs separate actual-output QA, and never retries construction. Keep all failed/incomplete attempts and distinguish attempted, feasible, and measured counts before computing aggregates. These release adapters/scripts have source-level review only; no smoke test or experiment was run while preparing this package.

The declared watchdog is 21,600 seconds for fixed budget and 600 seconds for texture size. Original Standalone texture-size construction native calls retain their no-watchdog policy; its 600-second setting governs independent QA. No automatic three-pixel fallback or historical-result replay is enabled. The generated runs form a new batch and do not overwrite the published JSON results.
