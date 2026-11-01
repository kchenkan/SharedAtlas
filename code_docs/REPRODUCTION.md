# Programs and reproduction boundaries

This release contains **both SharedAtlas programs**: the baseline-conditioned
method (`conditioned`) and Standalone SharedAtlas (`standalone`), each in
fixed-budget and texture-size mode. They are Python orchestration plus the
in-tree C++ evaluator/packers, not just three competitor implementations.

The public adapter is `code/release_runner.py`. It is a **new, relocatable
single-asset orchestration layer** over the frozen numerical functions. It is
not a launcher for any author's experiment directory. It defaults to printing
a plan; `--execute` is required to start an algorithm or final verification.
No experiment, test, native check, rendering, or compilation was run while
preparing this adapter because an independent measurement was in progress.
Its current validation status is source-level review, not an executed smoke
test. Preserve this qualification until release validation is performed in an
uncontended environment.

## 1. Build and runtime

Work from `code/`, which is the self-contained build root. Native compilation
requires CMake 3.24+, a C++20 compiler, and a compatible build tool. For example
with a configured Windows C++/Ninja environment:

```powershell
cmake -S . -B build_release -G Ninja -DCMAKE_BUILD_TYPE=Release -DSHAREDATLAS_BUILD_TESTS=OFF
cmake --build build_release --config Release
```

The resulting evaluator is normally `build_release/sharedatlas_eval.exe` with
Ninja, or `build_release/Release/sharedatlas_eval.exe` with a multi-configuration
generator. Set the actual path explicitly in each command below.

The CMake project pins Eigen 3.4.0, nlohmann/json 3.11.3, xatlas commit
`f700c7790aaa030e794b52ba7791a05c085faf0c`, and the FastAtlas shader archive by
SHA-256. The first configure can download these dependencies. An offline
FastAtlas shader directory can be supplied with
`-DSHAREDATLAS_FASTATLAS_SHADER_DIR=<directory>`. Preserve its existing license
and provenance notices. Catch2 is needed only if native tests are enabled.

Python requires 3.11+ and the dependencies declared in the release
`pyproject.toml`: NumPy, Pillow, OpenCV headless, `flip-evaluator==1.7`, and
**SciPy** (the sparse RGB8 fitting solver uses it). Install into a dedicated
environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

The evaluator/core is C++20, but the released **complete process-tree runtime
and working-set observer is Windows-specific**. The public adapter refuses to
replace that observer with unreported Linux/macOS measurements. A new platform
backend would require separate validation and a separately identified timing
batch. Runtime memory units are MiB (`2^20` bytes). Algorithm import/startup
preparation and observer readiness/teardown are outside its measured method
clock, consistently with the recorded studies.

## 2. Input contract

Supply a triangulated OBJ with complete face-corner source UVs, and optionally
its source albedo PNG. Omitting `--texture` selects the paper's continuous
procedural RGB reference signal. This is a source-UV atlas optimization study,
not a new surface parameterization/unwrapping program.

`--resolution` is the prepared square source embedding and the fixed-budget
allocation (512, 1024, or 2048 in the paper). For a non-square original texture,
also pass `--input-texture-texels W*H`; this denominator is not automatically
replaced by the square embedding's area. The source UV embedding must follow
the input manifest/acquisition instructions. Do not independently rescale the
UVs and then keep the original metrics denominator.

For conditioned texture-size runs, use a clean input directory with no
`<asset-id>_repeats.json` beside the configured inputs. The original full
pipeline can discover that legacy file implicitly. This no-reuse adapter
therefore fails closed before measurement if it exists; it does not merely
log an ignored manifest or silently change the construction protocol.

The release supplies the declared 22 BoxCutter + 25 Sketchfab input manifest,
source locations/checksums, and redistributable toy examples. Third-party raw
assets are not implicitly relicensed as SharedAtlas code. Obtain them from
their official sources under their own terms, verify the listed hashes, and
keep attribution. Do not substitute all 67/64 source archive entries for the
predeclared paper cohort without labeling a new study.

## 3. Four supported construction routes

The examples use one asset. Replace the paths with acquired/prepared data or a
toy example. The output directory must not already exist. A first invocation
without `--execute` prints the resolved plan and starts no algorithm.

### Baseline-conditioned SharedAtlas: fixed budget

```powershell
python release_runner.py --method conditioned --mode fixed-budget --mesh C:/data/asset/input.obj --texture C:/data/asset/source_albedo.png --resolution 1024 --input-texture-texels 1048576 --executable ./build_release/sharedatlas_eval.exe --output C:/runs/main-fixed-asset --asset-id asset --timeout 21600 --execute
```

This reuses the measured fixed-budget algorithm: three raw reference packers
plus the 8-start own quality-ensemble/silhouette candidate, intrinsic SAE/FLIP
evaluation, corrected native-gutter generator/selector checks, any eligible
fixed-axis refinement, selection, and actual RGB8 output. The candidate pool
and search parameters are not reimplemented in the adapter.

### Baseline-conditioned SharedAtlas: texture size

```powershell
python release_runner.py --method conditioned --mode texture-size --mesh C:/data/asset/input.obj --texture C:/data/asset/source_albedo.png --resolution 1024 --input-texture-texels 1048576 --executable ./build_release/sharedatlas_eval.exe --output C:/runs/main-size-asset --asset-id asset --timeout 600 --execute
```

This invokes the complete original texture-size construction through the
corrected native-certified namespace: all three reference layouts, the own
uniform/adaptive initial layouts, fresh baseline-envelope computations, all
decision-quality evaluations, refinement/splitting/repacking, actual RGB8,
and selection. Maximum output dimension is 2048, starting texture-scale
fraction 0.5 with 64 steps, and the original texture-size stretch caps are
`L2<=1.55` and `Linf<=3`, with the original tolerances. Fixed mode instead uses
its asset-specific baseline envelope, not these two constant caps.

The corrected namespace is created **after** the outer performance hooks.
Its lazy real-native acceptance tests and selector backstop use that same
measured native runner; their cost and continued candidate search are inside
the method clock. No unsafe inherited analytic gutter certificate is accepted
as a substitute for actual native validation.

### Standalone SharedAtlas: fixed budget

```powershell
python release_runner.py --method standalone --mode fixed-budget --mesh C:/data/asset/input.obj --texture C:/data/asset/source_albedo.png --resolution 1024 --input-texture-texels 1048576 --executable ./build_release/sharedatlas_eval.exe --output C:/runs/standalone-fixed-asset --asset-id asset --timeout 21600 --execute
```

The two own raw-input candidates use the in-tree integer packer,
silhouette compaction, and 16 starts; the second also enables free rotation.
The frozen fixed selector chooses among valid candidates by Linf, L2, SAE,
FLIP, occupancy, and ID in its existing order. It reads no external layout or
external quality envelope. Fixed-budget Standalone uses ordinary RGB8 baking,
not fitted texels.

### Standalone SharedAtlas: texture size

```powershell
python release_runner.py --method standalone --mode texture-size --mesh C:/data/asset/input.obj --texture C:/data/asset/source_albedo.png --resolution 1024 --input-texture-texels 1048576 --executable ./build_release/sharedatlas_eval.exe --output C:/runs/standalone-size-asset --asset-id asset --execute
```

This reuses the **fresh uniform fitted** pipeline shared by final Sketchfab
`s25a` and fresh BoxCutter `b22f1`. Both 16-start integer/free own anchors are
constructed again from raw input inside the clock. The frozen density-grid
functions choose up to two distinct valid own geometries, fit their RGB8
texels, enumerate the original split/repack frontier, native-certify actual
geometry, and select minimum actual texture area (SAE/FLIP/ID break equal-area
ties). It has no competitor output inputs and no own-anchor appearance hard
bounds. The original solver, density grid, tile sizes, candidate/ordering
budgets and packing settings come from
`configs/sketchfab_standalone25_accelerated_v1.json`, unchanged numerically.

The underlying standalone-size native calls originally have **no watchdog**;
the adapter retains that behavior. Its `--timeout` value is used only by the
separate final QA for this route. For the other three routes it explicitly
sets the native construction watchdog too. A watchdog is protection, not a
new numerical search budget. Record any timeout as a failed attempt rather
than silently retrying.

Only texture-size Standalone fits texels. Its SAE/FLIP comparison therefore
includes texture fitting and must not be described as a packing-only gain.
The historical generic command `run_sota_dataset --standalone` is a different
candidate portfolio and is **not** the final fitted standalone-size recipe.

## 4. Final QA is a separate, explicit phase

Construction writes `completion.json`, `selected.json`,
`worker/performance.json`, all candidate/failure artifacts, and
`construction_manifest.json`. A constructed selected output is labeled
`construction_completed_pending_independent_QA`, not automatically called a
certified paper result.

After **all** concurrently measured algorithms have terminated, run the
following in a fresh process for each output directory:

```powershell
python release_runner.py verify --run-dir C:/runs/main-size-asset
python release_runner.py verify --run-dir C:/runs/main-size-asset --execute
```

The first command only prints a verification plan. The second preserves the
construction output, verifies its manifest/raw-input/executable bindings,
and writes a new `independent_QA/` report. It checks actual native gutter4,
face identity/topology, direct rigid-carving lineage and grid mapping where
supported, true actual RGB8 dimensions/pixels, halo/filter-support and global
overlap, independent stretch/SAE/FLIP/storage, and the fresh actual baseline
envelope for the conditioned method. It checks the standalone-size source
density cap. It does not rerun the algorithm, fit texels, search candidates,
or claim its verification time as new method time. Failures/inconclusive
reports are retained, with a nonzero exit code. Existing QA directories are
not overwritten and there is no automatic retry.

The current public verifier supports ordinary outputs and a direct rigid
carving from an unsplit source. A legitimate final density/similarity
refinement of an already carved layout needs an additional proof of its
parent carving and explicit final global transform. That source-chain proof
is not yet implemented in this new public adapter. Such an output is saved
as `inconclusive_unsupported_source_chain` with validity **undetermined**
(exit code 3), not called geometrically invalid and not silently accepted.
Other rejected/inconclusive checks use exit code 2; an accepted output uses 0.
All four construction routes remain available; this limitation concerns the
new public QA orchestration, not a rerun or reclassification of
the authoritative frozen paper outputs.

This wrapper's new verification orchestration has not yet been executed as
part of release preparation. The original frozen study QA implementations
and results remain authoritative evidence for the paper. An executed public
smoke test and independent review are needed before representing this new
adapter as release-tested; source-level integration alone is not that test.

For the 47-input cohort, invoke the construction command separately for each
manifest entry and use unique output directories. Preserve every attempt,
including no-feasible-output, native failures, timeouts and missing resource
measurements. Serialize the final QA after the algorithm barrier. Do not run
quality rendering, audits or compilation alongside the performance cohort.

## 5. Exact source and version boundaries

| Role | Released implementation / recorded binding |
|---|---|
| Original full search | `python/sharedatlas/run_sota_dataset.py`, SHA-256 `bf29d9fcd38e91b4af541e8cdcf5b83a0848157ead5316a0a6e6158169802b8f` |
| Real native generator/selector integration | `native_certified_search.py` + `native_certified_repair_copies.py` + `native_raster_gate.py`; private copies require the preceding exact source |
| Fixed construction | `python/tools/run_fixed_budget_full_cohort.py`, SHA-256 `01320c96add1bcb3144eed07d42c3e3b8592962949d222e2adea7459626ef4f3`; the public adapter replaces only its four explicit native watchdog values |
| Fresh standalone-size numerical algorithm | `python/tools/run_sketchfab_standalone_cohort_accelerated.py`, SHA-256 `454374c3343793e15cbc8b28c494100536ba8944524839b3dc62e52256d13b07` |
| Exact carving acceleration | `packing_aware_carving_accelerated.py`, source-bound to the original carving implementation; unchanged numerical frontier/search |
| Public orchestrator | `release_runner.py`, version `public-single-asset-adapter-v1`; newly authored, not an unchanged historical coordinator |

The public full-size adapter removes only four **administrative** requirements
for an unreachable UVAtlas branch: its required parser flag, path resolution,
file-existence precheck, and executable fingerprint. It generates source-UV-
only configuration itself. It neither supplies a fake UVAtlas executable nor
changes parameterization or the numerical search. Original scripts continue
to retain their UVAtlas dependency. Counts of these AST edits are asserted.

For standalone size, counted private administrative edits bind the executable
path, admit procedural reference color when no albedo exists (the same Box
adaptation), and place whole-input integrity hashing outside the method clock.
The original barriers already lay outside the standalone method clock.
Numerical geometry/density/fitting/packing/native/selection functions stay
unchanged. Nothing edits the frozen on-disk originals.

## 6. Reproducing the paper numbers versus making a new run

The authoritative published records are an explicitly bound consolidation,
not one unchanged executable invocation:

* Table 1: 230 uncensored complete fixed-budget records plus five complete
  fresh watchdog supplements. All original 235 and additional five attempts
  remain in campaign history; no child-time stitching is used.
* Full-method texture size: 45 accepted original D47 outputs/costs, Abra's
  independently repaired native4 output with **its own measured full cost**,
  and Saw's same original output/cost accepted once at gutter3. The original
  gutter4 failures remain recorded. The public adapter uses strict native4
  and **does not invent a generic gutter3 search/fallback**.
* Standalone texture size: Sketchfab `s25a` and fresh uniform Box `b22f1`, both
  with their own raw-to-actual-RGB8 cost and actual output metrics. Old Box
  `perf22v2` candidate-replay results are not the final Table 2 row.
* Table 3: the current paper's accepted historical ablation/matched scopes.
  The separate live `a3u1` study is excluded from this release's paper results.

Use the supplied current result ledger/CSV exports for the exact paper
aggregates, ranks, paired comparisons and per-record output/cost provenance.
New adapter runs produce **new** outputs and new clocks. Do not paste their
timings onto an old UV layout, fitted texture or figure; do not claim bitwise
paper reproduction just because an aggregate rounds to the same number.

## 7. Source closure and historical entrypoints

The self-contained build contains `CMakeLists.txt`, `cpp/include/`,
`cpp/src/`, the Python `sharedatlas` package, and the `tools` helpers used
below. Keep local copyright/license/provenance files with the sources.
The safe small closure for this adapter includes:

```text
python/sharedatlas/                    # metrics, fitting, packing, native gate, observer, core
python/tools/run_fixed_budget_full_cohort.py
python/tools/profile_conditioned_full_pipeline_accelerated.py
python/tools/replay_external_baseline_performance.py
python/tools/run_sketchfab_standalone_cohort_accelerated.py
python/tools/replay_standalone_performance_sources.py
python/tools/transfer_obj_uv.py
configs/sketchfab_standalone25_accelerated_v1.json
```

Retaining the remaining small `tools/` closure is preferable to removing a
lazy import used by a proof/reporting path. Original historical cohort
controllers/configurations document provenance and use author-local prepared
roots/one-time authorization guards. Do not invoke their `prepare` or `run`
commands to create public experiments in historical result directories.
`release_runner.py` constructs its own per-asset metadata and never reads
their selected UV layouts, fitted PNGs or old quality rows for initialization.
