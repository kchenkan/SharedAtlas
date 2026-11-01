# SharedAtlas

## Quality-Preserving Texture-Size Reduction with Completed-Atlas Feedback

**Kan Chen · Jeannie S. A. Lee · Raymond Chan**  
Singapore Institute of Technology

[Method](docs/METHOD.md) · [Results](docs/RESULTS_OVERVIEW.md) · [Full tables](results/TABLES.md) · [Code and experiments](code_docs/REPRODUCTION.md) · [Data](data/README.md) · [Citation](docs/CITATION.md)

![SharedAtlas texture-size result](assets/teaser.png)

**SharedAtlas coordinates sampling and packing by evaluating the completed atlas.** Fast-packed atlases can store more texels than their visual quality requires. We search chart sampling scales, sub-texel phase, quarter-turn placement, silhouette compaction, and texel-exact splitting, then score the actual packed RGB8 atlas.

The output is a standard texture and UV layout. The input surface parameterization is retained.

## Two methods, two modes

| Method | Where its layouts and quality targets come from |
| --- | --- |
| **SharedAtlas** | Uses its own candidates and optional fast-packer initial layouts; searches under per-asset quality bounds from Chameleon, FastAtlas, and xatlas reference atlases. |
| **Standalone SharedAtlas** | Generates its own initial layouts from raw inputs and optimizes stretch, appearance, and packing. Texture-size mode also fits RGB8 texel values. |

- **Fixed budget:** improve quality within the prescribed atlas dimensions.
- **Texture size:** reduce stored texels, measured by the cropped atlas width times height.

![Completed-atlas feedback and method stages](assets/method_overview.png)

In our experiments, we observed that layouts with similar stretch could yield substantially different texel counts after packing, motivating evaluation of the completed atlas.

## Results on 47 assets

The benchmark contains **22 BoxCutter and 25 Sketchfab assets**. Texture-size reductions below use the same per-asset smallest fast-packer atlases and ratios of summed texels.

| Dataset | Assets | SharedAtlas | Standalone SharedAtlas |
| --- | ---: | ---: | ---: |
| BoxCutter | 22 | **36.54%** fewer texels | **31.51%** fewer texels |
| Sketchfab | 25 | **27.13%** fewer texels | **23.20%** fewer texels |
| Combined | 47 | **30.03%** fewer texels | **25.76%** fewer texels |

At fixed budgets, SharedAtlas raises mean occupancy from **56.88% to 62.05%** against xatlas on the same 19 Sketchfab assets, while reducing stretch, SAE, and FLIP.

### Complete construction cost

Both methods measure the complete raw-input-to-saved-RGB8 pipeline, including child processes and all intrinsic search, quality evaluation, validation, packing, and selection. SharedAtlas also includes the three reference-packer runs. Independent final verification is a separate phase.

| Texture-size dataset | Method | Feasible outputs | Mean texels | Runtime (s) | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| BoxCutter | SharedAtlas | 22 / 22 | 235,458 | 215.61 | 264.71 |
| BoxCutter | Standalone SharedAtlas | 22 / 22 | 254,098 | 103.00 | 411.91 |
| Sketchfab | SharedAtlas | 25 / 25 | 533,532 | 848.03 | 456.10 |
| Sketchfab | Standalone SharedAtlas | 25 / 25 | 562,274 | 2,639.26 | 746.21 |

Both Standalone datasets use fresh initial-layout generation and the same fitted texture-size recipe. Their SAE and FLIP scores reflect joint layout optimization and RGB8 fitting. SharedAtlas produces smaller mean texture-size atlases and higher mean occupancy; the fitted standalone pipeline has lower mean SAE and FLIP.

Four-texel gutters are preferred. The reported main-method SawSword texture-size result is the single three-texel fallback. The study retains the three fixed-budget conditioning failures and six xatlas failures per mode. See [outcomes, matched comparisons, and complete timing scope](docs/RESULTS_OVERVIEW.md).

### Qualitative comparisons

![Ten curated texture-size comparisons](assets/nonidentical_method_comparison.png)

The examples compare the main method with the three fast packers. Reductions use each asset's smallest fast-packer atlas; aggregate claims use the complete reported cohorts.

![Additional SharedAtlas results](assets/input_sharedatlas_results.png)

## Programs and experiment recipe

The folder contains buildable C++ sources, the Python method implementations, two dedicated entrypoints, and a common construction/verification adapter:

```text
code/run_conditioned.py   # SharedAtlas
code/run_standalone.py    # Standalone SharedAtlas
code/release_runner.py   # common opt-in construction and separate verification
```

From `code/`, build and install the dependencies in a dedicated environment:

```powershell
cmake -S . -B build_release -G Ninja -DCMAKE_BUILD_TYPE=Release -DSHAREDATLAS_BUILD_TESTS=OFF
cmake --build build_release --config Release
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

Then inspect a plan for the bundled procedural-color example:

```powershell
python run_conditioned.py --mode texture-size --mesh ./data/synthetic/identity_square.obj --resolution 1024 --executable ./build_release/sharedatlas_eval.exe --output ./runs/example-main-size --asset-id identity_square
python run_standalone.py --mode texture-size --mesh ./data/synthetic/identity_square.obj --resolution 1024 --executable ./build_release/sharedatlas_eval.exe --output ./runs/example-standalone-size --asset-id identity_square
```

These commands print plans. Add `--execute` to perform a **new** construction. After all measured algorithms finish, run the explicit independent `verify` command described in [REPRODUCTION.md](code_docs/REPRODUCTION.md). All four method/mode routes and the 47-input cohort workflow are documented there. Complete process-tree cost collection currently uses the Windows observer.

The adapter reuses the recorded numerical implementations with relocatable administration. It has been statically reviewed; no new experiment, native check, compilation, rendering, or execution test was performed while the separate ablation was measuring. New executions produce new outputs and timings. Exact paper aggregates are supplied as recorded data rather than promised as a bitwise replay of one historical command.

## Included data

- **470 final records:** all five methods, 47 assets, and both modes, including failures and missing measurements.
- **Tables 1–3:** full-precision means, counts, presentation ranks, paired comparisons, and provenance.
- **138 ablation records:** the current cumulative Table 3 on matched 22/24-asset cohorts. The ongoing follow-up ablation is excluded.
- **47-input manifest:** source/archive references, exact prepared-file hashes, dimensions, original texel denominators, and acquisition instructions.
- **Synthetic examples:** small source-UV OBJ inputs for trying the programs.

Third-party raw benchmark models and albedo images are obtained separately under their own terms. [Data instructions](data/README.md) identify the exact inputs used here. [Full result tables](results/TABLES.md) are readable Markdown; the accompanying JSON retains full precision and output–quality–cost bindings.

## Citation and release information

See [citation](docs/CITATION.md), [licensing information](LICENSE_NOTICE.md), and [release status](RELEASE_STATUS.md). Source-code licensing is not newly assigned by this preparation. Third-party licenses and author credits remain associated with their respective sources.

To use this folder as a GitHub repository or GitHub Pages project, see [PUBLISHING.md](PUBLISHING.md). This preparation creates local files; it does not create or publish a remote repository.
