# SharedAtlas: Quality-Preserving Texture-Size Reduction with Completed-Atlas Feedback

**Kan Chen · Jeannie S. A. Lee · Raymond Chan**<br>
Singapore Institute of Technology, Singapore<br>
Proceedings of the [**33rd International Conference on Multimedia Modeling**](https://link.springer.com/conference/mmm) (MMM 2027)

[![Animated SharedAtlas comparison — watch the full video on YouTube](assets/SharedAtlas_preview.gif)](https://www.youtube.com/watch?v=FoEE1veERIs)

**[▶ Watch on YouTube](https://www.youtube.com/watch?v=FoEE1veERIs)** · [Download the full video (MP4 · 2:00 · 1080p)](https://raw.githubusercontent.com/kchenkan/SharedAtlas/main/assets/SharedAtlas_MPV_cr.mp4)

[Run the code](#quick-start) · [Method](docs/METHOD.md) · [Tables 1–3](results/TABLES.md) · [Per-asset results](results/README.md) · [Benchmark data](data/README.md) · [BibTeX](docs/CITATION.md) · [MIT license](LICENSE)

SharedAtlas reduces the number of pixels needed to store a 3D model’s surface colors. It packs each candidate, reconstructs the surface from the resulting texture, and uses the measured quality and size to decide which atlas to keep. The output is a standard RGB8 texture and UV layout.

## Choose an implementation

| | [SharedAtlas (baseline-conditioned)](code/run_conditioned.py) | [Standalone SharedAtlas](code/run_standalone.py) |
| --- | --- | --- |
| **Use it when** | You want to preserve the best quality scores of fast packers for each asset. | You want to build an atlas directly from the input without running reference packers. |
| **Reference packers** | Runs **Chameleon, FastAtlas, and xatlas**. Their scores set the quality bounds; their layouts can also seed the search. | **None at runtime.** Generates its own initial layouts and uses its own selection criteria. |
| **Texture-size objective** | Minimize texels subject to the reference bounds on stretch, color error, rendered-image error, occupancy, and size. | Minimize texels under stretch limits, fitting RGB8 colors for bilinear reconstruction. |
| **Total texel reduction, 47 assets** | **30.03%** | **25.76%** |
| **Python entry point** | [`run_conditioned.py`](code/run_conditioned.py) | [`run_standalone.py`](code/run_standalone.py) |

Both use the same C++ evaluator and support two modes: **texture size** minimizes the cropped width × height, while **fixed budget** improves quality within prescribed dimensions. The fast packers are a comparison point for both implementations, but only the conditioned implementation uses their outputs during optimization.

![Paper teaser: reconstructed surface and the xatlas and SharedAtlas texture maps](assets/teaser.png)

In this example, SharedAtlas uses **13.6% fewer texels than xatlas** and **70.9% fewer than the source**.

## How it works

Two layouts with similar stretch can require very different amounts of storage after packing. SharedAtlas evaluates the **completed atlas** instead of estimating storage from chart area alone.

1. Vary the sampling scale and sub-texel alignment of the charts.
2. Pack the actual chart masks using quarter turns and compact them into gaps. In texture-size mode, try splitting and repacking charts, moving their texels without resampling.
3. Check the packed layout and measure reconstruction quality. Select the best feasible result for the chosen mode.

![Completed-atlas feedback: sampling, packing, evaluation, and selection](assets/method_overview.png)

## Paper results

For **texture size**, the reference is the smallest valid fast-packer atlas **for each asset**. The reductions compare total texels over the same assets, not averages of per-asset percentages.

| Dataset | Assets | Reference texels | SharedAtlas | Standalone SharedAtlas |
| --- | ---: | ---: | ---: | ---: |
| BoxCutter | 22 | 8,162,428 | 5,180,076 (−36.54%) | 5,590,156 (−31.51%) |
| Sketchfab | 25 | 18,303,187 | 13,338,305 (−27.13%) | 14,056,853 (−23.20%) |
| **Combined** | **47** | **26,465,615** | **18,518,381 (−30.03%)** | **19,647,009 (−25.76%)** |

At **fixed budgets**, on the 19 Sketchfab assets with outputs from both xatlas and conditioned SharedAtlas, mean occupancy rises from **56.88% to 62.05%**. Mean stretch, surface color error (SAE), and rendered-image error (FLIP) also decrease.

### Texture-size construction cost

| Dataset | Implementation | Feasible | Mean texels | Mean time (s) | Mean peak memory (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| BoxCutter | SharedAtlas | 22/22 | 235,458 | 215.61 | 264.71 |
| BoxCutter | Standalone SharedAtlas | 22/22 | 254,098 | 103.00 | 411.91 |
| Sketchfab | SharedAtlas | 25/25 | 533,532 | 848.03 | 456.10 |
| Sketchfab | Standalone SharedAtlas | 25/25 | 562,274 | 2,639.26 | 746.21 |

Time and memory cover construction from raw input to saved RGB8 across all processes, including the three reference runs for conditioned SharedAtlas. Standalone generates its own layouts on both datasets. Only its texture-size mode fits texel colors, so its lower SAE and FLIP reflect both layout and color optimization. Independent final checks are outside the construction time.

[Tables 1–3](results/TABLES.md) report both modes and the cumulative ablation. The [results overview](docs/RESULTS_OVERVIEW.md) explains the paired comparisons, retained failures, and single three-texel gutter fallback.

![Ten texture-size comparisons with Chameleon, FastAtlas, and xatlas](assets/nonidentical_method_comparison.png)

![Additional input and SharedAtlas results](assets/input_sharedatlas_results.png)

## Quick start

Run the following from the repository root with Python 3.11+, CMake 3.24+, a C++20 compiler, and Ninja. Both entry points share the native build dependencies. The process-tree measurement used for execution requires Windows. The first CMake configure fetches pinned dependencies.

```powershell
cd code
cmake -S . -B build_release -G Ninja -DCMAKE_BUILD_TYPE=Release -DSHAREDATLAS_BUILD_TESTS=OFF
cmake --build build_release --config Release
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

Preview either plan on the bundled UV-mapped example. It uses a procedural color signal; pass `--texture` for an input albedo image.

```powershell
# Use the three reference packers.
python run_conditioned.py --mode texture-size --mesh ./data/synthetic/identity_square.obj --resolution 1024 --executable ./build_release/sharedatlas_eval.exe --output ./runs/example-main-size --asset-id identity_square

# Generate initial layouts independently.
python run_standalone.py --mode texture-size --mesh ./data/synthetic/identity_square.obj --resolution 1024 --executable ./build_release/sharedatlas_eval.exe --output ./runs/example-standalone-size --asset-id identity_square
```

Append `--execute` to the chosen command to construct an atlas in a **new** output directory. For fixed budgets, use `--mode fixed-budget --timeout 21600` and a different output directory. After construction finishes, verify each output separately, for example:

```powershell
python release_runner.py verify --run-dir ./runs/example-standalone-size --execute
```

See the [reproduction guide](code_docs/REPRODUCTION.md) for all four routes, inputs, timing, and verification limits.

## Data and reproducibility

- [470 results](results/final_records.json): five methods × 47 assets × two modes, including failures. [Summary](results/summary.json) includes matched comparisons and measurement counts.
- [138 ablation records](results/ablation_records.json): Core, + Adaptive, and Full on 22 BoxCutter and 24 Sketchfab assets with matched initial layouts.
- [Input manifest](data/asset_inventory.json) and [acquisition instructions](data/README.md): obtain benchmark models and textures separately. Small [synthetic examples](code/data/synthetic/) are included.

## Citation

```bibtex
@inproceedings{chen2027sharedatlas,
  author    = {Chen, Kan and Lee, Jeannie S. A. and Chan, Raymond},
  title     = {{SharedAtlas}: Quality-Preserving Texture-Size Reduction with Completed-Atlas Feedback},
  booktitle = {Proceedings of the 33rd International Conference on Multimedia Modeling (MMM 2027)},
  year      = {2027}
}
```

[Download BibTeX](docs/SharedAtlas.bib) · [Citation metadata](CITATION.cff)

## License

The SharedAtlas code and documentation are released under the [MIT License](LICENSE). Third-party libraries, benchmark models, and textures retain their respective licenses. See [data sources](data/upstream_sources.json).
