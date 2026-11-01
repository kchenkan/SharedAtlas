# Results overview

This release follows the current manuscript and the frozen `paper-table2-fresh-box-standalone-20261101-v1` result ledger. It includes **22 BoxCutter assets and 25 Sketchfab assets**, five methods, and two modes: 470 final method–asset–mode records. The current Table 3 is the historical matched-initialization ablation described below; an ongoing follow-up ablation is not included.

## Texture-size reduction

Reductions compare the sum of each variant's final texel counts with the sum of each asset's smallest fast-packer atlas. They are not differences between means over different asset cohorts.

| Dataset | Assets | SharedAtlas | Standalone SharedAtlas |
| --- | ---: | ---: | ---: |
| BoxCutter | 22 | 36.54% fewer texels | 31.51% fewer texels |
| Sketchfab | 25 | 27.13% fewer texels | 23.20% fewer texels |
| Combined | 47 | 30.03% fewer texels | 25.76% fewer texels |

On the 19 Sketchfab assets with valid xatlas texture-size outputs, standalone uses 6.74% fewer texels in total, with 15 smaller atlases and four larger atlases. The comparison uses those same 19 assets on both sides.

![Curated texture-size comparisons](../assets/nonidentical_method_comparison.png)

The ten examples in this figure are curated comparisons, not a random statistical sample. Aggregate results use the complete reported cohorts.

## Main and standalone costs

These means use each row's feasible-output cohort. Runtime and peak memory cover the same complete raw-input-to-saved-RGB8 construction scope for both variants; see [the method and measurement protocol](METHOD.md).

| Mode | Dataset | Variant | Feasible / attempted | Mean texels | Runtime (s) | Peak MiB |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Fixed budget | BoxCutter | SharedAtlas | 22 / 22 | 1,048,576 | 226.34 | 310.55 |
| Fixed budget | BoxCutter | Standalone | 22 / 22 | 1,048,576 | 30.35 | 295.71 |
| Fixed budget | Sketchfab | SharedAtlas | 22 / 25 | 1,513,286 | 509.26 | 531.59 |
| Fixed budget | Sketchfab | Standalone | 25 / 25 | 1,457,521 | 58.04 | 509.16 |
| Texture size | BoxCutter | SharedAtlas | 22 / 22 | 235,458 | 215.61 | 264.71 |
| Texture size | BoxCutter | Standalone | 22 / 22 | 254,098 | 103.00 | 411.91 |
| Texture size | Sketchfab | SharedAtlas | 25 / 25 | 533,532 | 848.03 | 456.10 |
| Texture size | Sketchfab | Standalone | 25 / 25 | 562,274 | 2,639.26 | 746.21 |

The fixed budget is prescribed per asset: BoxCutter uses `1024 × 1024`; Sketchfab uses a square whose side is the larger source-texture dimension. Different accepted subsets therefore have different means of the same per-asset budgets.

All 235 final fixed-budget records have complete whole-method measurements. Including all 25 Sketchfab attempts, the main method averages 463.96 s / 513.39 MiB rather than the feasible-output mean shown above. Fixed-budget xatlas averages 173.61 s / 336.37 MiB over all 25 attempts, versus 219.67 s / 395.63 MiB over its 19 valid outputs. Texture-size xatlas has 41 complete output-cost records and six unavailable failure-cost records; missing measurements are not zeros.

## Quality and trade-offs

On the 19 common fixed-budget Sketchfab assets, the main method improves xatlas's mean occupancy from 56.88% to 62.05%, `L²` from 1.0489 to 1.0212, SAE from 5.1417 to 4.7412, and FLIP from 0.005867 to 0.005302.

On all 22 fixed-budget BoxCutter assets, it improves xatlas's mean SAE from 0.5258 to 0.4893, FLIP from 0.001470 to 0.001446, and occupancy from 36.17% to 37.73%. Standalone achieves the lowest mean stretch and FLIP and the highest mean occupancy on this cohort, but the main method has lower SAE.

In texture-size mode, the main method has smaller mean atlases and higher mean occupancy on both datasets. Standalone has lower mean SAE and FLIP, including the contribution of its RGB8 fitting. Standalone is faster on BoxCutter; the main method is faster on Sketchfab. These are pipeline-level trade-offs, not isolated evidence about one operation.

## Outcomes and retained failures

Across the five methods, fixed-budget results contain 226 accepted outputs out of 235 final records; texture-size results contain 229 out of 235. The main method has 44 feasible fixed-budget and 47 feasible texture-size outputs. Standalone has all 47 in each mode. Chameleon and FastAtlas each have all 47 valid outputs; xatlas has 41 per mode.

- The main method's fixed-budget Majora Mask, Mimikyu, and Sword-test runs fail the conditioning prerequisite because their internal reference UVs have flips or overlaps. Their own selected layouts are geometrically valid, but the quality bounds cannot be established from valid references.
- xatlas retains six failures per mode. Fixed-budget failures involve multi-atlas or geometry checks; texture-size failures involve raster validation.
- SawSword, distinct from Sword-test, is the single accepted three-texel gutter fallback in texture-size mode. The existing-output acceptance did not create a new method runtime.

Every final record binds its output UVs, dimensions, RGB8 pixels, quality, storage, and corresponding complete construction cost. A repaired output uses its own measured cost. The original attempts, supplements, failures, and unavailable measurements remain in provenance rather than being silently replaced or combined into synthetic timings.

## Current Table 3 scope

The published ablation is a cumulative texture-size comparison on **22 BoxCutter and 24 Sketchfab assets with matched historical initial layouts**:

- **Core:** uniform sampling, quality-based selection among eight packing trials, and silhouette compaction.
- **+ Adaptive:** per-chart sampling scales added to Core.
- **Full:** the fast-packer quality bounds, phase and global-transform refinement, and splitting added together.

Core and Adaptive use the stretch caps rather than the Full method's complete fast-packer quality bounds. Jar-with-dragon lacks the required matched historical initial-layout linkage for this ablation; it remains valid and included in the current 25-asset texture-size benchmark. The table compares quality and storage, not uniformly measured stage costs. It is not a leave-one-component-out experiment and does not isolate splitting or completed-atlas feedback from search effort.

See the [complete result tables and per-asset records](../results/) and [reproduction instructions](../code_docs/REPRODUCTION.md).
