# Method

SharedAtlas coordinates texture sampling and atlas packing using **completed-atlas feedback**: a candidate is rasterized and packed before its stored size and reconstruction quality are evaluated. It retains the input surface parameterization and exports a standard RGB8 texture with UV coordinates.

![SharedAtlas overview](../assets/method_overview.png)

## Main method and standalone extension

| Variant | Initial layouts | Constraints and objective |
| --- | --- | --- |
| SharedAtlas, the main method | Its own candidates and optional layouts from the fast packers | Meets per-asset fast-packer quality bounds while improving fixed-budget quality or reducing texture size |
| Standalone SharedAtlas | Its own layouts, generated from raw inputs | Optimizes its own stretch, appearance, and packing objectives without fast-packer quality bounds |

The fast packers evaluated in the paper are CPU Chameleon, a CPU port of the released FastAtlas shaders, and official packing-only xatlas. Their output textures and layouts are the **reference atlases**. The main method's **quality bounds** use the lowest stretch, SAE, and FLIP and the highest occupancy across those atlases for each asset. The bounds are established before the main search.

## Two modes

- **Fixed-budget mode** keeps the prescribed atlas dimensions `W0 × H0`. The main method prioritizes occupancy, then lower worst-case stretch, RMS stretch, SAE, and FLIP. Sampling may exceed the input resolution when space permits.
- **Texture-size mode** minimizes the stored texel count `W × H`, including gutters. The main method must also meet the quality bounds and use no more texels than the asset's smallest fast-packer atlas. Texture-size sampling does not exceed input resolution; the experimental stretch caps are `L² ≤ 1.55` and `L∞ ≤ 3.0`.

A **valid** output passes geometry, orientation, overlap, atlas-boundary, and gutter checks. A **feasible** output is valid and meets the active mode's additional bounds. Four-texel gutters are preferred. The final study contains one three-texel fallback, the main method's SawSword texture-size output, with the other bounds unchanged. All figures use four-texel gutters.

## Completed-atlas search

1. Generate uniform and, in texture-size mode, adaptive per-chart sampling candidates.
2. Rasterize chart interiors and their gutter-exclusion masks. Test quarter-turn placements and packing trials; compact the masks into available gaps.
3. Refine sub-texel phase and the small global rotation and axis-scale transform. Evaluate the resulting atlas rather than using continuous chart area alone.
4. In texture-size mode, split charts along existing mesh edges and repack their pieces. These rigid quarter-turn and whole-texel moves copy stored texels and the neighboring texels used by bilinear filtering; they do not resample the split pieces.
5. Select an output using its actual UVs, dimensions, RGB8 texture, quality, and storage. Invalid or infeasible attempts remain in the result records.

Sampling changes can resample the source signal. Texel copying applies specifically to the rigid split-piece moves, not to every search operation.

## Standalone construction

For each asset, the standalone texture-size pipeline generates two own integer-packing initial layouts, with and without free rotation. It derives sampling-scale candidates, retains up to two distinct valid candidates meeting the stretch caps, fits their RGB8 texels, splits and repacks them, and selects the smallest feasible atlas. SAE and then FLIP break equal-size ties. Both datasets use fresh raw-input construction with the same algorithmic recipe.

At fixed budgets, standalone scales its own layouts to fit and ranks them by `L∞`, `L²`, SAE, FLIP, then occupancy. It bakes RGB8 textures. **RGB8 fitting is used only by texture-size Standalone SharedAtlas**, with separate fitting and evaluation samples. Its SAE and FLIP results therefore reflect both layout optimization and fitted texels; they are not a packing-only comparison.

## Evaluation and cost

The paper reports Sander RMS and worst-case stretch (`L²`, `L∞`), texel count and ratio, surface-color SAE, rendered-image FLIP, and occupancy. Lower is better except for occupancy. Appearance evaluation covers one RGB8 texture, bilinear filtering, and two fixed views without mipmaps.

Runtime covers the complete path from the raw mesh and appearance signal to the saved RGB8 atlas, including child processes. For the main method this includes constructing and evaluating the fast-packer reference atlases, establishing the quality bounds, and all intrinsic search, quality evaluation, validation, packing, and selection. Standalone includes its own initial-layout generation, and its texture-size mode also includes fitting, splitting, and repacking. Common independent final verification is outside the method clock. Peak memory combines process-tree sampling at 0.1-second intervals with executable-reported peak-memory floors.

See [results and scope](RESULTS_OVERVIEW.md) and [reproduction instructions](../code_docs/REPRODUCTION.md).
