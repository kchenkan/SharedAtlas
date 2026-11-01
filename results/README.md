# Published results

These JSON files describe the published manuscript snapshot, including the fresh 22-asset BoxCutter texture-size Standalone study. The 25 Sketchfab Standalone results and every other method/mode remain unchanged. The ongoing/unpublished follow-up ablation is not substituted for the current Table 3.

| File | Contents |
| --- | --- |
| `final_records.json` | All 470 final model/method/mode records, with actual-output hashes, quality, storage, whole-method cost, provenance IDs, failures, and missing values |
| `table_1.json` | Fixed-budget table, full-precision means, attempted/accepted/measured counts, and presentation ranks |
| `table_2.json` | Texture-size table, including the fresh BoxCutter Standalone22 row |
| `table_3.json` | Current matched-initialization ablation: 22 BoxCutter and 24 Sketchfab assets; published quality/storage columns only |
| `ablation_records.json` | All 138 records underlying that Table 3 |
| `summary.json` | Counts, ratio-of-summed-texels claims, same-asset pairings, timing scope and historical-attempt counts |

## Snapshot

- Fixed-budget: 235 final attempts, 226 accepted outputs, 235 complete cost records; 240 original/supplemental historical attempts remain represented by their provenance/counts.
- Texture-size: 235 final attempts, 229 accepted outputs and complete output-cost records. Six xatlas failures retain unavailable costs as `null`, not zero.
- The main method has 44 accepted fixed-budget outputs and 47 accepted texture-size outputs. SawSword is the sole accepted three-texel fallback; other accepted outputs use four-texel gutters.
- Main texture-size reduction: 30.03% in total. Standalone: 31.51% on BoxCutter, 23.20% on Sketchfab, 25.76% in total. These are ratios of summed actual texels against the same per-asset smallest accepted fast-packer atlases, not averages of dataset percentages.

## Interpretation

Raw records retain their original numerical values; the paper clamps each per-asset stretch below at 1 before averaging. Occupancy and texel ratio are fractions in JSON. Runtime is elapsed seconds; memory is MiB. `valid_n` means accepted under that method/mode's applicable checks. Different-n numerical table rankings are presentation rankings, not paired-cohort evidence; pairings identify the actual common assets/cohorts.

Whole-method timing runs from raw input to actual saved RGB8 across the process tree and includes intrinsic candidate generation, decision-quality evaluation, packing, validation, and selection. The main method also includes all three fast-packer reference constructions and their quality bounds. Independent common final verification/reporting is outside the method clock. Both texture-size Standalone datasets use fresh own-layout generation and fitting; no historical BoxCutter proposal-discovery cost is attached to the new outputs.

Table 3 does not provide a matched component-cost comparison: Core/Adaptive complete-method times are unavailable and remain `null`. Available Full times must not be reinterpreted as isolated component timings. All original frozen studies remain unchanged; these exports select the already-approved final records rather than rerunning any algorithm.

All `repo:` values are sanitized provenance IDs, not promises that the corresponding raw data, generated atlases, native binaries, or private archived logs are bundled. Third-party benchmark acquisition/rights information is in `../data/README.md`. No source-code or third-party asset license is created by these data exports.
