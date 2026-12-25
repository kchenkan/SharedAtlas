# SharedAtlas results · MMM 2027

[Paper citation](../docs/CITATION.md) · [Per-asset records](final_records.json) · [Matched comparisons](../docs/RESULTS_OVERVIEW.md) · [Summary](summary.json)

Each row averages the **n** outputs meeting the applicable checks. Higher occupancy is better; lower is better for the other metrics. The texel ratio compares stored texels with source texels. L² and L∞ are RMS and worst-case stretch; SAE and FLIP measure surface color and rendered-image error.

**Bold** and <ins>underline</ins> mark the two best numerical tiers within each dataset, including ties. Fixed allocations are unranked. When n differs, use the matched comparisons for claims about the same assets. Times and peak memory cover construction from raw input to saved RGB8.

## Table 1. Fixed budget

[Full precision and ranks](table_1.json)

### BoxCutter

| Method | n | L² | L∞ | Texel ratio | Mean texels | SAE | FLIP | Occupancy | Time (s) | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chameleon | 22 | 1.0449 | 1.0449 | 100.00% | 1,048,576 | 0.5414 | 0.001508 | 33.75% | **1.71** | <ins>199.46</ins> |
| FastAtlas | 22 | 1.0511 | 1.0511 | 100.00% | 1,048,576 | 0.5439 | 0.001515 | 33.88% | <ins>1.94</ins> | **199.23** |
| xatlas | 22 | 1.0332 | 1.0752 | 100.00% | 1,048,576 | <ins>0.5258</ins> | 0.001470 | 36.17% | 18.39 | 202.85 |
| SharedAtlas | 22 | <ins>1.0214</ins> | <ins>1.0220</ins> | 100.00% | 1,048,576 | **0.4893** | <ins>0.001446</ins> | <ins>37.73%</ins> | 226.34 | 310.55 |
| Standalone SharedAtlas | 22 | **1.0063** | **1.0063** | 100.00% | 1,048,576 | 0.5267 | **0.001422** | **39.22%** | 30.35 | 295.71 |

### Sketchfab

| Method | n | L² | L∞ | Texel ratio | Mean texels | SAE | FLIP | Occupancy | Time (s) | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chameleon | 25 | 1.1616 | 1.1616 | 108.00% | 1,457,521 | 6.0064 | 0.006128 | 43.85% | **3.42** | <ins>327.32</ins> |
| FastAtlas | 25 | 1.2106 | 1.2106 | 108.00% | 1,457,521 | 6.4381 | 0.006528 | 40.14% | <ins>3.93</ins> | **312.60** |
| xatlas | 19 | 1.0489 | 1.0550 | 110.53% | 1,586,661 | 5.1417 | 0.005867 | 56.88% | 219.67 | 395.63 |
| SharedAtlas | 22 | <ins>1.0251</ins> | <ins>1.0263</ins> | 109.09% | 1,513,286 | <ins>4.7732</ins> | <ins>0.005204</ins> | **62.37%** | 509.26 | 531.59 |
| Standalone SharedAtlas | 25 | **1.0188** | **1.0188** | 108.00% | 1,457,521 | **4.6876** | **0.004922** | <ins>61.84%</ins> | 58.04 | 509.16 |

## Table 2. Texture size

[Full precision and ranks](table_2.json)

### BoxCutter

| Method | n | L² | L∞ | Texel ratio | Mean texels | SAE | FLIP | Occupancy | Time (s) | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chameleon | 22 | 1.5238 | 1.5238 | 40.49% | 424,611 | 1.2536 | 0.002815 | 39.07% | **1.60** | <ins>120.59</ins> |
| FastAtlas | 22 | 1.5238 | 1.5238 | 40.49% | 424,611 | 1.2536 | 0.002815 | 39.07% | <ins>1.91</ins> | 120.65 |
| xatlas | 22 | 1.5219 | 1.5385 | 35.38% | 371,019 | 1.2545 | 0.002811 | 42.86% | 6.78 | **116.49** |
| SharedAtlas | 22 | <ins>1.5212</ins> | <ins>1.5228</ins> | **22.46%** | **235,458** | <ins>1.1044</ins> | <ins>0.002787</ins> | **65.79%** | 215.61 | 264.71 |
| Standalone SharedAtlas | 22 | **1.4734** | **1.4734** | <ins>24.23%</ins> | <ins>254,098</ins> | **0.3634** | **0.000987** | <ins>65.05%</ins> | 103.00 | 411.91 |

### Sketchfab

| Method | n | L² | L∞ | Texel ratio | Mean texels | SAE | FLIP | Occupancy | Time (s) | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chameleon | 25 | 1.5224 | 1.5224 | 86.23% | 1,033,358 | 8.8287 | 0.008704 | 34.83% | **5.02** | <ins>235.86</ins> |
| FastAtlas | 25 | 1.5128 | 1.5128 | 84.48% | 1,017,630 | 8.9056 | 0.008621 | 35.50% | <ins>6.76</ins> | 236.33 |
| xatlas | 19 | 1.5256 | 1.5396 | 48.42% | 655,343 | 8.5601 | 0.009119 | 56.89% | 109.90 | **220.02** |
| SharedAtlas | 25 | <ins>1.4907</ins> | <ins>1.4925</ins> | **40.88%** | **533,532** | <ins>8.4256</ins> | <ins>0.008281</ins> | **66.93%** | 848.03 | 456.10 |
| Standalone SharedAtlas | 25 | **1.4887** | **1.4887** | <ins>41.62%</ins> | <ins>562,274</ins> | **4.8386** | **0.004679** | <ins>65.38%</ins> | 2,639.26 | 746.21 |

## Table 3. Texture-size ablation

Core uses uniform sampling, eight packing trials, and silhouette compaction. + Adaptive adds per-chart scales. Full adds reference quality bounds, phase and global-transform refinement, and splitting. These stages use matched initial layouts on 22 BoxCutter and 24 Sketchfab assets.

[Full precision and ranks](table_3.json)

### BoxCutter

| Method | n | L² | L∞ | Texel ratio | Mean texels | SAE | FLIP | Occupancy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Core (uniform scale) | 22 | <ins>1.5230</ins> | <ins>1.5386</ins> | 34.94% | 366,422 | 1.2359 | <ins>0.002813</ins> | 43.46% |
| + Adaptive | 22 | 1.5277 | 1.5696 | <ins>34.17%</ins> | <ins>358,349</ins> | <ins>1.1921</ins> | 0.002828 | <ins>44.20%</ins> |
| Full SharedAtlas | 22 | **1.5212** | **1.5228** | **22.46%** | **235,458** | **1.1044** | **0.002787** | **65.79%** |

### Sketchfab

| Method | n | L² | L∞ | Texel ratio | Mean texels | SAE | FLIP | Occupancy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Core (uniform scale) | 24 | <ins>1.5233</ins> | <ins>1.5238</ins> | 43.34% | 525,916 | <ins>8.9256</ins> | <ins>0.008679</ins> | 60.99% |
| + Adaptive | 24 | 1.5445 | 1.7317 | <ins>41.47%</ins> | <ins>503,927</ins> | 10.0184 | 0.009065 | <ins>62.99%</ins> |
| Full SharedAtlas | 24 | **1.4909** | **1.4926** | **41.11%** | **494,002** | **8.5550** | **0.008236** | **66.69%** |

Recreate this page from the repository root with `python results/render_tables.py`.
