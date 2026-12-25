# SharedAtlas release checks

## Recorded paper results

The [MMM 2027 tables](results/TABLES.md) cover five methods, 47 assets and two modes (470 records). The cumulative ablation uses 138 records from 22 BoxCutter and 24 Sketchfab assets. The [export manifest](results/export_manifest.json) identifies the frozen input report and manuscript snapshot used for the original data export.

The recorded tables include one three-texel gutter fallback. The public runner uses a strict four-texel check for new runs. See [reproduction details](code_docs/REPRODUCTION.md) for input requirements, measurement scope, and limits of the separate verifier.

## Public entry points

Both [conditioned](code/run_conditioned.py) and [standalone](code/run_standalone.py) commands support fixed-budget and texture-size plans. From the repository root, run:

```powershell
python -B -m unittest discover -s code/python/tests -v
python -X utf8 results/render_tables.py
```

The first command checks all four plans and rejects attempts to override the selected implementation. The second prints the published tables using only the Python standard library. These checks do not run the native algorithms or establish end-to-end reproduction of the measurements.
