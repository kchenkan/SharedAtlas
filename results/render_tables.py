"""Print the three paper tables from the public JSON exports; no native build needed."""
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASETS = {"boxcutter67": "BoxCutter", "sketchfab64": "Sketchfab"}
TITLES = {
    1: "Fixed budget",
    2: "Texture size",
    3: "Texture-size ablation",
}
METRICS = {
    "l2_stretch": ("L²", 4),
    "linf_stretch": ("L∞", 4),
    "texture_texel_ratio": ("Texel ratio", 2),
    "texture_texels": ("Mean texels", 0),
    "sae_rgb255": ("SAE", 4),
    "flip_mean": ("FLIP", 6),
    "occupancy": ("Occupancy", 2),
    "runtime_seconds": ("Time (s)", 2),
    "peak_memory_mib": ("Peak MiB", 2),
}


def cell(row, key, ranks):
    value = row[key]
    if value is None:
        return "—"
    percent = key in {"texture_texel_ratio", "occupancy"}
    places = METRICS[key][1]
    scaled = Decimal(str(value)) * (100 if percent else 1)
    rounded = scaled.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    label = f"{rounded:,.{places}f}" + ("%" if percent else "")
    if row["method"] in ranks.get("best_bold", []):
        return f"**{label}**"
    if row["method"] in ranks.get("second_underline", []):
        return f"<ins>{label}</ins>"
    return label


def lines():
    yield "# SharedAtlas results · MMM 2027"
    yield ""
    yield ("[Paper citation](../docs/CITATION.md) · [Per-asset records](final_records.json) · "
           "[Matched comparisons](../docs/RESULTS_OVERVIEW.md) · [Summary](summary.json)")
    yield ""
    yield ("Each row averages the **n** outputs meeting the applicable checks. Higher occupancy "
           "is better; lower is better for the other metrics. The texel ratio compares stored "
           "texels with source texels. L² and L∞ are RMS and worst-case stretch; SAE and FLIP "
           "measure surface color and rendered-image error.")
    yield ""
    yield ("**Bold** and <ins>underline</ins> mark the two best numerical tiers within each "
           "dataset, including ties. Fixed allocations are unranked. When n differs, use the "
           "matched comparisons for claims about the same assets. Times and peak memory "
           "cover construction from raw input to saved RGB8.")
    for number, title in TITLES.items():
        path = HERE / f"table_{number}.json"
        table = json.loads(path.read_text(encoding="utf-8"))
        keys = table["published_columns" if number == 3 else "columns"]
        yield ""
        yield f"## Table {number}. {title}"
        yield ""
        if number == 3:
            yield ("Core uses uniform sampling, eight packing trials, and silhouette compaction. "
                   "+ Adaptive adds per-chart scales. Full adds reference quality bounds, "
                   "phase and global-transform refinement, and splitting. These stages use "
                   "matched initial layouts on 22 BoxCutter and 24 Sketchfab assets.")
            yield ""
        yield f"[Full precision and ranks]({path.name})"
        for dataset, name in DATASETS.items():
            group = table["groups"][dataset]
            ranks = group["published_numeric_rankings"]
            yield ""
            yield f"### {name}"
            yield ""
            yield "| Method | n | " + " | ".join(METRICS[k][0] for k in keys) + " |"
            yield "| --- |" + " ---: |" * (1 + len(keys))
            for row in group["rows"]:
                method = table["method_display_names"][row["method"]]
                values = [cell(row, k, ranks.get(k, {})) for k in keys]
                yield f"| {method} | {row['valid_n']} | " + " | ".join(values) + " |"
    yield ""
    yield "Recreate this page from the repository root with `python results/render_tables.py`."


if __name__ == "__main__":
    print("\n".join(lines()))
