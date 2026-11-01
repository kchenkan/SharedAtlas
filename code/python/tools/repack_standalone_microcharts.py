"""Create a topology-preserving exact-gutter microchart shelf candidate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sharedatlas.microchart_shelf_repack import microchart_shelf_repack_document


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-uv", type=Path, required=True)
    parser.add_argument("--output-uv", type=Path, required=True)
    parser.add_argument("--gutter", type=int, required=True)
    parser.add_argument("--maximum-dimension", type=int, default=2048)
    parser.add_argument(
        "--width-step",
        type=int,
        default=16,
        help="spacing of the deterministic container-width portfolio",
    )
    args = parser.parse_args()
    if args.width_step <= 0:
        parser.error("--width-step must be positive")
    source = json.loads(args.source_uv.read_text(encoding="utf-8"))
    widths = range(args.width_step, args.maximum_dimension + 1, args.width_step)
    result = microchart_shelf_repack_document(
        source,
        gutter_px=args.gutter,
        maximum_dimension=args.maximum_dimension,
        container_widths=widths,
    )
    args.output_uv.parent.mkdir(parents=True, exist_ok=True)
    args.output_uv.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "atlas_width": result["atlas_width"],
                "atlas_height": result["atlas_height"],
                "texture_texels": result["atlas_width"] * result["atlas_height"],
                "metadata": result["microchart_shelf_repack"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
