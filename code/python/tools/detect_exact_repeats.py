"""Detect certified proper-rigid repeated components in triangulated OBJ files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sharedatlas.exact_repeat_detection import detect_exact_repeats
from sharedatlas.render_textured_model import load_obj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path)
    parser.add_argument("--relative-tolerance", type=float, default=1e-5)
    parser.add_argument(
        "--permission",
        choices=("must_share", "may_share", "must_be_unique"),
        default="may_share",
    )
    args = parser.parse_args()

    vertices, faces = load_obj(args.mesh.resolve())
    manifest, diagnostics = detect_exact_repeats(
        vertices,
        faces,
        relative_tolerance=args.relative_tolerance,
        permission=args.permission,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if args.diagnostics is not None:
        args.diagnostics.parent.mkdir(parents=True, exist_ok=True)
        args.diagnostics.write_text(
            json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
