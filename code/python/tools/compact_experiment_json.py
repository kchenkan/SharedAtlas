"""Losslessly compact generated per-candidate UV JSON files in place."""

from __future__ import annotations

import argparse
from pathlib import Path

from sharedatlas.run_sota_dataset import compact_json_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()

    root = args.root.resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)

    # Start with the smallest files.  Each successful rewrite immediately
    # releases space, so a nearly-full experiment drive can bootstrap enough
    # room for progressively larger atomic rewrites.
    paths = sorted(
        root.rglob("uv.json"),
        key=lambda path: (path.stat().st_size, str(path)),
    )
    before = 0
    after = 0
    rewritten = 0
    for index, path in enumerate(paths, start=1):
        original = path.stat().st_size
        before += original
        if compact_json_file(path):
            rewritten += 1
        compact = path.stat().st_size
        after += compact
        if index % 100 == 0 or index == len(paths):
            print(
                f"[{index}/{len(paths)}] saved "
                f"{(before - after) / (1024**3):.3f} GiB",
                flush=True,
            )

    print(
        f"compacted {rewritten}/{len(paths)} UV files: "
        f"{before / (1024**3):.3f} -> {after / (1024**3):.3f} GiB "
        f"(saved {(before - after) / (1024**3):.3f} GiB)"
    )


if __name__ == "__main__":
    main()
