"""Prepare the exact 67 source-UV inputs from the official BoxCutter archive."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from zipfile import ZipFile


EXPECTED_ARCHIVE_SHA256 = (
    "8c355c24f2df66d9b048e80af4e6e49ef4da70a5927ba9e6a5cd6a712e8b4a07"
)
EXPECTED_INPUT_COUNT = 67


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_target(root: Path, archive_name: str) -> Path:
    parts = PurePosixPath(archive_name).parts
    if not parts or any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"Unsafe archive member: {archive_name}")
    target = root.joinpath(*parts).resolve()
    try:
        target.relative_to(root)
    except ValueError as error:
        raise ValueError(f"Archive member escapes output root: {archive_name}") from error
    return target


def asset_id(archive_name: str) -> str:
    parent = PurePosixPath(archive_name).parent
    return re.sub(r"[^a-z0-9]+", "_", "_".join(parent.parts).lower()).strip("_")


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--archive",
        type=Path,
        default=repository / "data" / "external" / "boxcutter" / "BoxCutter_Results.zip",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repository / "data" / "external" / "boxcutter" / "prepared",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=repository / "configs" / "boxcutter67.json",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    archive = args.archive.resolve()
    output = args.output.resolve()
    config_path = args.config.resolve()
    if not archive.is_file():
        raise FileNotFoundError(archive)
    actual_hash = sha256(archive)
    if actual_hash != EXPECTED_ARCHIVE_SHA256:
        raise ValueError(
            f"BoxCutter archive hash mismatch: expected {EXPECTED_ARCHIVE_SHA256}, "
            f"got {actual_hash}"
        )
    output.mkdir(parents=True, exist_ok=True)

    assets = []
    with ZipFile(archive) as source:
        members = sorted(
            (
                member
                for member in source.infolist()
                if member.filename.endswith("/input.obj") and not member.is_dir()
            ),
            key=lambda member: member.filename.lower(),
        )
        if len(members) != EXPECTED_INPUT_COUNT:
            raise ValueError(
                f"Expected {EXPECTED_INPUT_COUNT} BoxCutter inputs, found {len(members)}"
            )
        identifiers: set[str] = set()
        for member in members:
            identifier = asset_id(member.filename)
            if identifier in identifiers:
                raise ValueError(f"Duplicate generated asset id: {identifier}")
            identifiers.add(identifier)
            target = safe_target(output, member.filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and not args.force:
                if target.stat().st_size != member.file_size:
                    raise FileExistsError(
                        f"Existing prepared file differs in size; inspect it or pass --force: {target}"
                    )
            else:
                with source.open(member) as input_stream, target.open("wb") as output_stream:
                    shutil.copyfileobj(input_stream, output_stream, 1024 * 1024)
            relative = target.relative_to(output).as_posix()
            parent = PurePosixPath(member.filename).parent
            source_method, model = parent.parts
            assets.append(
                {
                    "id": identifier,
                    "label": f"{source_method}/{model}",
                    "mesh": relative,
                    "source_parameterization": source_method,
                    "source_model": model,
                    "input_resolution": 1024,
                }
            )

    config = {
        "id": "boxcutter_2018_official_67",
        "name": "BoxCutter-67 official source-UV corpus",
        "selection": "All 67 input.obj atlas/panel instances in the official results archive",
        "input_mode": "source-uv",
        "quality_signal": "continuous diagnostic RGB; BoxCutter inputs do not contain production textures",
        "source_archive": str(archive),
        "source_archive_sha256": actual_hash,
        "source_classification": "exact public BoxCutter inputs; same-input packing re-evaluation",
        "assets": assets,
    }
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"prepared {len(assets)} inputs under {output}")
    print(f"wrote {config_path}")


if __name__ == "__main__":
    main()
