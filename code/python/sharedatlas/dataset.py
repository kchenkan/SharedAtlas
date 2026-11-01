"""Dataset manifest loading for reproducible SharedAtlas experiments."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AssetSpec:
    asset_id: str
    mesh: Path
    repeat_manifest: Path | None = None
    partuv_mesh: Path | None = None
    partuv_repeat_manifest: Path | None = None
    repeat_bin: str = "unknown"
    tags: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    source_path: Path
    assets: tuple[AssetSpec, ...]


def _optional_path(value: Any, root: Path, field_name: str) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name} must be a non-empty path string")
    path = (root / value).resolve()
    if not path.is_file():
        raise ValueError(f"{field_name} does not exist: {path}")
    return path


def load_dataset(path: str | Path) -> DatasetSpec:
    source = Path(path).resolve()
    with source.open("r", encoding="utf-8") as stream:
        document = json.load(stream)
    if not isinstance(document, dict) or document.get("version") != 1:
        raise ValueError("Dataset manifest must be an object with version 1")
    dataset_id = document.get("dataset_id")
    if not isinstance(dataset_id, str) or not dataset_id:
        raise ValueError("dataset_id must be a non-empty string")
    raw_assets = document.get("assets")
    if not isinstance(raw_assets, list) or not raw_assets:
        raise ValueError("assets must be a non-empty array")

    root_value = document.get("root", ".")
    if not isinstance(root_value, str):
        raise ValueError("root must be a path string")
    root = (source.parent / root_value).resolve()
    assets: list[AssetSpec] = []
    identifiers: set[str] = set()
    for index, raw in enumerate(raw_assets):
        if not isinstance(raw, dict):
            raise ValueError(f"assets[{index}] must be an object")
        asset_id = raw.get("id")
        if not isinstance(asset_id, str) or not asset_id:
            raise ValueError(f"assets[{index}].id must be a non-empty string")
        if asset_id in identifiers:
            raise ValueError(f"Duplicate asset id: {asset_id}")
        identifiers.add(asset_id)
        mesh = _optional_path(raw.get("mesh"), root, f"assets[{index}].mesh")
        if mesh is None:
            raise ValueError(f"assets[{index}].mesh is required")
        repeat_bin = raw.get("repeat_bin", "unknown")
        if repeat_bin not in {"low", "medium", "high", "unknown"}:
            raise ValueError(
                f"assets[{index}].repeat_bin must be low, medium, high, or unknown"
            )
        tags = raw.get("tags", [])
        if not isinstance(tags, list) or not all(
            isinstance(value, str) for value in tags
        ):
            raise ValueError(f"assets[{index}].tags must be an array of strings")
        assets.append(
            AssetSpec(
                asset_id=asset_id,
                mesh=mesh,
                repeat_manifest=_optional_path(
                    raw.get("repeat_manifest"),
                    root,
                    f"assets[{index}].repeat_manifest",
                ),
                partuv_mesh=_optional_path(
                    raw.get("partuv_mesh"), root, f"assets[{index}].partuv_mesh"
                ),
                partuv_repeat_manifest=_optional_path(
                    raw.get("partuv_repeat_manifest"),
                    root,
                    f"assets[{index}].partuv_repeat_manifest",
                ),
                repeat_bin=repeat_bin,
                tags=tuple(tags),
            )
        )
    return DatasetSpec(dataset_id, source, tuple(assets))
