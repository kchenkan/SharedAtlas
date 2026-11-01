"""Prepare the exact 64 textured models from Knodt--Gao's supplement.

The source meshes retain their face-corner UVs. Polygonal faces are split by a
deterministic fan. Two non-square source images are embedded in the bottom-left
of a square virtual texture and their UVs are scaled accordingly; storage
metrics still use the original image's exact pixel count.
"""

from __future__ import annotations

import argparse
from io import BytesIO
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
from zipfile import ZipFile

from PIL import Image


EXPECTED_ARCHIVE_SHA256 = (
    "7223737f04a5d2c1e81ba54de38297feb41cac17d5420968a979452a3553cb61"
)
EXPECTED_MODEL_COUNT = 64
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tga", ".bmp", ".tif", ".tiff"}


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


def extract_if_needed(archive: Path, raw_root: Path) -> None:
    dataset_root = raw_root / "sketchfab_dataset"
    if dataset_root.is_dir():
        return
    raw_root.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as source:
        for member in source.infolist():
            target = safe_target(raw_root.resolve(), member.filename)
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if target.stat().st_size != member.file_size:
                    raise FileExistsError(
                        f"Partial extraction differs from archive member: {target}"
                    )
                continue
            with source.open(member) as input_stream, target.open("wb") as output_stream:
                shutil.copyfileobj(input_stream, output_stream, 1024 * 1024)


def resolve_diffuse_texture(asset_root: Path) -> Path:
    candidates: dict[Path, Path] = {}
    for material in asset_root.glob("*.mtl"):
        for raw_line in material.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            fields = raw_line.strip().split(maxsplit=1)
            if len(fields) != 2 or fields[0].lower() != "map_kd":
                continue
            candidate = (material.parent / fields[1].strip()).resolve()
            if not candidate.is_file():
                raise FileNotFoundError(
                    f"Diffuse texture referenced by {material} is missing: {candidate}"
                )
            candidates[candidate] = candidate
    if not candidates:
        images = sorted(
            path.resolve()
            for path in asset_root.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if len(images) == 1:
            candidates[images[0]] = images[0]
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one effective diffuse image in {asset_root}, found "
            f"{len(candidates)}: {sorted(str(path) for path in candidates)}"
        )
    return next(iter(candidates))


def write_checked(path: Path, data: bytes, force: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        if path.read_bytes() != data:
            raise FileExistsError(
                f"Prepared artifact differs; inspect it or pass --force: {path}"
            )
        return
    path.write_bytes(data)


def triangulate_and_scale_uv(
    source: Path,
    target: Path,
    scale_u: float,
    scale_v: float,
    force: bool,
) -> tuple[int, int, int, int]:
    output: list[str] = []
    vertex_count = 0
    uv_count = 0
    polygon_count = 0
    triangle_count = 0
    for raw_line in source.read_text(
        encoding="utf-8", errors="strict"
    ).splitlines():
        stripped = raw_line.strip()
        fields = stripped.split()
        if fields and fields[0] == "v":
            vertex_count += 1
        if fields and fields[0] == "vt":
            if len(fields) < 3:
                raise ValueError(f"Malformed texture coordinate in {source}")
            uv_count += 1
            if scale_u != 1.0 or scale_v != 1.0:
                u = float(fields[1]) * scale_u
                v = float(fields[2]) * scale_v
                tail = " " + " ".join(fields[3:]) if len(fields) > 3 else ""
                output.append(f"vt {u:.17g} {v:.17g}{tail}")
            else:
                output.append(raw_line)
            continue
        if fields and fields[0] == "f":
            content, marker, comment = raw_line.partition("#")
            corners = content.split()[1:]
            if len(corners) < 3:
                raise ValueError(f"OBJ face has fewer than three corners in {source}")
            if any(len(corner.split("/")) < 2 or not corner.split("/")[1] for corner in corners):
                raise ValueError(f"OBJ face is missing a UV index in {source}")
            polygon_count += 1
            for index in range(1, len(corners) - 1):
                suffix = f" #{comment}" if marker and index == 1 else ""
                output.append(
                    f"f {corners[0]} {corners[index]} {corners[index + 1]}{suffix}"
                )
                triangle_count += 1
            continue
        output.append(raw_line)
    if vertex_count <= 0 or uv_count <= 0 or triangle_count <= 0:
        raise ValueError(f"Incomplete OBJ input: {source}")
    write_checked(target, ("\n".join(output) + "\n").encode("utf-8"), force)
    return vertex_count, uv_count, polygon_count, triangle_count


def prepare_texture(
    source: Path, target_root: Path, force: bool
) -> tuple[Path, int, int, int, float, float, bool]:
    with Image.open(source) as opened:
        width, height = opened.size
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid diffuse image dimensions: {source}")
        dimension = max(width, height)
        if width == height:
            target = target_root / f"source_albedo{source.suffix.lower()}"
            data = source.read_bytes()
            virtualized = False
        else:
            image = opened.convert("RGB")
            virtual = Image.new("RGB", (dimension, dimension), (0, 0, 0))
            virtual.paste(image, (0, dimension - height))
            stream = BytesIO()
            virtual.save(stream, format="PNG", compress_level=9, optimize=False)
            target = target_root / "source_albedo.png"
            data = stream.getvalue()
            virtualized = True
    write_checked(target, data, force)
    denominator = max(dimension - 1, 1)
    scale_u = (width - 1) / denominator
    scale_v = (height - 1) / denominator
    return target, width, height, dimension, scale_u, scale_v, virtualized


def connected_components(path: Path, vertex_count: int) -> int:
    parent = list(range(vertex_count))

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    used: set[int] = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        fields = raw_line.split()
        if not fields or fields[0] != "f":
            continue
        indices: list[int] = []
        for corner in fields[1:]:
            index = int(corner.split("/")[0])
            index = index - 1 if index > 0 else vertex_count + index
            if index < 0 or index >= vertex_count:
                raise ValueError(f"Position index is out of range in {path}")
            indices.append(index)
            used.add(index)
        union(indices[0], indices[1])
        union(indices[0], indices[2])
    return len({find(index) for index in used})


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    dataset_home = repository / "data" / "external" / "knodt_gao_sketchfab64"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--archive",
        type=Path,
        default=dataset_home / "tog-24-0100-File003.zip",
    )
    parser.add_argument("--raw-root", type=Path, default=dataset_home / "official_raw")
    parser.add_argument("--output", type=Path, default=dataset_home / "prepared")
    parser.add_argument(
        "--config",
        type=Path,
        default=repository / "configs" / "sketchfab64.json",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    archive = args.archive.resolve()
    raw_root = args.raw_root.resolve()
    output = args.output.resolve()
    config_path = args.config.resolve()
    if not archive.is_file():
        raise FileNotFoundError(archive)
    actual_hash = sha256(archive)
    if actual_hash.lower() != EXPECTED_ARCHIVE_SHA256:
        raise ValueError(
            f"Sketchfab-64 archive hash mismatch: expected {EXPECTED_ARCHIVE_SHA256}, "
            f"got {actual_hash}"
        )
    extract_if_needed(archive, raw_root)
    dataset_root = raw_root / "sketchfab_dataset"
    source_assets = sorted(path for path in dataset_root.iterdir() if path.is_dir())
    if len(source_assets) != EXPECTED_MODEL_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_MODEL_COUNT} model directories, found {len(source_assets)}"
        )

    assets = []
    triangulated_inputs = 0
    virtualized_textures = 0
    for source_asset in source_assets:
        identifier = source_asset.name
        objects = sorted(source_asset.glob("*.obj"))
        if len(objects) != 1:
            raise ValueError(f"Expected one OBJ in {source_asset}, found {len(objects)}")
        source_obj = objects[0]
        source_texture = resolve_diffuse_texture(source_asset)
        target_root = output / identifier
        (
            prepared_texture,
            texture_width,
            texture_height,
            input_resolution,
            scale_u,
            scale_v,
            virtualized,
        ) = prepare_texture(source_texture, target_root, args.force)
        target_obj = target_root / "input.obj"
        vertices, uv_count, polygons, triangles = triangulate_and_scale_uv(
            source_obj, target_obj, scale_u, scale_v, args.force
        )
        components = connected_components(target_obj, vertices)
        if triangles > polygons:
            triangulated_inputs += 1
        if virtualized:
            virtualized_textures += 1
        metadata = {
            "source_obj": str(source_obj),
            "source_obj_sha256": sha256(source_obj),
            "prepared_obj_sha256": sha256(target_obj),
            "source_texture": str(source_texture),
            "source_texture_sha256": sha256(source_texture),
            "prepared_texture_sha256": sha256(prepared_texture),
            "vertices": vertices,
            "texture_coordinates": uv_count,
            "source_polygon_faces": polygons,
            "faces": triangles,
            "connected_components": components,
            "triangulated": True,
            "has_complete_uvs": True,
            "source_texture_width": texture_width,
            "source_texture_height": texture_height,
            "input_texture_texels": texture_width * texture_height,
            "virtual_texture_dimension": input_resolution,
            "virtualized_non_square_texture": virtualized,
            "uv_scale": [scale_u, scale_v],
        }
        metadata_path = target_root / "metadata.json"
        write_checked(
            metadata_path,
            (json.dumps(metadata, indent=2) + "\n").encode("utf-8"),
            args.force,
        )
        assets.append(
            {
                "id": identifier,
                "label": identifier.replace("_", " "),
                "mesh": target_obj.relative_to(output).as_posix(),
                "metadata": metadata_path.relative_to(output).as_posix(),
                "source_texture": prepared_texture.relative_to(output).as_posix(),
                "input_resolution": input_resolution,
                "input_texture_texels": texture_width * texture_height,
            }
        )

    config = {
        "id": "knodt_gao_sketchfab64_official",
        "name": "Knodt--Gao Sketchfab-64 official textured corpus",
        "selection": "All 64 models in ACM TOG supplement File003",
        "input_mode": "source-uv",
        "quality_signal": "source diffuse albedo sampled through original UVs",
        "source_archive": str(archive),
        "source_archive_sha256": actual_hash,
        "source_classification": "exact public supplement; deterministic triangulation only",
        "normalization": {
            "polygon_triangulation": "deterministic fan preserving OBJ corner tokens",
            "non_square_texture_policy": (
                "bottom-left square embedding with pixel-aligned UV scaling; "
                "storage denominator remains original width times height"
            ),
            "triangulated_input_count": triangulated_inputs,
            "virtualized_texture_count": virtualized_textures,
        },
        "assets": assets,
    }
    config_path.parent.mkdir(parents=True, exist_ok=True)
    write_checked(
        config_path,
        (json.dumps(config, indent=2) + "\n").encode("utf-8"),
        args.force,
    )
    print(f"prepared {len(assets)} textured inputs under {output}")
    print(f"triangulated {triangulated_inputs} polygonal inputs")
    print(f"virtualized {virtualized_textures} non-square textures")
    print(f"wrote {config_path}")


if __name__ == "__main__":
    main()
