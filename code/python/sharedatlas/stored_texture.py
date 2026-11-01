"""Hash-bound RGB8 output textures; geometry and reference signals stay distinct."""

from __future__ import annotations

import hashlib
from io import BytesIO
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image


def geometry_sha256_from_uv(
    uv_faces: np.ndarray, width: int, height: int, face_ids: Iterable[int] | None = None,
) -> str:
    uv = np.asarray(uv_faces, dtype=np.float64)
    if uv.ndim != 3 or uv.shape[1:] != (3, 2) or not len(uv) or not np.all(np.isfinite(uv)):
        raise ValueError("stored texture geometry must contain finite triangle UVs")
    if int(width) != width or int(height) != height or min(width, height) <= 0:
        raise ValueError("stored texture geometry dimensions must be positive integers")
    ids = list(range(len(uv))) if face_ids is None else list(face_ids)
    if len(ids) != len(uv) or len(set(ids)) != len(ids) or any(int(face) != face or face < 0 for face in ids):
        raise ValueError("stored texture geometry face IDs must be unique nonnegative integers")
    uv = uv.copy()
    uv[uv == 0] = 0.0  # Canonicalize negative zero without rounding geometry.
    document = {"atlas_width": int(width), "atlas_height": int(height), "faces": [
        {"face": int(ids[index]), "uv": uv[index].tolist()}
        for index in sorted(range(len(ids)), key=lambda item: ids[item])
    ]}
    encoded = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def geometry_sha256(document: dict[str, Any]) -> str:
    entries = document["faces"]
    return geometry_sha256_from_uv(np.asarray([entry["uv"] for entry in entries]),
                                   document["atlas_width"], document["atlas_height"],
                                   [entry["face"] for entry in entries])


def load_stored_texture(
    descriptor: dict[str, Any], uv_faces: np.ndarray, width: int, height: int,
    face_ids: Iterable[int] | None = None,
) -> np.ndarray:
    if not isinstance(descriptor, dict):
        raise ValueError("stored_texture must be a descriptor object")
    path = Path(str(descriptor.get("path", "")))
    if not path.is_absolute() or not path.is_file():
        raise ValueError("stored texture path must name an existing absolute file")
    if descriptor.get("width") != width or descriptor.get("height") != height:
        raise ValueError("stored texture declared dimensions do not match UV geometry")
    if descriptor.get("geometry_sha256") != geometry_sha256_from_uv(uv_faces, width, height, face_ids):
        raise ValueError("stored texture geometry hash mismatch")
    encoded = path.read_bytes()
    if hashlib.sha256(encoded).hexdigest() != descriptor.get("sha256"):
        raise ValueError("stored texture file hash mismatch")
    # Inspect the PNG header as Pillow may transparently convert unsupported
    # encodings while loading. A stored candidate must be actual RGB8 PNG.
    if (len(encoded) < 33 or encoded[:8] != b"\x89PNG\r\n\x1a\n"
            or encoded[12:16] != b"IHDR" or encoded[24] != 8 or encoded[25] != 2):
        raise ValueError("stored texture must be an RGB8 PNG without implicit conversion")
    with Image.open(BytesIO(encoded)) as image:
        if image.format != "PNG" or image.mode != "RGB" or image.size != (width, height):
            raise ValueError("stored texture decoded encoding/dimensions mismatch")
        return np.asarray(image, dtype=np.uint8).astype(np.float64) / 255.0


def stored_texture_descriptor(path: Path, document: dict[str, Any]) -> dict[str, Any]:
    path = path.resolve()
    descriptor = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "width": int(document["atlas_width"]), "height": int(document["atlas_height"]),
                  "geometry_sha256": geometry_sha256(document)}
    entries = document["faces"]
    load_stored_texture(descriptor, np.asarray([entry["uv"] for entry in entries]),
                        descriptor["width"], descriptor["height"], [entry["face"] for entry in entries])
    return descriptor
