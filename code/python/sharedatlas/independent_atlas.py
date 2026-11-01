"""Selection rules for the explicit no-own-anchor-quality protocol.

Quality is measured, not guaranteed by this protocol. External baseline
values are neither accepted as arguments nor used to select an output.
"""

from __future__ import annotations

import math
from typing import Any


SELECTION_RULE = ["texture_texels", "sae_rgb255", "flip_mean", "id"]


def admission_errors(record: dict[str, Any], *, maximum_l2: float = 1.55,
                     maximum_linf: float = 3., tolerance: float = 5e-5) -> list[str]:
    errors = []
    if record.get("geometry_valid") is not True:
        errors.append("geometry_not_certified")
    for key in ("l2_stretch", "linf_stretch", "sae_rgb255", "flip_mean", "occupancy"):
        value = record.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            errors.append(f"nonfinite_or_missing_{key}")
    if errors:
        return errors
    if record["l2_stretch"] > maximum_l2 + tolerance:
        errors.append("l2_limit")
    if record["linf_stretch"] > maximum_linf + tolerance:
        errors.append("linf_limit")
    if record["sae_rgb255"] < 0 or not 0 <= record["flip_mean"] <= 1:
        errors.append("invalid_quality_measurement")
    if not 0 <= record["occupancy"] <= 1:
        errors.append("invalid_occupancy")
    w, h, texels = (record.get(k) for k in ("atlas_width", "atlas_height", "texture_texels"))
    if (not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (w, h, texels))
            or w*h != texels):
        errors.append("invalid_dimensions_or_texels")
    return errors


def selection_key(record: dict[str, Any]) -> tuple:
    return tuple(record[k] for k in SELECTION_RULE)


def select_output(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in records if r.get("status") == "ok" and not admission_errors(r)]
    if not valid:
        raise ValueError("No independently valid, fully measured output")
    return min(valid, key=selection_key)


def pareto_ids(records: list[dict[str, Any]]) -> list[str]:
    valid = [r for r in records if r.get("status") == "ok" and not admission_errors(r)]
    keys = ("texture_texels", "l2_stretch", "linf_stretch", "sae_rgb255", "flip_mean")
    return sorted(r["id"] for r in valid if not any(
        all(s[k] <= r[k] for k in keys) and any(s[k] < r[k] for k in keys)
        for s in valid if s is not r))
