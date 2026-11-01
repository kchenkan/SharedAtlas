"""Lazy, input-bound native raster certificates for a new method version.

This module does not alter the frozen search or create a resource observer.
The caller supplies the existing measured native-command runner.  An analytic
non-shrinking-transform argument is never used as a raster certificate.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable


POLICY = "actual-packed-uv-native-raster-gate-v1"
ZERO_COUNTS = (
    "degenerate_3d_count", "degenerate_uv_count", "flip_count",
    "geometric_self_overlap_pair_count", "self_overlap_pixels",
    "inter_chart_overlap_pixels", "out_of_bounds_pixels",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class NativeGateResult:
    status: str
    certificate: dict[str, Any] | None
    certificate_path: Path
    binding_path: Path
    cache_key: str
    cache_hit: bool
    error: str | None = None

    @property
    def accepted(self) -> bool:
        return self.status == "valid"


class NativeRasterCertifier:
    """Per-asset in-memory cache; no historical certificates or retry loop.

    ``runner`` has run_sota_dataset.run's signature and should remain inside
    the outer algorithm session.  It must register its native child with that
    session.  Errors are retained and cached, rather than interpreted as valid.
    """

    def __init__(self, *, executable: Path, repository: Path,
                 environment: dict[str, str], timeout: int,
                 diagnostic_root: Path, runner: Callable[..., Any]):
        if timeout <= 0:
            raise ValueError("A positive declared native timeout is required")
        self.executable = executable.resolve()
        self.repository = repository.resolve()
        self.environment = dict(environment)
        self.timeout = timeout
        self.diagnostic_root = diagnostic_root.resolve()
        self.runner = runner
        self.cache: dict[str, NativeGateResult] = {}
        self.attempts: list[dict] = []

    def __call__(self, uv: Path, *, mesh: Path, gutter: int) -> NativeGateResult:
        uv, mesh = uv.resolve(), mesh.resolve()
        if isinstance(gutter, bool) or not isinstance(gutter, int) or gutter < 0:
            raise ValueError("Gutter must be the unchanged nonnegative integer protocol value")
        # Rehash on every call.  A mutated file cannot hit a previous result.
        binding = {"policy": POLICY, "mesh_sha256": file_sha256(mesh),
                   "uv_artifact_sha256": file_sha256(uv),
                   "native_executable_sha256": file_sha256(self.executable),
                   "requested_gutter_px": gutter}
        key = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
        if key in self.cache:
            old = self.cache[key]
            return NativeGateResult(old.status, old.certificate, old.certificate_path,
                                    old.binding_path, key, True, old.error)
        document = json.loads(uv.read_text(encoding="utf-8"))
        width, height = int(document["atlas_width"]), int(document["atlas_height"])
        if width <= 0 or height <= 0:
            raise ValueError("Validate the actual positive UV-document W,H")
        # Short, content-addressed diagnostic paths also avoid Windows MAX_PATH.
        certificate_path = self.diagnostic_root / (key[:24] + "_native.json")
        binding_path = self.diagnostic_root / (key[:24] + "_binding.json")
        if certificate_path.exists() or binding_path.exists():
            raise FileExistsError("Use a fresh per-asset native-gate diagnostic root")
        self.diagnostic_root.mkdir(parents=True, exist_ok=True)
        command = [str(self.executable), "--mesh", str(mesh), "--gutter", str(gutter),
                   "--validate-packed-uv", str(uv), "--diagnostic-output", str(certificate_path)]
        certificate, status, error = None, "error", None
        try:
            self.runner(command, cwd=self.repository, env=self.environment,
                        timeout=self.timeout, accepted_returncodes=(0, 2))
            certificate = json.loads(certificate_path.read_text(encoding="utf-8"))
            if not isinstance(certificate, dict):
                raise ValueError("Native validator did not emit an object certificate")
            # Distinguish a genuine invalid layout from a malformed proof.
            required = (*ZERO_COUNTS, "valid", "raster_valid", "geometry_out_of_bounds",
                        "minimum_gutter_px", "requested_gutter_px", "unique_covered_pixels",
                        "atlas_width", "atlas_height")
            if any(name not in certificate for name in required):
                raise ValueError("Native certificate is missing required final-raster fields")
            if (certificate["atlas_width"] != width or certificate["atlas_height"] != height
                    or certificate["requested_gutter_px"] != gutter):
                raise ValueError("Native certificate does not describe the actual UV W,H/protocol")
            covered = certificate["unique_covered_pixels"]
            if (isinstance(covered, bool) or not isinstance(covered, int)
                    or not 0 <= covered <= width * height):
                raise ValueError("Invalid native coverage count")
            gap = certificate["minimum_gutter_px"]
            if isinstance(gap, bool) or not isinstance(gap, (int, float)) or not math.isfinite(gap):
                raise ValueError("Invalid native gutter measurement")
            passed = (certificate["valid"] is True and certificate["raster_valid"] is True
                      and certificate["geometry_out_of_bounds"] is False and gap >= gutter
                      and all(certificate[name] == 0 for name in ZERO_COUNTS))
            status = "valid" if passed else "invalid"
        except Exception as failure:
            error = f"{type(failure).__name__}: {failure}"
        record = {**binding, "cache_key": key, "status": status, "error": error,
                  "uv": str(uv), "mesh": str(mesh), "actual_atlas_width": width,
                  "actual_atlas_height": height, "command": command,
                  "timeout_seconds": self.timeout, "certificate": str(certificate_path),
                  "certificate_sha256": file_sha256(certificate_path) if certificate_path.is_file() else None}
        _write(binding_path, record)
        self.attempts.append(record)
        result = NativeGateResult(status, certificate, certificate_path, binding_path, key, False, error)
        self.cache[key] = result
        return result


def pending_certificate() -> dict:
    return {"valid": False, "raster_valid": False, "certificate":
            "Not yet native-certified: a continuous non-shrinking transform does not certify a discrete gutter",
            "policy": POLICY, "status": "pending_lazy_native_gate"}


def finalize_candidate(candidate: dict, *, guard: Callable[[dict], bool],
                       certifier: Callable[..., NativeGateResult], mesh: Path,
                       gutter: int, uv: Path, document: dict, quality_document: dict,
                       quality: Path, validity: Path, transform: dict,
                       fixed_input_resolution: int | None = None) -> dict:
    """Only native-check an original would-accept candidate, then recheck it.

    Rejected/unchecked candidates remain in the original candidate list, with
    non-selectable status; the original generator continues its unchanged loop.
    The fixed mode's allocation stays fixed while the actual cropped document
    (not a substituted larger W,H) is passed to the native validator.
    """
    candidate["native_raster_policy"] = POLICY
    if not guard(candidate):
        candidate["status"] = "raster_unchecked"
        candidate["native_raster_gate"] = {"status": "not_tested_original_guard_failed"}
        return candidate
    result = certifier(uv, mesh=mesh, gutter=gutter)
    candidate["native_raster_gate"] = {
        "status": result.status, "cache_key": result.cache_key,
        "cache_hit": result.cache_hit, "certificate": str(result.certificate_path),
        "binding": str(result.binding_path), "error": result.error}
    if result.certificate is not None:
        _write(validity, result.certificate)
    if not result.accepted:
        candidate["status"] = "raster_invalid" if result.status == "invalid" else "raster_validation_error"
        return candidate
    certificate = result.certificate
    assert certificate is not None
    covered = int(certificate["unique_covered_pixels"])
    area = int(document["atlas_width"]) * int(document["atlas_height"])
    occupancy = covered / area
    transform["precomputed_unique_covered_pixels"] = covered
    storage = quality_document["storage"]
    storage.update(unique_covered_pixels=covered, occupancy=occupancy)
    _write(quality, quality_document)
    candidate.update({name: certificate[name] for name in ZERO_COUNTS})
    candidate.update(minimum_gutter_px=certificate["minimum_gutter_px"],
                     raster_valid=True, geometry_out_of_bounds=False,
                     unique_covered_pixels=covered, cropped_occupancy=occupancy)
    candidate["occupancy"] = occupancy if fixed_input_resolution is None else covered / (fixed_input_resolution ** 2)
    # Recompute the exact original guard using native, not estimated, coverage.
    candidate["native_raster_gate"]["original_guard_after_native_coverage"] = bool(guard(candidate))
    if not candidate["native_raster_gate"]["original_guard_after_native_coverage"]:
        candidate["status"] = "native_valid_guard_failed"
    return candidate
