"""Independent float construction and fixed RGB8 quantizers, never metrics.

The floating-point initializer is an internal construction buffer. Only an
ordinary RGB8 output from a declared quantizer is eligible for certification.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from sharedatlas.paper_surface_metrics import bake_metric_texture, bake_source_texture


VERSION = "independent-ls-rgb8-dither-v4"
QUANTIZERS = ("nearest", "floyd_steinberg_serpentine", "bayer4_shared",
              "bayer8_shared", "bayer8_channel_offsets")
JOINT_QUANTIZERS = ("joint_luma16", "joint_luma64", "joint_luma16_fs", "joint_luma64_fs")
BLOCK_QUANTIZERS = ("block2x2_xy00", "block2x2_xy10", "block2x2_xy01", "block2x2_xy11")
LUMINANCE_WEIGHTS = np.asarray((.2126, .7152, .0722))
PALETTE_BITS = np.indices((2, 2, 2)).reshape(3, -1).T
BLOCK_BITS = np.indices((2, 2, 2, 2)).reshape(4, -1).T
BLOCK_HADAMARD = np.asarray(((1, 1, 1, 1), (1, -1, 1, -1),
                            (1, 1, -1, -1), (1, -1, -1, 1)))
BLOCK_MODE_WEIGHTS = np.asarray((64., 4., 4., 1.))


def continuous_initializer(reference: Any, uv: np.ndarray, width: int, height: int,
                           *, quadrature: Callable, samples_per_axis: int = 2,
                           maximum_iterations: int = 48, relative_tolerance: float = 1e-5,
                           regularization: float = 1e-6, padding: int = 2,
                           training_domain: str = "quadrature", surface_sampler: Callable | None = None,
                           training_samples: int = 1500000, training_seed: int = 20261029) -> tuple[np.ndarray, dict[str, Any]]:
    """The existing delta/prior LS system, stopped before RGB8 rounding."""
    if maximum_iterations <= 0 or regularization <= 0:
        raise ValueError("Positive iteration and regularization settings required")
    if reference.source_texture is not None and reference.source_uv_faces is not None:
        prior = bake_source_texture(reference.source_uv_faces, reference.source_texture, uv, width, height, padding)
    else:
        prior = bake_metric_texture(reference.signal_vertices, reference.faces, uv, width, height, padding)
    if training_domain == "quadrature":
        basis, target, weights = quadrature(reference, uv, width, height, samples_per_axis=samples_per_axis)
    elif training_domain == "surface" and surface_sampler is not None:
        basis, target, weights = surface_sampler(reference, uv, width, height,
                                                sample_count=training_samples, seed=training_seed)
    else:
        raise ValueError("A declared independent training domain and sampler are required")
    weighted = basis.multiply(np.sqrt(weights)[:, None]).tocsr()
    diagonal = np.asarray(weighted.power(2).sum(axis=0)).ravel()
    ridge = regularization * max(float(np.mean(diagonal[diagonal > 0])), 1e-12)
    diagonal += ridge
    transpose = weighted.T.tocsr()
    normal = LinearOperator((width*height, width*height),
                            matvec=lambda x: transpose @ (weighted @ x)+ridge*x, dtype=np.float64)
    preconditioner = LinearOperator(normal.shape, matvec=lambda x: x/diagonal, dtype=np.float64)
    initial = prior.reshape(-1, 3)
    rhs = transpose @ ((target-basis@initial)*np.sqrt(weights)[:, None])
    result = initial.copy()
    statuses = []
    for channel in range(3):
        delta, status = cg(normal, rhs[:, channel], rtol=relative_tolerance, atol=0,
                           maxiter=maximum_iterations, M=preconditioner)
        result[:, channel] += delta
        statuses.append(int(status))
    result = np.clip(result, 0, 1)
    if not np.all(np.isfinite(result)):
        raise ValueError("Non-finite floating-point initializer")
    stats = {"version": VERSION, "training_domain": training_domain, "samples_per_axis": samples_per_axis,
             "training_seed": training_seed if training_domain == "surface" else None,
             "training_sample_count": basis.shape[0], "maximum_iterations": maximum_iterations,
             "relative_tolerance": relative_tolerance, "regularization": regularization,
             "cg_status_per_channel": statuses, "float_is_construction_only_not_a_formal_result": True,
             "evaluation_samples_or_cameras_used_for_fitting": False,
             "training_rgb_squared_error_float": float(np.sum(weights[:, None]*(basis@result-target)**2)/np.sum(weights))}
    return result.reshape(height, width, 3), stats


def bayer_thresholds(size: int) -> np.ndarray:
    if size not in (4, 8):
        raise ValueError("Only the predeclared Bayer4 and Bayer8 grids are supported")
    matrix = np.zeros((1, 1), dtype=np.int64)
    while len(matrix) < size:
        matrix = np.block([[4*matrix, 4*matrix+2], [4*matrix+3, 4*matrix+1]])
    return (matrix+.5)/(size*size)


def srgb_to_linear(value: np.ndarray) -> np.ndarray:
    value = np.clip(np.asarray(value, dtype=np.float64), 0, 1)
    return np.where(value <= .04045, value/12.92, ((value+.055)/1.055)**2.4)


def mean_srgb_linear_slope(value: np.ndarray) -> np.ndarray:
    value = np.clip(np.asarray(value, dtype=np.float64), 0, 1)
    slopes = np.where(value <= .04045, 1/12.92, (2.4/1.055)*((value+.055)/1.055)**1.4)
    return np.mean(slopes, axis=-1)


def joint_palette_codes(value: np.ndarray, luminance_weight: int) -> np.ndarray:
    """Choose among eight RGB floor/ceil corners using a fixed construction cost.

    This luminance-augmented RGB objective is not FLIP or a reported metric.
    Luminance is linear Rec.709 Y; division by the mean transfer slope places
    its residual on an approximately sRGB-sized scale before squaring.
    """
    if luminance_weight not in (16, 64):
        raise ValueError("Only the declared luminance weights 16 and 64 are supported")
    target = np.clip(np.asarray(value, dtype=np.float64), 0, 1)
    if target.shape[-1:] != (3,) or not np.all(np.isfinite(target)):
        raise ValueError("Finite RGB targets required")
    low, high = np.floor(target*255), np.ceil(target*255)
    codes = low[..., None, :] + PALETTE_BITS*(high-low)[..., None, :]
    palette = codes/255
    rgb_cost = np.sum((palette-target[..., None, :])**2, axis=-1)
    candidate_y = np.sum(srgb_to_linear(palette)*LUMINANCE_WEIGHTS, axis=-1)
    target_y = np.sum(srgb_to_linear(target)*LUMINANCE_WEIGHTS, axis=-1)
    residual_y = (candidate_y-target_y[..., None])/mean_srgb_linear_slope(target)[..., None]
    choice = np.argmin(rgb_cost+luminance_weight*residual_y**2, axis=-1)
    return np.take_along_axis(codes, choice[..., None, None], axis=-2)[..., 0, :].astype(np.uint8)


def block_round_rgb8(image: np.ndarray, origin_xy: tuple[int, int]) -> np.ndarray:
    """Exactly enumerate 16 floor/ceil choices per channel per 2x2 block.

    The fixed construction cost is 64*d^2+4*(h^2+v^2)+c^2. Thus a block
    prefers small mean/axis errors and can retain higher-frequency checkerboard
    error. Unpaired image boundaries use nearest rounding; no image is cropped.
    """
    value = np.asarray(image, dtype=np.float64)
    if (value.ndim != 3 or value.shape[-1] != 3 or not np.all(np.isfinite(value))
            or origin_xy not in ((0, 0), (1, 0), (0, 1), (1, 1))):
        raise ValueError("Finite RGB image and a declared 2x2 origin required")
    target = np.clip(value, 0, 1)*255
    result = np.rint(target).astype(np.uint8)
    x0, y0 = origin_xy
    rows, columns = (target.shape[0]-y0)//2, (target.shape[1]-x0)//2
    if rows <= 0 or columns <= 0:
        return result
    region = target[y0:y0+rows*2, x0:x0+columns*2]
    # Order within each block is (00,01,10,11), with channels independent.
    blocks = region.reshape(rows, 2, columns, 2, 3).transpose(0, 2, 4, 1, 3).reshape(rows, columns, 3, 4)
    low, high = np.floor(blocks), np.ceil(blocks)
    palette = low[..., None, :] + BLOCK_BITS*(high-low)[..., None, :]
    modes = (palette-blocks[..., None, :]) @ BLOCK_HADAMARD.T
    costs = np.sum(modes**2*BLOCK_MODE_WEIGHTS, axis=-1)
    chosen = np.argmin(costs, axis=-1)
    rounded = np.take_along_axis(palette, chosen[..., None, None], axis=-2)[..., 0, :]
    restored = rounded.reshape(rows, columns, 3, 2, 2).transpose(0, 3, 1, 4, 2).reshape(rows*2, columns*2, 3)
    result[y0:y0+rows*2, x0:x0+columns*2] = restored.astype(np.uint8)
    return result


def quantize_rgb8(image: np.ndarray, method: str) -> np.ndarray:
    value = np.asarray(image, dtype=np.float64)
    if value.ndim != 3 or value.shape[2] != 3 or not np.all(np.isfinite(value)):
        raise ValueError("Finite HxWx3 RGB construction buffer required")
    if method not in (*QUANTIZERS, *JOINT_QUANTIZERS, *BLOCK_QUANTIZERS):
        raise ValueError("Unknown or undeclared quantizer")
    if method in BLOCK_QUANTIZERS:
        return block_round_rgb8(value, (int(method[-2]), int(method[-1])))
    joint_weight = (16 if "luma16" in method else 64) if method in JOINT_QUANTIZERS else None
    if joint_weight is not None and not method.endswith("_fs"):
        return joint_palette_codes(value, joint_weight)
    value = np.clip(value, 0, 1)*255
    height, width = value.shape[:2]
    if method == "nearest":
        return np.rint(value).astype(np.uint8)
    if method.startswith("bayer"):
        size = 4 if method == "bayer4_shared" else 8
        threshold = bayer_thresholds(size)
        yy, xx = np.indices((height, width))
        offsets = ((0, 0), (3, 4), (5, 3)) if method == "bayer8_channel_offsets" else ((0, 0),)*3
        result = np.empty_like(value, dtype=np.uint8)
        for channel, (dy, dx) in enumerate(offsets):
            result[:, :, channel] = np.clip(np.floor(value[:, :, channel]+threshold[(yy+dy)%size, (xx+dx)%size]), 0, 255)
        return result
    # Standard serpentine Floyd-Steinberg diffusion. Errors are propagated only
    # to not-yet-quantized neighbors; missing boundary weights are discarded.
    work = value.copy()
    result = np.empty_like(work, dtype=np.uint8)
    for y in range(height):
        direction = 1 if y % 2 == 0 else -1
        columns = range(width) if direction == 1 else range(width-1, -1, -1)
        for x in columns:
            old = work[y, x].copy()
            new = (joint_palette_codes(old/255, joint_weight).astype(np.float64)
                   if joint_weight is not None else np.rint(np.clip(old, 0, 255)))
            result[y, x] = new
            error = old-new
            forward = x+direction
            if 0 <= forward < width:
                work[y, forward] += error*(7/16)
            if y+1 < height:
                behind = x-direction
                if 0 <= behind < width:
                    work[y+1, behind] += error*(3/16)
                work[y+1, x] += error*(5/16)
                if 0 <= forward < width:
                    work[y+1, forward] += error*(1/16)
    return result
