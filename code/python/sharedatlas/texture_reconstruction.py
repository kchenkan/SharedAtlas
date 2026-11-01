"""Fit stored RGB8 texels to the continuous input signal, not evaluation views.

The deterministic target-domain quadrature is independent of the SAE random
samples and the FLIP cameras. This is texture construction; the existing
surface and image metrics remain unchanged and certify the exported PNG.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg

from sharedatlas.paper_surface_metrics import (
    SurfaceMetricReference, bake_metric_texture, bake_source_texture,
)
from sharedatlas.render_textured_model import bilinear_sample, diagnostic_color


VERSION = "bilinear-rgb8-reconstruction-v2"


def surface_training_samples(
    reference: SurfaceMetricReference, uv: np.ndarray, width: int, height: int,
    *, sample_count: int = 1500000, seed: int = 20261029,
) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    """Independent random area samples cover thin faces missed by UV grids.

    The RNG, sample count, and barycentrics are separate from the deterministic
    evaluation sequence. No evaluated sample arrays or images are accessed.
    """
    if sample_count <= 0:
        raise ValueError("positive training sample count required")
    uv = np.asarray(uv, dtype=np.float64)
    if (width <= 0 or height <= 0 or uv.shape != (len(reference.faces), 3, 2)
            or not np.all(np.isfinite(uv))):
        raise ValueError("finite corresponding UV triangles and positive dimensions required")
    uv_a, uv_b = uv[:, 1]-uv[:, 0], uv[:, 2]-uv[:, 0]
    if np.any(np.abs(uv_a[:, 0]*uv_b[:, 1]-uv_a[:, 1]*uv_b[:, 0]) <= 1e-20):
        raise ValueError("nondegenerate UV triangles required for reconstruction")
    geometry = reference.vertices[reference.faces]
    area = np.linalg.norm(np.cross(geometry[:, 1]-geometry[:, 0],
                                   geometry[:, 2]-geometry[:, 0]), axis=1)
    if not np.all(np.isfinite(area)) or np.sum(area) <= 0:
        raise ValueError("positive finite surface area required")
    rng = np.random.default_rng(seed)
    fi = np.searchsorted(np.cumsum(area), rng.random(sample_count) * np.sum(area))
    root, second = np.sqrt(rng.random(sample_count)), rng.random(sample_count)
    bary = np.column_stack((1-root, root*(1-second), root*second))
    sampled_uv = np.einsum("ni,nij->nj", bary, uv[fi])
    tx = np.clip(sampled_uv[:, 0] * width - .5, 0, width - 1)
    ty = np.clip((1-sampled_uv[:, 1]) * height - .5, 0, height - 1)
    x0, y0 = np.floor(tx).astype(np.int32), np.floor(ty).astype(np.int32)
    x1, y1 = np.minimum(x0+1, width-1), np.minimum(y0+1, height-1)
    fx, fy = tx-x0, ty-y0
    columns = np.column_stack((y0*width+x0, y0*width+x1, y1*width+x0, y1*width+x1))
    values = np.column_stack(((1-fx)*(1-fy), fx*(1-fy), (1-fx)*fy, fx*fy))
    basis = sparse.coo_matrix((values.ravel(),
                              (np.repeat(np.arange(sample_count, dtype=np.int32), 4), columns.ravel())),
                             shape=(sample_count, width*height)).tocsr()
    basis.eliminate_zeros()
    if reference.source_texture is not None and reference.source_uv_faces is not None:
        source_uv = np.einsum("ni,nij->nj", bary, reference.source_uv_faces[fi])
        colors = bilinear_sample(reference.source_texture, source_uv)
    else:
        positions = np.einsum("ni,nij->nj", bary, reference.signal_vertices[reference.faces[fi]])
        low = reference.signal_vertices.min(axis=0)
        colors = diagnostic_color(positions, low, np.maximum(reference.signal_vertices.max(axis=0)-low, 1e-12))
    return basis, colors, np.ones(sample_count)


def reconstruction_quadrature(
    reference: SurfaceMetricReference, uv: np.ndarray, width: int, height: int,
    *, samples_per_axis: int = 2,
) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    """Return bilinear basis rows, reference RGB, physical-area weights.

    Each sample is a regular subpixel center of the *candidate* atlas. Barycentric
    mapping gives its input signal and its 3D-area Jacobian. Rounded raster
    coverage is filtered by exact barycentrics, rather than training outside the
    triangles. No reference.sample_* or view_gbuffers fields are accessed.
    """
    if samples_per_axis < 2 or width <= 0 or height <= 0:
        raise ValueError("positive dimensions and at least 2x2 quadrature required")
    uv = np.asarray(uv, dtype=np.float64)
    if uv.shape != (len(reference.faces), 3, 2) or not np.all(np.isfinite(uv)):
        raise ValueError("quadrature requires finite corresponding UV triangles")
    scale = samples_per_axis
    pixel = uv * np.asarray((width, height))
    pixel[:, :, 1] = height - pixel[:, :, 1]
    face_map = np.full((height * scale, width * scale), -1, np.int32)
    for index, triangle in enumerate(pixel):
        fixed = np.rint((triangle * scale - .5) * 256).astype(np.int32)
        cv2.fillConvexPoly(face_map, fixed, index, lineType=cv2.LINE_8, shift=8)
    y, x = np.nonzero(face_map >= 0)
    fi = face_map[y, x]
    sx, sy = (x + .5) / scale, (y + .5) / scale
    triangles = pixel[fi]
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    denominator = ((b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0])
                   + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1]))
    safe = np.where(np.abs(denominator) > 1e-15, denominator, 1.)
    first = ((b[:, 1] - c[:, 1]) * (sx - c[:, 0])
             + (c[:, 0] - b[:, 0]) * (sy - c[:, 1])) / safe
    second = ((c[:, 1] - a[:, 1]) * (sx - c[:, 0])
              + (a[:, 0] - c[:, 0]) * (sy - c[:, 1])) / safe
    bary = np.column_stack((first, second, 1 - first - second))
    valid = (np.abs(denominator) > 1e-15) & np.all(bary >= -1e-10, axis=1)
    fi, bary, sx, sy = fi[valid], bary[valid], sx[valid], sy[valid]
    if not len(fi):
        raise ValueError("quadrature has no interior samples")
    geometry = reference.vertices[reference.faces]
    area_3d_twice = np.linalg.norm(np.cross(geometry[:, 1] - geometry[:, 0],
                                          geometry[:, 2] - geometry[:, 0]), axis=1)
    edge_a, edge_b = pixel[:, 1] - pixel[:, 0], pixel[:, 2] - pixel[:, 0]
    area_uv_twice = np.abs(edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0])
    weights = area_3d_twice[fi] / np.maximum(area_uv_twice[fi], 1e-30)
    if np.any(weights <= 0) or not np.all(np.isfinite(weights)):
        raise ValueError("quadrature requires positive 3D surface areas")
    weights /= np.mean(weights)
    if reference.source_texture is not None and reference.source_uv_faces is not None:
        source_uv = np.einsum("ni,nij->nj", bary, reference.source_uv_faces[fi])
        colors = bilinear_sample(reference.source_texture, source_uv)
    else:
        positions = np.einsum("ni,nij->nj", bary,
                              reference.signal_vertices[reference.faces[fi]])
        low = reference.signal_vertices.min(axis=0)
        span = np.maximum(reference.signal_vertices.max(axis=0) - low, 1e-12)
        colors = diagnostic_color(positions, low, span)
    # Exact same pixel-center convention as the unchanged evaluator.
    tx, ty = np.clip(sx - .5, 0, width - 1), np.clip(sy - .5, 0, height - 1)
    x0, y0 = np.floor(tx).astype(np.int32), np.floor(ty).astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    fx, fy = tx - x0, ty - y0
    columns = np.column_stack((y0 * width + x0, y0 * width + x1,
                               y1 * width + x0, y1 * width + x1))
    values = np.column_stack(((1-fx)*(1-fy), fx*(1-fy), (1-fx)*fy, fx*fy))
    rows = np.repeat(np.arange(len(fi), dtype=np.int32), 4)
    basis = sparse.coo_matrix((values.ravel(), (rows, columns.ravel())),
                              shape=(len(fi), width * height)).tocsr()
    basis.eliminate_zeros()
    return basis, colors, weights


def fit_rgb8_texture(
    reference: SurfaceMetricReference, uv: np.ndarray, width: int, height: int,
    *, padding: int = 2, samples_per_axis: int = 2,
    maximum_iterations: int = 48, relative_tolerance: float = 1e-5,
    regularization: float = 1e-6, quantization_passes: int = 2,
    training_domain: str = "quadrature", training_samples: int = 1500000,
    training_seed: int = 20261029,
    generic_view_weight: float = 0., generic_view_size: int = 128,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Area-weighted bilinear least squares plus RGB8 coordinate refinement.

    A tiny diagonal prior stabilizes unobserved texels. Four checkerboard colors
    isolate the four texels in any bilinear cell, so a discrete update cannot
    simultaneously change two interacting variables. The final ordinary PNG is
    the whole representation; no extra render-time data or reference access.
    """
    if (maximum_iterations <= 0 or regularization <= 0 or quantization_passes < 0
            or not np.isfinite(generic_view_weight) or generic_view_weight < 0):
        raise ValueError("invalid reconstruction solver settings")
    if reference.source_texture is not None and reference.source_uv_faces is not None:
        prior = bake_source_texture(reference.source_uv_faces, reference.source_texture,
                                    uv, width, height, padding)
    else:
        prior = bake_metric_texture(reference.signal_vertices, reference.faces,
                                    uv, width, height, padding)
    if training_domain == "quadrature":
        basis, target, weights = reconstruction_quadrature(reference, uv, width, height,
                                                           samples_per_axis=samples_per_axis)
    elif training_domain == "surface":
        basis, target, weights = surface_training_samples(reference, uv, width, height,
                                                          sample_count=training_samples, seed=training_seed)
    else:
        raise ValueError("unknown independent training domain")
    multiview = None
    if generic_view_weight > 0:
        from sharedatlas.multiview_reconstruction import generic_view_training
        image_basis, image_target, image_weights, multiview = generic_view_training(
            reference, uv, width, height, size=generic_view_size,
            surface_row_weight=float(np.sum(weights)), relative_weight=generic_view_weight)
        basis = sparse.vstack((basis, image_basis), format="csr")
        target = np.vstack((target, image_target))
        weights = np.concatenate((weights, image_weights))
    weighted = basis.multiply(np.sqrt(weights)[:, None]).tocsr()
    diagonal = np.asarray(weighted.power(2).sum(axis=0)).ravel()
    ridge = regularization * max(float(np.mean(diagonal[diagonal > 0])), 1e-12)
    diagonal += ridge
    transpose = weighted.T.tocsr()
    shape = (width * height, width * height)
    normal = LinearOperator(shape, matvec=lambda v: transpose @ (weighted @ v) + ridge*v,
                            dtype=np.float64)
    preconditioner = LinearOperator(shape, matvec=lambda v: v / diagonal, dtype=np.float64)
    initial = prior.reshape(-1, 3)
    initial_prediction = basis @ initial
    rhs = transpose @ ((target - initial_prediction) * np.sqrt(weights)[:, None])
    result = np.array(initial, copy=True)
    statuses = []
    for channel in range(3):
        delta, status = cg(normal, rhs[:, channel], rtol=relative_tolerance, atol=0,
                           maxiter=maximum_iterations, M=preconditioner)
        result[:, channel] += delta
        statuses.append(int(status))
    result = np.rint(np.clip(result, 0, 1) * 255) / 255
    prior_rgb8 = np.rint(np.clip(initial, 0, 1) * 255) / 255
    yy, xx = np.divmod(np.arange(width * height), width)
    checkerboard = (xx % 2) + 2 * (yy % 2)
    # Use the unregularized reconstruction objective for quantized updates.
    exact_diagonal = np.maximum(diagonal - ridge, 1e-30)
    for _ in range(quantization_passes):
        for color in range(4):
            gradient = basis.T @ ((basis @ result - target) * weights[:, None])
            step = np.clip(np.rint(-255 * gradient / exact_diagonal[:, None]), -1, 1) / 255
            selected = (checkerboard == color) & (diagonal > ridge)
            previous = result[selected].copy() if multiview is not None else None
            before_step = (float(np.sum(weights[:, None]*(basis@result-target)**2))
                           if multiview is not None else None)
            result[selected] = np.clip(result[selected] + step[selected], 0, 1)
            # Pooled residuals couple multiple pixels of the same checkerboard
            # color. Never assume those batched integer updates are independent.
            if multiview is not None and float(np.sum(weights[:, None]*(basis@result-target)**2)) > before_step:
                result[selected] = previous
    def error(value: np.ndarray) -> float:
        return float(np.sum(weights[:, None] * (basis @ value - target)**2) / np.sum(weights))
    before, after = error(prior_rgb8), error(result)
    # A finite iteration budget can only propose a candidate, never force a
    # worse texture construction. Final SAE/FLIP still independently decide.
    if after > before:
        result, after = prior_rgb8, before
    stats = {"version": VERSION, "training_sample_count": basis.shape[0],
             "training_domain": training_domain,
             "training_seed": training_seed if training_domain == "surface" else None,
             "evaluation_samples_or_cameras_used_for_fitting": False,
             "samples_per_axis": samples_per_axis, "cg_status_per_channel": statuses,
             "maximum_iterations": maximum_iterations, "relative_tolerance": relative_tolerance,
             "regularization": regularization, "quantization_passes": quantization_passes,
             "training_rgb_squared_error_before": before,
             "training_rgb_squared_error_after": after,
             "stored_representation": "ordinary RGB8 PNG"}
    if multiview is not None:
        stats["generic_multiview_training"] = multiview
    return result.reshape(height, width, 3), stats
