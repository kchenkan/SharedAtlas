"""Generic-camera multiscale texture fitting, independent of metric cameras."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse

from sharedatlas.paper_surface_metrics import build_view_gbuffer
from sharedatlas.render_textured_model import bilinear_sample, diagnostic_color


TRAINING_CAMERAS = ((0., 15.), (60., 60.), (180., 15.), (240., 60.))
POOL_FACTORS = (1, 2, 4)


def bilinear_basis(uv: np.ndarray, width: int, height: int) -> sparse.csr_matrix:
    x = np.clip(np.clip(uv[:, 0], 0, 1)*width-.5, 0, width-1)
    y = np.clip((1-np.clip(uv[:, 1], 0, 1))*height-.5, 0, height-1)
    x0, y0 = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    x1, y1 = np.minimum(x0+1, width-1), np.minimum(y0+1, height-1)
    fx, fy = x-x0, y-y0
    columns = np.column_stack((y0*width+x0, y0*width+x1, y1*width+x0, y1*width+x1))
    values = np.column_stack(((1-fx)*(1-fy), fx*(1-fy), (1-fx)*fy, fx*fy))
    result = sparse.coo_matrix((values.ravel(),
        (np.repeat(np.arange(len(uv), dtype=np.int32), 4), columns.ravel())),
        shape=(len(uv), width*height)).tocsr()
    result.eliminate_zeros()
    return result


def average_pool_operator(size: int, factor: int) -> sparse.csr_matrix:
    if size <= 0 or factor <= 0 or size % factor:
        raise ValueError("pool factor must divide positive image size")
    y, x = np.mgrid[:size, :size]
    row = (y//factor)*(size//factor) + x//factor
    return sparse.coo_matrix((np.full(size*size, 1./factor**2),
                              (row.ravel(), np.arange(size*size))),
                             shape=((size//factor)**2, size*size)).tocsr()


def generic_view_training(
    reference: Any, uv: np.ndarray, width: int, height: int, *, size: int = 128,
    surface_row_weight: float, relative_weight: float,
) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray, dict[str, Any]]:
    """Linear image objectives at fixed generic cameras and spatial scales.

    Background reference and test colors are identical, hence cancel from the
    residual and can both be represented by zero rows. Pooling acts on full
    images, including silhouettes. No formal reference render/gbuffer is read.
    Every camera-scale block receives equal total weight; weights do not depend
    on baseline results or errors observed in metric cameras.
    """
    if size < 4 or size % 4 or relative_weight <= 0 or surface_row_weight <= 0:
        raise ValueError("invalid generic-view reconstruction settings")
    matrices, targets, row_weights = [], [], []
    block_weight = relative_weight * surface_row_weight / (len(TRAINING_CAMERAS)*len(POOL_FACTORS))
    low = reference.signal_vertices.min(axis=0)
    span = np.maximum(reference.signal_vertices.max(axis=0)-low, 1e-12)
    for azimuth, elevation in TRAINING_CAMERAS:
        g = build_view_gbuffer(reference.vertices, reference.faces, size, azimuth, elevation)
        yy, xx = np.nonzero(g.face_indices >= 0)
        fi, bary = g.face_indices[yy, xx], g.barycentrics[yy, xx]
        visible_uv = np.einsum("ni,nij->nj", bary, uv[fi])
        basis = bilinear_basis(visible_uv, width, height)
        basis = basis.multiply(g.lighting[yy, xx, None]).tocoo()
        full = sparse.coo_matrix((basis.data, ((yy*size+xx)[basis.row], basis.col)),
                                  shape=(size*size, width*height)).tocsr()
        if reference.source_texture is not None and reference.source_uv_faces is not None:
            source_uv = np.einsum("ni,nij->nj", bary, reference.source_uv_faces[fi])
            colors = bilinear_sample(reference.source_texture, source_uv)
        else:
            positions = np.einsum("ni,nij->nj", bary, reference.signal_vertices[reference.faces[fi]])
            colors = diagnostic_color(positions, low, span)
        target = np.zeros((size*size, 3))
        target[yy*size+xx] = colors*g.lighting[yy, xx, None]
        for factor in POOL_FACTORS:
            pool = average_pool_operator(size, factor)
            block = (pool @ full).tocsr()
            matrices.append(block)
            targets.append(pool @ target)
            row_weights.append(np.full(block.shape[0], block_weight/block.shape[0]))
    metadata = {"cameras_azimuth_elevation": [list(c) for c in TRAINING_CAMERAS],
                "size": size, "pool_factors": list(POOL_FACTORS),
                "relative_weight": relative_weight, "rows": sum(b.shape[0] for b in matrices),
                "metric_cameras_or_images_used": False,
                "objective": "generic multi-view multiscale RGB residual, not reported FLIP"}
    return sparse.vstack(matrices, format="csr"), np.vstack(targets), np.concatenate(row_weights), metadata
