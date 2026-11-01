"""Boundary-fixed, small UV sampling updates for an immutable RGB8 texture.

Training uses its own physical-area samples. Formal surface/image metrics are
not read here; complete UV geometry constraints are enforced by backtracking.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsmr

from sharedatlas.render_textured_model import bilinear_sample, diagnostic_color


VERSION = "boundary-fixed-uv-micro-v1"


@dataclass
class UVNodes:
    positions: np.ndarray
    face_nodes: np.ndarray
    boundary: np.ndarray
    edges: np.ndarray
    keys: list[tuple[int, int]]


def chart_nodes(mesh_faces: np.ndarray, pixel_faces: np.ndarray, charts: np.ndarray) -> UVNodes:
    positions, keys, mapping = [], [], {}
    face_nodes = np.empty_like(mesh_faces, dtype=np.int64)
    edge_counts: dict[tuple[int, int], int] = {}
    for face, (vertices, points, chart) in enumerate(zip(mesh_faces, pixel_faces, charts, strict=True)):
        for corner, (vertex, point) in enumerate(zip(vertices, points, strict=True)):
            key = (int(chart), int(vertex))
            if key not in mapping:
                mapping[key] = len(keys)
                keys.append(key)
                positions.append(point.copy())
            node = mapping[key]
            if not np.allclose(positions[node], point, rtol=0, atol=1e-7):
                raise ValueError("Same chart/mesh vertex has inconsistent UV positions")
            face_nodes[face, corner] = node
        for i, j in ((0, 1), (1, 2), (2, 0)):
            edge = tuple(sorted((int(face_nodes[face, i]), int(face_nodes[face, j]))))
            edge_counts[edge] = edge_counts.get(edge, 0)+1
    if any(count > 2 for count in edge_counts.values()):
        raise ValueError("Nonmanifold chart edge is not supported")
    boundary = np.zeros(len(keys), dtype=bool)
    for edge, count in edge_counts.items():
        if count == 1:
            boundary[list(edge)] = True
    return UVNodes(np.asarray(positions), face_nodes, boundary,
                   np.asarray(sorted(edge_counts), dtype=np.int64).reshape(-1, 2), keys)


def independent_training(reference: Any, sample_count: int = 100000,
                         seed: int = 20261031) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if sample_count <= 0:
        raise ValueError("Positive independent training sample count required")
    triangles = reference.vertices[reference.faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]), axis=1)
    if not np.all(np.isfinite(areas)) or areas.sum() <= 0:
        raise ValueError("Finite positive surface area required")
    rng = np.random.default_rng(seed)
    cumulative = np.cumsum(areas)
    faces = np.minimum(np.searchsorted(cumulative, rng.random(sample_count)*cumulative[-1], side="right"), len(areas)-1)
    root, second = np.sqrt(rng.random(sample_count)), rng.random(sample_count)
    bary = np.column_stack((1-root, root*(1-second), root*second))
    if reference.source_texture is not None and reference.source_uv_faces is not None:
        targets = bilinear_sample(reference.source_texture, np.einsum("ni,nij->nj", bary, reference.source_uv_faces[faces]))
    else:
        points = np.einsum("ni,nij->nj", bary, reference.signal_vertices[reference.faces[faces]])
        low = reference.signal_vertices.min(axis=0)
        targets = diagnostic_color(points, low, np.maximum(reference.signal_vertices.max(axis=0)-low, 1e-12))
    return faces, bary, targets


def sample_with_gradient(texture: np.ndarray, bottom_up_pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return RGB and dRGB/d(Px,Py), where Py increases upward."""
    height, width = texture.shape[:2]
    raw_x, raw_y = bottom_up_pixels[:, 0]-.5, height-bottom_up_pixels[:, 1]-.5
    x, y = np.clip(raw_x, 0, width-1), np.clip(raw_y, 0, height-1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0+1, width-1), np.minimum(y0+1, height-1)
    fx, fy = (x-x0)[:, None], (y-y0)[:, None]
    a, b, c, d = texture[y0, x0], texture[y0, x1], texture[y1, x0], texture[y1, x1]
    colors = (1-fy)*((1-fx)*a+fx*b)+fy*((1-fx)*c+fx*d)
    gx = (1-fy)*(b-a)+fy*(d-c)
    gy = -((1-fx)*(c-a)+fx*(d-b))
    gx[(raw_x <= 0) | (raw_x >= width-1)] = 0
    gy[(raw_y <= 0) | (raw_y >= height-1)] = 0
    return colors, np.stack((gx, gy), axis=-1)


def edge_matrices(pixel_faces: np.ndarray) -> np.ndarray:
    return np.stack((pixel_faces[:, 1]-pixel_faces[:, 0], pixel_faces[:, 2]-pixel_faces[:, 0]), axis=-1)


def geometry_check(pixel_faces: np.ndarray, initial_det: np.ndarray,
                   inverse_input_edges: np.ndarray, inverse_anchor_edges: np.ndarray,
                   minimum_input_sigma: float = 1/1.5) -> tuple[bool, dict[str, Any], np.ndarray]:
    edges = edge_matrices(pixel_faces)
    finite = np.all(np.isfinite(edges), axis=(1, 2))
    if not np.all(finite):
        return False, {"minimum_input_jacobian_sigma": None,
                       "maximum_anchor_relative_sigma": None,
                       "orientation_change_faces": None,
                       "invalid_face_count": int(np.sum(~finite))}, np.flatnonzero(~finite)
    determinants = np.linalg.det(edges)
    sigma_input = np.linalg.svd(edges @ inverse_input_edges, compute_uv=False)
    sigma_anchor = np.linalg.svd(edges @ inverse_anchor_edges, compute_uv=False)
    finite = np.all(np.isfinite(pixel_faces), axis=(1, 2)) & np.all(np.isfinite(sigma_input), axis=1) & np.all(np.isfinite(sigma_anchor), axis=1)
    bad = (~finite | (determinants*initial_det <= 0)
           | (sigma_input[:, -1] < minimum_input_sigma-1e-9) | (sigma_anchor[:, 0] > 1+1e-9))
    summary = {"minimum_input_jacobian_sigma": float(np.min(sigma_input[:, -1])),
               "maximum_anchor_relative_sigma": float(np.max(sigma_anchor[:, 0])),
               "orientation_change_faces": int(np.sum(determinants*initial_det <= 0)),
               "invalid_face_count": int(bad.sum())}
    return not bool(np.any(bad)), summary, np.flatnonzero(bad)


def rgb_jacobian(nodes: UVNodes, sample_faces: np.ndarray, bary: np.ndarray,
                 gradient: np.ndarray, active: np.ndarray) -> sparse.csr_matrix:
    index = np.full(len(nodes.positions), -1, dtype=np.int64)
    index[active] = np.arange(np.sum(active))
    rows, columns, values = [], [], []
    normalization = 1/np.sqrt(len(sample_faces))
    for corner in range(3):
        selected = index[nodes.face_nodes[sample_faces, corner]]
        valid = selected >= 0
        indices = np.flatnonzero(valid)
        row = (3*indices[:, None]+np.arange(3)).ravel()
        for axis in range(2):
            rows.append(row)
            columns.append(np.repeat(2*selected[valid]+axis, 3))
            values.append((bary[valid, corner, None]*gradient[valid, :, axis]*normalization).ravel())
    return sparse.coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
                             shape=(3*len(sample_faces), 2*int(active.sum()))).tocsr()


def regularizer(nodes: UVNodes, active: np.ndarray, offsets: np.ndarray,
                offset_weight: float, laplacian_weight: float) -> tuple[sparse.csr_matrix, np.ndarray]:
    count = int(active.sum())
    index = np.full(len(active), -1, dtype=np.int64)
    index[active] = np.arange(count)
    scale_offset = np.sqrt(offset_weight/max(1, len(active)))
    direct = sparse.eye(2*count, format="csr")*scale_offset
    direct_rhs = -offsets[active].ravel()*scale_offset
    scale_lap = np.sqrt(laplacian_weight/max(1, len(nodes.edges)))
    rows, cols, values = [], [], []
    for endpoint, sign in ((0, 1), (1, -1)):
        dofs = index[nodes.edges[:, endpoint]]
        valid = dofs >= 0
        for axis in range(2):
            rows.append(2*np.flatnonzero(valid)+axis)
            cols.append(2*dofs[valid]+axis)
            values.append(np.full(np.sum(valid), sign*scale_lap))
    lap = sparse.coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(2*len(nodes.edges), 2*count)).tocsr()
    lap_rhs = -(offsets[nodes.edges[:, 0]]-offsets[nodes.edges[:, 1]]).ravel()*scale_lap
    return sparse.vstack((direct, lap), format="csr"), np.concatenate((direct_rhs, lap_rhs))


def refine_uv(reference: Any, texture: np.ndarray, pixel_faces: np.ndarray, charts: np.ndarray,
              input_pixel_faces: np.ndarray, anchor_pixel_faces: np.ndarray, *, iterations: int = 5,
              sample_count: int = 100000, seed: int = 20261031, maximum_offset: float = .15,
              offset_weight: float = 1e-6, laplacian_weight: float = 1e-6,
              lsmr_iterations: int = 40) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    if iterations != 5 or maximum_offset <= 0 or maximum_offset > .15:
        raise ValueError("This prototype is limited to five iterations and at most 0.15 pixels")
    nodes = chart_nodes(reference.faces, pixel_faces, charts)
    initial_edges = edge_matrices(pixel_faces)
    initial_det = np.linalg.det(initial_edges)
    inverse_input = np.linalg.inv(edge_matrices(input_pixel_faces))
    inverse_anchor = np.linalg.inv(edge_matrices(anchor_pixel_faces))
    okay, geometry, _ = geometry_check(pixel_faces, initial_det, inverse_input, inverse_anchor)
    if not okay:
        raise ValueError(f"Initial geometry violates the unchanged proposal constraints: {geometry}")
    sample_faces, bary, target = independent_training(reference, sample_count, seed)
    sample_nodes = nodes.face_nodes[sample_faces]
    offsets = np.zeros_like(nodes.positions)
    active = ~nodes.boundary.copy()
    triangles = reference.vertices[reference.faces]
    physical_areas = np.linalg.norm(np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]), axis=1)
    movable_faces = np.any(active[nodes.face_nodes], axis=1)
    states = {0: pixel_faces.copy()}
    trace: dict[str, Any] = {"version": VERSION, "training_samples": sample_count, "training_seed": seed,
                            "evaluation_samples_or_views_used_for_fitting": False,
                            "node_count": len(nodes.positions), "boundary_nodes": int(nodes.boundary.sum()),
                            "initial_interior_nodes": int(active.sum()), "maximum_offset_px": maximum_offset,
                            "initial_movable_face_count": int(movable_faces.sum()),
                            "initial_movable_physical_area_fraction": float(physical_areas[movable_faces].sum()/physical_areas.sum()),
                            "offset_weight": offset_weight, "laplacian_weight": laplacian_weight,
                            "lsmr_maximum_iterations": lsmr_iterations, "initial_geometry": geometry, "steps": []}

    def objective(delta: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
        positions = np.einsum("ni,nij->nj", bary, pixel_faces[sample_faces]+delta[sample_nodes])
        colors, gradients = sample_with_gradient(texture, positions)
        data = float(np.mean(np.sum((colors-target)**2, axis=1)))
        cost = data + offset_weight*float(np.mean(np.sum(delta**2, axis=1)))
        if len(nodes.edges):
            cost += laplacian_weight*float(np.mean(np.sum((delta[nodes.edges[:, 0]]-delta[nodes.edges[:, 1]])**2, axis=1)))
        return cost, data, colors, gradients

    for iteration in range(1, 6):
        before, data_before, colors, gradients = objective(offsets)
        step_record: dict[str, Any] = {"iteration": iteration, "objective_before": before,
                                      "training_rgb_mse_before": data_before, "attempts": [], "accepted": False}
        for attempt in range(2):
            if not np.any(active):
                step_record["no_movable_nodes"] = True
                break
            data_jacobian = rgb_jacobian(nodes, sample_faces, bary, gradients, active)
            reg, reg_rhs = regularizer(nodes, active, offsets, offset_weight, laplacian_weight)
            matrix = sparse.vstack((data_jacobian, reg), format="csr")
            rhs = np.concatenate(((target-colors).ravel()/np.sqrt(sample_count), reg_rhs))
            solution = lsmr(matrix, rhs, atol=1e-5, btol=1e-5, maxiter=lsmr_iterations)
            full_step = np.zeros_like(offsets)
            full_step[active] = solution[0].reshape(-1, 2)
            rejected_geometry = []
            accepted = False
            attempt_record = {"active_nodes": int(active.sum()), "lsmr_stop_code": int(solution[1]),
                              "lsmr_iterations": int(solution[2]), "backtracking": []}
            for exponent in range(11):
                alpha = 2.**(-exponent)
                proposal = offsets+alpha*full_step
                norm = np.linalg.norm(proposal, axis=1)
                proposal *= np.minimum(1., maximum_offset/np.maximum(norm, 1e-30))[:, None]
                proposal[nodes.boundary] = 0
                faces = pixel_faces+proposal[nodes.face_nodes]
                valid, measures, bad = geometry_check(faces, initial_det, inverse_input, inverse_anchor)
                candidate_cost = objective(proposal)[0] if valid else None
                attempt_record["backtracking"].append({"alpha": alpha, "geometry": measures,
                                                       "objective": candidate_cost})
                if valid and candidate_cost < before:
                    offsets = proposal
                    accepted = True
                    step_record["accepted"] = True
                    step_record["accepted_alpha"] = alpha
                    break
                rejected_geometry = bad.tolist()
            step_record["attempts"].append(attempt_record)
            if accepted or not rejected_geometry or attempt == 1:
                break
            frozen = np.unique(nodes.face_nodes[np.asarray(rejected_geometry)])
            frozen = frozen[active[frozen]]
            if not len(frozen):
                break
            # Preserve the current certified positions. Do not reset moving
            # vertices or relax any constraint to escape a thin-face blocker.
            active[frozen] = False
            step_record["newly_frozen_geometry_blockers"] = frozen.tolist()
        after, data_after, _, _ = objective(offsets)
        step_record.update(objective_after=after, training_rgb_mse_after=data_after,
                           maximum_offset_px=float(np.linalg.norm(offsets, axis=1).max()),
                           remaining_active_nodes=int(active.sum()))
        trace["steps"].append(step_record)
        if iteration in (1, 3, 5):
            states[iteration] = pixel_faces+offsets[nodes.face_nodes]
    trace["boundary_exactly_unchanged"] = bool(np.all(offsets[nodes.boundary] == 0))
    trace["final_geometry"] = geometry_check(states[5], initial_det, inverse_input, inverse_anchor)[1]
    return states, trace
