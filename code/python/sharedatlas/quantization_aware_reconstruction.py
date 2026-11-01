"""Generic-view RGB8 quantization optimization, isolated from evaluation views.

The unchanged pinned NVIDIA PyTorch loss is a training aid, not an atlas
baseline or a replacement for the native FLIP evaluator used for certification.
Only ordinary RGB8 textures are returned. GPU kernels accelerate development;
their device and numerical limitations are explicitly recorded.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
import cv2
import torch
import torch.nn.functional as F

from sharedatlas.paper_surface_metrics import (
    build_view_gbuffer, canonical_reference_vertices, load_obj_uv_faces,
    load_rgb_texture, render_gbuffer_signal, render_gbuffer_texture,
)
from sharedatlas.render_textured_model import bilinear_sample, diagnostic_color, load_obj


VERSION = "generic-flip-rgb8-ste-v1"
INTEGER_VERSION = "generic-flip-rgb8-integer-v2"
TEXTURE_VERSION = "texture-plane-flip-rgb8-integer-v4"
GENERIC_CAMERAS = ((0., 15.), (60., 60.), (180., 15.), (240., 60.))
OFFICIAL_COMMIT = "d3ab02a4425eb167d8a4021b382a2bafc6e6c838"
OFFICIAL_SHA256 = "bf2b83aeb2427a960abe1143d4436d48609f1cc4f256e685daa08d86cc07c4fc"
OFFICIAL_PATH = Path(__file__).resolve().parents[2] / "external" / f"flip_pytorch_{OFFICIAL_COMMIT}" / "flip_loss.py"


@dataclass(frozen=True)
class QuantizationSignal:
    """Training geometry and signal only: no evaluation samples or cameras."""
    vertices: np.ndarray
    faces: np.ndarray
    signal_vertices: np.ndarray
    source_uv_faces: np.ndarray | None = None
    source_texture: np.ndarray | None = None


def load_training_signal(mesh: Path, source_texture: Path | None = None) -> QuantizationSignal:
    vertices, faces = load_obj(mesh)
    if source_texture is None:
        signal, _ = canonical_reference_vertices(vertices, faces, None)
        return QuantizationSignal(vertices, faces, signal)
    return QuantizationSignal(vertices, faces, vertices.copy(),
                              load_obj_uv_faces(mesh, len(faces)), load_rgb_texture(source_texture))


def official_flip_loss() -> torch.nn.Module:
    if hashlib.sha256(OFFICIAL_PATH.read_bytes()).hexdigest() != OFFICIAL_SHA256:
        raise ValueError("Pinned official PyTorch FLIP source changed")
    spec = importlib.util.spec_from_file_location("_sharedatlas_pinned_nvidia_flip", OFFICIAL_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(OFFICIAL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LDRFLIPLoss()


def torch_bilinear_sample(texture: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """NCHW atlas + (B,H,W,2) normalized bottom-up UV -> sampled NCHW.

    align_corners=False exactly implements x=u*W-.5, y=(1-v)*H-.5.
    Border clamping matches the existing NumPy evaluator.
    """
    if texture.ndim != 4 or texture.shape[0] != 1 or texture.shape[1] != 3 or uv.ndim != 4 or uv.shape[-1] != 2:
        raise ValueError("Require one NCHW RGB atlas and BHWC UV coordinates")
    grid = torch.stack((2*uv[..., 0]-1, 1-2*uv[..., 1]), dim=-1)
    return F.grid_sample(texture.expand(uv.shape[0], -1, -1, -1), grid,
                         mode="bilinear", padding_mode="border", align_corners=False)


def quantize_rgb8_ste(value: torch.Tensor) -> torch.Tensor:
    bounded = value.clamp(0, 1)
    rounded = torch.round(bounded*255.)/255.
    return bounded + (rounded-bounded).detach()


def independent_surface_samples(
    signal: QuantizationSignal, uv_faces: np.ndarray, count: int, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if count <= 0:
        raise ValueError("Positive independent training sample count required")
    geometry = signal.vertices[signal.faces]
    area = np.linalg.norm(np.cross(geometry[:, 1]-geometry[:, 0], geometry[:, 2]-geometry[:, 0]), axis=1)
    if not np.all(np.isfinite(area)) or area.sum() <= 0:
        raise ValueError("Finite positive surface area required")
    rng = np.random.default_rng(seed)
    fi = np.searchsorted(np.cumsum(area), rng.random(count)*area.sum())
    root, second = np.sqrt(rng.random(count)), rng.random(count)
    bary = np.column_stack((1-root, root*(1-second), root*second))
    sampled_uv = np.einsum("ni,nij->nj", bary, uv_faces[fi])
    if signal.source_texture is not None and signal.source_uv_faces is not None:
        source_uv = np.einsum("ni,nij->nj", bary, signal.source_uv_faces[fi])
        colors = bilinear_sample(signal.source_texture, source_uv)
    else:
        positions = np.einsum("ni,nij->nj", bary, signal.signal_vertices[signal.faces[fi]])
        low = signal.signal_vertices.min(axis=0)
        colors = diagnostic_color(positions, low, np.maximum(signal.signal_vertices.max(axis=0)-low, 1e-12))
    return sampled_uv, colors


def generic_training_views(signal: QuantizationSignal, uv_faces: np.ndarray, size: int) -> dict[str, np.ndarray]:
    if size <= 0:
        raise ValueError("Positive training image size required")
    uv_images, lights, masks, references = [], [], [], []
    for azimuth, elevation in GENERIC_CAMERAS:
        gbuffer = build_view_gbuffer(signal.vertices, signal.faces, size, azimuth, elevation)
        mask = gbuffer.face_indices >= 0
        uv_image = np.zeros((size, size, 2), dtype=np.float64)
        uv_image[mask] = np.einsum("ni,nij->nj", gbuffer.barycentrics[mask], uv_faces[gbuffer.face_indices[mask]])
        if signal.source_texture is not None and signal.source_uv_faces is not None:
            reference = render_gbuffer_texture(gbuffer, signal.source_uv_faces, signal.source_texture)
        else:
            reference = render_gbuffer_signal(gbuffer, signal.signal_vertices, signal.faces)
        uv_images.append(uv_image)
        lights.append(gbuffer.lighting)
        masks.append(mask)
        references.append(reference)
    return {"uv": np.asarray(uv_images), "light": np.asarray(lights),
            "mask": np.asarray(masks), "reference": np.asarray(references)}


def train_rgb8_quantization(
    signal: QuantizationSignal, uv_faces: np.ndarray, initial_rgb8: np.ndarray,
    *, device: str = "cuda:0", steps: int = 200, checkpoints: tuple[int, ...] = (0, 50, 100, 200),
    learning_rate: float = 1./(255.*8.), training_size: int = 256,
    surface_samples: int = 131072, training_seed: int = 2026102907,
    surface_weight: float = 512., prior_weight: float = 1., pixels_per_degree: float = 67.,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    requested = sorted(set((0, steps, *checkpoints)))
    if (steps <= 0 or any(s < 0 or s > steps for s in requested)
            or not np.isfinite(learning_rate) or learning_rate <= 0
            or not np.isfinite(surface_weight) or surface_weight < 0
            or not np.isfinite(prior_weight) or prior_weight < 0
            or not np.isfinite(pixels_per_degree) or pixels_per_degree <= 0):
        raise ValueError("Invalid predeclared quantization training settings")
    cuda = torch.device(device)
    if cuda.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Unmodified official PyTorch FLIP requires CUDA; this is not a CPU implementation")
    initial = np.asarray(initial_rgb8, dtype=np.float64)
    if initial.ndim != 3 or initial.shape[-1] != 3 or not np.all(np.isfinite(initial)) or np.any((initial < 0)|(initial > 1)):
        raise ValueError("Initial texture must contain finite RGB in [0,1]")
    if np.max(np.abs(initial*255-np.rint(initial*255))) > 1e-8:
        raise ValueError("This version starts from an explicit RGB8 initializer")
    uv_faces = np.asarray(uv_faces, dtype=np.float64)
    if uv_faces.shape != (len(signal.faces), 3, 2) or not np.all(np.isfinite(uv_faces)):
        raise ValueError("UVs must correspond to every training geometry face")
    views = generic_training_views(signal, uv_faces, training_size)
    sample_uv, sample_target = independent_surface_samples(signal, uv_faces, surface_samples, training_seed)
    with torch.cuda.device(cuda):
        torch.manual_seed(training_seed)
        torch.cuda.manual_seed_all(training_seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.cuda.reset_peak_memory_stats(cuda)
        torch.cuda.synchronize(cuda)
        started = time.perf_counter()
        def tensor(value):
            return torch.as_tensor(value, device=cuda, dtype=torch.float32)
        prior = tensor(initial).permute(2, 0, 1).unsqueeze(0).contiguous()
        parameter = torch.nn.Parameter(prior.clone())
        view_uv = tensor(views["uv"])
        light = tensor(views["light"]).unsqueeze(1)
        mask = torch.as_tensor(views["mask"], device=cuda).unsqueeze(1)
        reference = tensor(views["reference"]).permute(0, 3, 1, 2).contiguous()
        background = tensor([.94, .95, .97]).reshape(1, 3, 1, 1)
        surface_uv = tensor(sample_uv).reshape(1, 1, surface_samples, 2)
        surface_target = tensor(sample_target).T.reshape(1, 3, 1, surface_samples)
        loss_function = official_flip_loss()
        optimizer = torch.optim.Adam([parameter], lr=learning_rate)
        trace, saved = [], {}
        best_loss, best_step, best_texture = float("inf"), None, None
        for step in range(steps+1):
            optimizer.zero_grad(set_to_none=True)
            quantized = quantize_rgb8_ste(parameter)
            rendered = torch.where(mask, (torch_bilinear_sample(quantized, view_uv)*light).clamp(0, 1), background)
            flip = loss_function(rendered.contiguous(), reference, pixels_per_degree=pixels_per_degree)
            mse = (torch_bilinear_sample(quantized, surface_uv)-surface_target).square().mean()
            prior_mse = (quantized-prior).square().mean()
            objective = flip + surface_weight*mse + prior_weight*prior_mse
            numbers = {"step": step, "training_objective": float(objective.detach()),
                       "generic_flip": float(flip.detach()), "independent_surface_mse": float(mse.detach()),
                       "prior_mse": float(prior_mse.detach())}
            if not all(np.isfinite(v) for v in numbers.values()):
                raise RuntimeError(f"Nonfinite training objective at step {step}")
            trace.append(numbers)
            improved = numbers["training_objective"] < best_loss
            if step in requested or improved:
                rgb8 = np.rint(quantized.detach().squeeze(0).permute(1, 2, 0).cpu().numpy()*255).astype(np.uint8)
                if step in requested:
                    saved[step] = {"step": step, "rgb8": rgb8, "training": numbers}
                if improved:
                    best_loss, best_step, best_texture = numbers["training_objective"], step, rgb8
            if progress and (step % 25 == 0 or step == steps):
                progress(numbers)
            if step == steps:
                break
            objective.backward()
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f"Nonfinite gradient at step {step}; no silent repair applied")
            optimizer.step()
            with torch.no_grad():
                parameter.clamp_(0, 1)
        if best_step not in saved:
            saved[best_step] = {"step": best_step, "rgb8": best_texture, "training": trace[best_step]}
        torch.cuda.synchronize(cuda)
        stats = {"version": VERSION, "device": str(cuda), "device_name": torch.cuda.get_device_name(cuda),
            "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
            "official_flip_commit": OFFICIAL_COMMIT, "official_flip_sha256": OFFICIAL_SHA256,
            "training_cameras": GENERIC_CAMERAS, "training_render_size": training_size,
            "training_surface_samples": surface_samples, "training_seed": training_seed,
            "pixels_per_degree": pixels_per_degree, "steps": steps, "learning_rate": learning_rate,
            "surface_weight": surface_weight, "prior_weight": prior_weight,
            "predeclared_checkpoints": requested, "best_training_step": best_step,
            "checkpoint_selection": "Fixed steps plus minimum generic training objective; no evaluation metrics used",
            "evaluation_samples_or_cameras_used_for_fitting": False,
            "gpu_development_acceleration": True, "tf32_enabled": False,
            "cuda_grid_sample_backward_may_be_nondeterministic": True,
            "training_wall_seconds": time.perf_counter()-started,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(cuda),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(cuda),
            "stored_representation": "ordinary RGB8 PNG", "trace": trace}
    return [saved[key] for key in sorted(saved)], stats


def train_rgb8_integer_descent(
    signal: QuantizationSignal, uv_faces: np.ndarray, initial_rgb8: np.ndarray,
    *, device: str = "cuda:0", steps: int = 256, checkpoints: tuple[int, ...] = (0, 64, 128, 192, 256),
    training_size: int = 256, surface_samples: int = 524288, training_seed: int = 2026102907,
    surface_weight: float = 512., prior_weight: float = 1., pixels_per_degree: float = 67.,
    progress: Callable[[dict[str, Any]], None] | None = None,
    texture_target: np.ndarray | None = None, active_mask: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Exact RGB8 coordinate proposals with measured-loss acceptance.

    Gradients rank +/-1 LSB proposals, but never substitute for their actual
    quantized objective. A 4x4 color-class cycle reduces simultaneous coupling;
    batches 256/64/16/1 are tried in that order. Rejections leave bytes intact.
    No evaluation camera, sample, metric, or external atlas is consulted.
    """
    requested = sorted(set((0, steps, *checkpoints)))
    if (steps <= 0 or any(s < 0 or s > steps for s in requested)
            or not np.isfinite(surface_weight) or surface_weight < 0
            or not np.isfinite(prior_weight) or prior_weight < 0):
        raise ValueError("Invalid predeclared integer-descent settings")
    cuda = torch.device(device)
    if cuda.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Unmodified official PyTorch FLIP requires CUDA")
    initial = np.asarray(initial_rgb8, dtype=np.float64)
    if (initial.ndim != 3 or initial.shape[-1] != 3 or not np.all(np.isfinite(initial))
            or np.any((initial < 0)|(initial > 1))
            or np.max(np.abs(initial*255-np.rint(initial*255))) > 1e-8):
        raise ValueError("Initial texture must be finite RGB8 in [0,1]")
    uv_faces = np.asarray(uv_faces, dtype=np.float64)
    if uv_faces.shape != (len(signal.faces), 3, 2) or not np.all(np.isfinite(uv_faces)):
        raise ValueError("UVs must correspond to every training geometry face")
    texture_domain = texture_target is not None
    if texture_domain:
        texture_target = np.asarray(texture_target, dtype=np.float64)
        active_mask = np.asarray(active_mask, dtype=bool)
        if (texture_target.shape != initial.shape or active_mask.shape != initial.shape[:2]
                or not np.all(np.isfinite(texture_target)) or np.any((texture_target < 0)|(texture_target > 1))
                or not np.any(active_mask)):
            raise ValueError("Finite float RGB target and nonempty geometry footprint required")
        texture_target = np.where(active_mask[..., None], texture_target, initial)
        views = None
    else:
        if active_mask is not None:
            raise ValueError("Active mask is specific to the declared texture-plane target")
        views = generic_training_views(signal, uv_faces, training_size)
    sample_uv, sample_target = independent_surface_samples(signal, uv_faces, surface_samples, training_seed)
    with torch.cuda.device(cuda):
        torch.manual_seed(training_seed)
        torch.cuda.manual_seed_all(training_seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.cuda.reset_peak_memory_stats(cuda)
        torch.cuda.synchronize(cuda)
        started = time.perf_counter()

        def tensor(value):
            return torch.as_tensor(value, device=cuda, dtype=torch.float32)

        current = torch.as_tensor(np.rint(initial*255).astype(np.uint8), device=cuda).permute(2, 0, 1)[None].contiguous()
        prior = current.float()/255.
        if texture_domain:
            reference = tensor(texture_target).permute(2, 0, 1)[None].contiguous()
            allowed = torch.as_tensor(np.tile(active_mask.reshape(-1), 3), device=cuda)
        else:
            view_uv = tensor(views["uv"])
            light = tensor(views["light"]).unsqueeze(1)
            mask = torch.as_tensor(views["mask"], device=cuda).unsqueeze(1)
            reference = tensor(views["reference"]).permute(0, 3, 1, 2).contiguous()
            background = tensor([.94, .95, .97]).reshape(1, 3, 1, 1)
            allowed = torch.ones(current.numel(), device=cuda, dtype=torch.bool)
        surface_uv = tensor(sample_uv).reshape(1, 1, surface_samples, 2)
        surface_target = tensor(sample_target).T.reshape(1, 3, 1, surface_samples)
        loss_function = official_flip_loss()
        height, width = initial.shape[:2]
        yy, xx = np.divmod(np.arange(width*height), width)
        classes = torch.as_tensor(np.tile((xx % 4)+4*(yy % 4), 3), device=cuda)

        def evaluate(value):
            rendered = value if texture_domain else torch.where(mask, (torch_bilinear_sample(value, view_uv)*light).clamp(0, 1), background)
            flip = loss_function(rendered.contiguous(), reference, pixels_per_degree=pixels_per_degree)
            mse = (torch_bilinear_sample(value, surface_uv)-surface_target).square().mean()
            prior_mse = (value-prior).square().mean()
            objective = flip+surface_weight*mse+prior_weight*prior_mse
            numbers = {"training_objective": float(objective.detach()),
                       "texture_plane_flip" if texture_domain else "generic_flip": float(flip.detach()),
                       "independent_surface_mse": float(mse.detach()), "prior_mse": float(prior_mse.detach())}
            if not all(np.isfinite(v) for v in numbers.values()):
                raise RuntimeError("Nonfinite exact RGB8 training objective")
            return objective, numbers

        def snapshot(step, numbers):
            return {"step": step, "rgb8": current[0].permute(1, 2, 0).cpu().numpy().copy(), "training": {"step": step, **numbers}}

        with torch.no_grad():
            _, current_numbers = evaluate(current.float()/255.)
        trace = [{"step": 0, "accepted": False, "attempts": [], **current_numbers}]
        saved = {0: snapshot(0, current_numbers)}
        best_step, unchanged_steps, accepted_steps, final_step = 0, 0, 0, 0
        stop_reason = "predeclared_step_budget"
        if progress:
            progress(trace[0])
        for step in range(1, steps+1):
            value = (current.float()/255.).requires_grad_()
            objective, measured_current = evaluate(value)
            objective.backward()
            gradient = value.grad.detach().reshape(-1)
            if not torch.isfinite(gradient).all():
                raise RuntimeError(f"Nonfinite integer-descent gradient at step {step}")
            color = (step-1) % 16
            flat = current.reshape(-1)
            movable = ((gradient < 0)&(flat < 255)) | ((gradient > 0)&(flat > 0))
            eligible = torch.nonzero((classes == color)&movable&allowed).flatten()
            # Stable ties use ascending flattened channel/pixel index.
            ordering = torch.argsort(gradient[eligible].abs(), descending=True, stable=True)
            ranked = eligible[ordering[:256]]
            attempts, accepted = [], False
            tried_counts = set()
            for limit in (256, 64, 16, 1):
                count = min(limit, len(ranked))
                if count == 0 or count in tried_counts:
                    continue
                tried_counts.add(count)
                indices = ranked[:count]
                proposal = current.clone()
                proposal_flat = proposal.reshape(-1)
                direction = torch.where(gradient[indices] < 0, 1, -1)
                proposal_flat[indices] = (flat[indices].to(torch.int16)+direction).to(torch.uint8)
                with torch.no_grad():
                    _, proposed_numbers = evaluate(proposal.float()/255.)
                accept = proposed_numbers["training_objective"] < measured_current["training_objective"]-1e-12
                attempts.append({"batch_size": count, **proposed_numbers, "accepted": accept})
                if accept:
                    current, current_numbers = proposal, proposed_numbers
                    best_step, accepted_steps, unchanged_steps = step, accepted_steps+1, 0
                    accepted = True
                    break
            if not accepted:
                current_numbers = measured_current
                unchanged_steps += 1
            final_step = step
            record = {"step": step, "color_class": color, "accepted": accepted,
                      "consecutive_unchanged_classes": unchanged_steps, "attempts": attempts, **current_numbers}
            trace.append(record)
            if step in requested:
                saved[step] = snapshot(step, current_numbers)
            if progress and (step % 16 == 0 or step == steps):
                progress({k:v for k,v in record.items() if k != "attempts"})
            if unchanged_steps >= 32:
                stop_reason = "two_complete_16_class_cycles_without_training_improvement"
                break
        if best_step not in saved:
            saved[best_step] = snapshot(best_step, current_numbers)
        torch.cuda.synchronize(cuda)
        statistics = {"version": TEXTURE_VERSION if texture_domain else INTEGER_VERSION,
            "device": str(cuda), "device_name": torch.cuda.get_device_name(cuda),
            "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
            "official_flip_commit": OFFICIAL_COMMIT, "official_flip_sha256": OFFICIAL_SHA256,
            "training_cameras": () if texture_domain else GENERIC_CAMERAS,
            "training_render_size": None if texture_domain else training_size,
            "loss_domain": "texture-plane" if texture_domain else "generic-views",
            "float_target_is_construction_only": texture_domain,
            "active_texels": int(np.count_nonzero(active_mask)) if texture_domain else None,
            "training_surface_samples": surface_samples, "training_seed": training_seed,
            "pixels_per_degree": pixels_per_degree, "steps": steps, "executed_steps": final_step,
            "surface_weight": surface_weight, "prior_weight": prior_weight,
            "integer_candidate_batches": [256,64,16,1], "spatial_color_classes": [4,4],
            "acceptance": "Exact quantized training objective must decrease by more than 1e-12",
            "accepted_steps": accepted_steps, "stop_reason": stop_reason,
            "predeclared_checkpoints": requested,
            "unreached_declared_checkpoints": [s for s in requested if s > final_step],
            "best_training_step": best_step,
            "checkpoint_selection": "Fixed steps plus monotonic training-best RGB8; no evaluation metrics used",
            "evaluation_samples_or_cameras_used_for_fitting": False,
            "gpu_development_acceleration": True, "tf32_enabled": False,
            "cuda_grid_sample_backward_may_be_nondeterministic": True,
            "training_wall_seconds": time.perf_counter()-started,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(cuda),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(cuda),
            "stored_representation": "ordinary RGB8 PNG", "trace": trace}
    return [saved[key] for key in sorted(saved)], statistics


def texture_footprint_mask(uv_faces: np.ndarray, width: int, height: int, padding: int = 2) -> np.ndarray:
    """Closed bilinear sampling support of UV triangles, plus a pixel gutter.

    A texel contributes wherever its unit-radius square meets a triangle in
    pixel-center coordinates. Triangle/box separating axes cover thin faces
    without depending on random samples or a camera rasterization.
    """
    triangles = np.asarray(uv_faces, dtype=np.float64)
    if (triangles.ndim != 3 or triangles.shape[1:] != (3, 2)
            or not np.all(np.isfinite(triangles)) or width <= 0 or height <= 0 or padding < 0):
        raise ValueError("Finite UV triangles and positive dimensions required")
    pixel = triangles*np.asarray((width, height))
    pixel[..., 0] -= .5
    pixel[..., 1] = height-pixel[..., 1]-.5
    active = np.zeros((height, width), dtype=np.uint8)
    for triangle in pixel:
        low = np.maximum(np.ceil(triangle.min(axis=0)-1).astype(int), 0)
        high = np.minimum(np.floor(triangle.max(axis=0)+1).astype(int), (width-1, height-1))
        if np.any(low > high):
            continue
        yy, xx = np.mgrid[low[1]:high[1]+1, low[0]:high[0]+1]
        centers = np.stack((xx, yy), axis=-1)
        intersects = np.ones(xx.shape, dtype=bool)
        for edge in np.roll(triangle, -1, axis=0)-triangle:
            axis = np.asarray((-edge[1], edge[0]))
            projection = triangle@axis
            center_projection = centers@axis
            radius = np.sum(np.abs(axis))
            intersects &= ((center_projection+radius >= projection.min()-1e-12)
                           & (center_projection-radius <= projection.max()+1e-12))
        active[low[1]:high[1]+1, low[0]:high[0]+1] |= intersects.astype(np.uint8)
    if padding:
        active = cv2.dilate(active, np.ones((2*padding+1, 2*padding+1), dtype=np.uint8))
    return active.astype(bool)


def train_rgb8_texture_plane(
    signal: QuantizationSignal, uv_faces: np.ndarray, initial_rgb8: np.ndarray,
    float_target: np.ndarray, *, padding: int = 2, **options,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Camera-free exact RGB8 quantization of an independent float LS target."""
    height, width = np.asarray(initial_rgb8).shape[:2]
    active = texture_footprint_mask(uv_faces, width, height, padding)
    return train_rgb8_integer_descent(signal, uv_faces, initial_rgb8,
        texture_target=float_target, active_mask=active, **options)
