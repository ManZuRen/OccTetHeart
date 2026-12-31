import math
from functools import lru_cache
from typing import Optional, Sequence

import torch
from torch.nn.functional import linear
from torch.utils.checkpoint import checkpoint

_CHECKPOINT_PAIR_VOXELS = 32 * 1024 * 1024

from gaussian_renderer.volume_grid import (
    _parse_block_size_zyx,
    _parse_grid_origin_xyz,
    _parse_spacing_xyz,
    _volume_shape_to_size_xyz,
)


def _resolve_soft_boundary_width(
    alpha: float,
    boundary_thresh: float,
    soft_boundary_width: Optional[float],
) -> float:
    if soft_boundary_width is not None:
        if soft_boundary_width < 0.0:
            raise ValueError("soft_boundary_width must be non-negative.")
        return float(soft_boundary_width)
    safe_alpha = max(float(alpha), 1e-8)
    safe_thresh = min(max(float(boundary_thresh), 1e-8), 0.499999)
    return float(math.log((1.0 - safe_thresh) / safe_thresh) / safe_alpha)


@torch.no_grad()
def _candidate_bounds(cell_vertices, alpha, halfspace_bias, boundary_thresh, soft_boundary_width, adaptive_support):
    lo = cell_vertices.amin(dim=1)
    hi = cell_vertices.amax(dim=1)
    if not adaptive_support:
        # Compatibility with published experiments, including the old scalar heuristic.
        width = _resolve_soft_boundary_width(alpha, boundary_thresh, soft_boundary_width)
        return lo - width, hi + width, width

    if soft_boundary_width not in (None, 0.0):
        raise ValueError("Choose adaptive support or a fixed expansion width, not both.")
    if not 0.0 < boundary_thresh < 0.5:
        raise ValueError("Adaptive support requires 0 < boundary_thresh < 0.5.")
    # For nondegenerate cells the normalized halfspaces are barycentric coordinates.
    # Product >= eps requires each coordinate >= -k. The expanded simplex then has
    # vertices (1+4k)*v_i - k*sum(v_j). This bounds individual (ungated) contributions.
    k = max(0.0, halfspace_bias + math.log((1.0 - boundary_thresh) / boundary_thresh) / alpha)
    pad_lo = k * (cell_vertices - lo[:, None]).sum(dim=1)
    pad_hi = k * (hi[:, None] - cell_vertices).sum(dim=1)
    width = float(torch.maximum(pad_lo, pad_hi).amax()) if lo.numel() else 0.0
    return lo - pad_lo, hi + pad_hi, width


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _face_ids(device):
    return torch.tensor([[1,2,3], [0,3,2], [0,1,3], [0,2,1]], device=device, dtype=torch.long)


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _grid_constants(device, dtype, shape, tile):
    # Immutable per-grid tensors. Avoid synchronous CPU-to-GPU copies in each step.
    size = _volume_shape_to_size_xyz(shape, device=device)
    block = torch.tensor(tile[::-1], device=device, dtype=torch.long)
    return size, block, block.to(dtype)


def _build_tetra_halfspaces(cell_vertices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    face_vertex_ids = _face_ids(cell_vertices.device)
    face_vertices = cell_vertices[:, face_vertex_ids]
    face_origins = face_vertices[:, :, 0, :]
    edge_ab = face_vertices[:, :, 1, :] - face_origins
    edge_ac = face_vertices[:, :, 2, :] - face_origins
    raw_normals = torch.cross(edge_ab, edge_ac, dim=-1)

    opposite_vertices = cell_vertices
    direction_to_inside = opposite_vertices - face_origins
    orientation_sign = torch.where(
        (raw_normals * direction_to_inside).sum(dim=-1, keepdim=True) >= 0.0,
        torch.ones_like(raw_normals[..., :1]),
        -torch.ones_like(raw_normals[..., :1]),
    )
    inward_normals = raw_normals * orientation_sign
    inward_normals = inward_normals / torch.clamp_min(inward_normals.norm(dim=-1, keepdim=True), 1e-12)
    face_scale = torch.sum(direction_to_inside * inward_normals, dim=-1, keepdim=True)
    face_scale = torch.clamp_min(face_scale, 1e-12)
    return face_origins, inward_normals, face_scale


def _accumulate_block_tetra_contrib(
    points_xyz: torch.Tensor,
    face_origins: torch.Tensor,
    inward_normals: torch.Tensor,
    face_scale: torch.Tensor,
    alpha: float,
    halfspace_bias: float,
    opacities: Optional[torch.Tensor],
    multiply_opacity: bool,
    mode: str,
    tetra_chunk_size: int,
    global_gate_thresh: Optional[float],
    global_gate_steepness: float,
) -> torch.Tensor:
    num_points = points_xyz.shape[0]
    dtype = points_xyz.dtype
    device = points_xyz.device

    if mode in {"sum", "sum_clip"}:
        accum = torch.zeros((num_points,), device=device, dtype=dtype)
    elif mode in {"max", "bin"}:
        accum = torch.zeros((num_points,), device=device, dtype=dtype)
    elif mode == "prob_union":
        accum = torch.ones((num_points,), device=device, dtype=dtype)
    else:
        raise ValueError(f"Unsupported tetra occupancy mode: {mode}")

    for start in range(0, face_origins.shape[0], tetra_chunk_size):
        stop = min(start + tetra_chunk_size, face_origins.shape[0])
        chunk_origins = face_origins[start:stop]
        chunk_normals = inward_normals[start:stop]
        chunk_face_scale = face_scale[start:stop]

        halfspaces = torch.sum(
            (points_xyz.unsqueeze(0).unsqueeze(2) - chunk_origins[:, None, :, :]) * chunk_normals[:, None, :, :],
            dim=-1,
        )
        halfspaces = halfspaces / chunk_face_scale[:, None, :, 0]
        contrib = torch.sigmoid(float(alpha) * (halfspaces + float(halfspace_bias))).prod(dim=-1)

        if multiply_opacity and opacities is not None:
            contrib = contrib * opacities[start:stop, 0][:, None]

        if mode in {"sum", "sum_clip"}:
            accum = accum + contrib.sum(dim=0)
        elif mode in {"max", "bin"}:
            accum = torch.maximum(accum, contrib.max(dim=0).values)
        else:
            accum = accum * torch.prod(torch.clamp(1.0 - contrib, 0.0, 1.0), dim=0)

    if mode == "sum_clip":
        accum = torch.clamp(accum, 0.0, 1.0)
    elif mode == "bin":
        accum = (accum >= 0.5).to(dtype)
    elif mode == "prob_union":
        accum = 1.0 - accum

    if global_gate_thresh is not None:
        accum = torch.sigmoid(float(global_gate_steepness) * (accum - float(global_gate_thresh)))
    return accum


@lru_cache(maxsize=16)
@torch.inference_mode(False)
def _tile_offsets(device, dtype, block_shape):
    bz, by, bx = block_shape
    dz, dy, dx = torch.meshgrid(
        torch.arange(bz, device=device, dtype=dtype),
        torch.arange(by, device=device, dtype=dtype),
        torch.arange(bx, device=device, dtype=dtype), indexing="ij",
    )
    return torch.stack((dx, dy, dz), dim=-1).reshape(-1, 3)


def _parallel_block_values(
    face_origins, inward_normals, face_scale, opacities, sorted_block_ids,
    sorted_tetra_ids, grid_shape, block_shape,
    volume_shape, origin, spacing, alpha, bias, mode, multiply_opacity,
    global_gate_thresh, global_gate_steepness, pair_batch_size, max_pair_voxels, active_only=False, backend="batched",
):
    """Packed (block, tetrahedron) assignments. Each GPU batch spans many blocks.

    Segment-reduce preserves the existing aggregation, without padding the
    candidate tetrahedron axis. A block may cross pair batches; combine its
    partial reductions before clipping/gating. Pad only edge-block voxels.
    """
    gz, gy, gx = grid_shape
    bz, by, bx = block_shape
    device, dtype = face_origins.device, face_origins.dtype
    tile_points = bz * by * bx
    if tile_points > max_pair_voxels:
        raise ValueError("A single block exceeds max_pair_voxels; reduce block size or increase the budget.")
    pair_batch_size = min(pair_batch_size, max_pair_voxels // tile_points)
    relative = _tile_offsets(device, dtype, block_shape) * spacing
    _, _, block_size_xyz = _grid_constants(device, dtype, volume_shape, block_shape)
    num_pairs = sorted_tetra_ids.numel()
    reduction = {"sum": "sum", "sum_clip": "sum", "max": "max", "bin": "max",
                 "prob_union": "prod"}[mode]

    def reduce_pairs(orig, normals, scales, pair_origins, counts, opacity, owner=None):
        # (x-o)·n = (x-block_origin)·n + (block_origin-o)·n.
        # GEMM avoids allocating [pairs, voxels, 4, 3], and evaluates all
        # candidate pairs in this batch together.
        intercept = ((pair_origins[:, None, :] - orig) * normals).sum(-1)
        if backend in ("cuda_fused","cuda_tile"):
            from occtetheart.cuda_occupancy import product
            rows = torch.cat((normals, intercept.unsqueeze(-1), scales), -1).reshape(-1, 20)
            return product(rows, relative, counts, alpha, bias, fused=True, owner=owner)
        signed = linear(relative, normals.reshape(-1, 3)).reshape(
            tile_points, -1, 4).permute(1, 0, 2)
        h = (signed + intercept[:, None, :]) / scales[:, None, :, 0]
        value = torch.sigmoid(float(alpha) * (h + float(bias))).prod(dim=-1)
        if multiply_opacity and opacity is not None:
            value = value * opacity[:, 0, None]
        if mode == "prob_union":
            value = (1 - value).clamp(0, 1)
        if backend == "cuda_prod":
            from occtetheart.cuda_occupancy import product
            return product(value, relative, counts)
        return torch.segment_reduce(value, reduction, lengths=counts, axis=0, unsafe=True)

    # Save only small geometry/segment metadata for large renders; recompute
    # pair occupancy during backward instead of saving all pair-voxel tensors.
    use_checkpoint = backend not in ("cuda_fused","cuda_tile") and torch.is_grad_enabled() and num_pairs * tile_points > _CHECKPOINT_PAIR_VOXELS
    partial_ids, partial_values = [], []
    for start in range(0, num_pairs, pair_batch_size):
        ids = sorted_tetra_ids[start:start + pair_batch_size]
        bids = sorted_block_ids[start:start + pair_batch_size]
        xyz = torch.stack((bids % gx, (bids // gx) % gy, bids // (gx * gy)), dim=-1)
        pair_origins = origin + xyz.to(dtype) * block_size_xyz * spacing
        owner = None
        if backend == "cuda_tile":
            block_ids, owner, counts = torch.unique_consecutive(bids, return_inverse=True, return_counts=True)
        else:
            block_ids, counts = torch.unique_consecutive(bids, return_counts=True)
        arguments = (face_origins[ids], inward_normals[ids], face_scale[ids], pair_origins,
                     counts, None if opacities is None else opacities[ids], owner)
        if use_checkpoint:
            values = checkpoint(reduce_pairs, *arguments, use_reentrant=False, preserve_rng_state=False)
        else:
            values = reduce_pairs(*arguments)
        partial_ids.append(block_ids)
        partial_values.append(values)

    # Candidate pairs were sorted by block ID; all chunks preserve that order.
    # A second segmented reduction merges a block split across pair batches.
    if len(partial_values) == 1:
        unique_block_ids = partial_ids[0]
        merged = partial_values[0]
    else:
        unique_block_ids, lengths = torch.unique_consecutive(torch.cat(partial_ids), return_counts=True)
        merged = torch.segment_reduce(torch.cat(partial_values), reduction, lengths=lengths,
                                      axis=0, unsafe=True)
    if mode == "sum_clip":
        merged = merged.clamp(0, 1)
    elif mode == "prob_union":
        merged = 1 - merged
    elif mode == "bin":
        merged = (merged >= .5).to(dtype)
    elif mode == "max":
        merged = merged.clamp_min(0)
    if global_gate_thresh is not None:
        merged = torch.sigmoid(float(global_gate_steepness) * (merged - float(global_gate_thresh)))

    if active_only:
        return merged, len(partial_values), pair_batch_size, use_checkpoint, unique_block_ids
    blocks = merged.new_zeros((gz * gy * gx, tile_points)).index_copy(0, unique_block_ids, merged)
    # The block layout has no overlapping addresses or atomic writes.
    z, y, x = volume_shape
    volume = blocks.reshape(gz, gy, gx, bz, by, bx).permute(0, 3, 1, 4, 2, 5).reshape(
        gz * bz, gy * by, gx * bx)[:z, :y, :x]
    return volume, len(partial_values), pair_batch_size, use_checkpoint, unique_block_ids


def render_occ_volume_from_tetrahedra(
    vertices: torch.Tensor,
    cells: torch.Tensor,
    volume_shape_zyx: Sequence[int],
    voxel_spacing_xyz: Sequence[float],
    grid_origin_xyz: Optional[Sequence[float]] = None,
    opacities: Optional[torch.Tensor] = None,
    alpha: float = 32.0,
    halfspace_bias: float = 0.05,
    mode: str = "prob_union",
    multiply_opacity: bool = False,
    block_size: Sequence[int] = (8, 8, 8),
    tetra_chunk_size: int = 128,
    boundary_thresh: float = 1e-4,
    soft_boundary_width: Optional[float] = None,
    global_gate_thresh: Optional[float] = None,
    global_gate_steepness: float = 50.0,
    adaptive_support: bool = False,
    block_pair_batch_size: Optional[int] = None,
    max_pair_voxels: int = 4194304,
    occupancy_backend: str = "batched",
    active_only: bool = False,
    allowed_block_mask: Optional[torch.Tensor] = None,
) -> dict:
    if allowed_block_mask is not None and not active_only:
        raise ValueError("Block selection requires active rendering")
    if active_only and occupancy_backend == "serial":
        raise ValueError("Active tiles require batched rendering")
    if vertices.ndim != 2 or vertices.shape[-1] != 3:
        raise ValueError("vertices must have shape [N, 3].")
    if cells.ndim != 2 or cells.shape[-1] != 4:
        raise ValueError("cells must have shape [T, 4].")
    if tetra_chunk_size <= 0:
        raise ValueError("tetra_chunk_size must be positive.")
    if occupancy_backend not in {"batched", "serial", "cuda_prod", "cuda_fused", "cuda_tile"}:
        raise ValueError(f"Unknown occupancy backend {occupancy_backend}")
    if occupancy_backend in {"cuda_prod", "cuda_fused", "cuda_tile"}:
        if not vertices.is_cuda or vertices.dtype != torch.float32 or mode != "prob_union" or multiply_opacity:
            raise ValueError("CUDA occupancy needs CUDA float32, prob_union and no opacity multiplier")
    if mode not in {"sum","sum_clip","max","bin","prob_union"}:
        raise ValueError(f"Unsupported tetra occupancy mode: {mode}")
    pair_batch_size = tetra_chunk_size * 4 if block_pair_batch_size is None else int(block_pair_batch_size)
    if pair_batch_size <= 0 or max_pair_voxels <= 0:
        raise ValueError("Pair batch size and pair-voxel budget must be positive.")
    if float(alpha) <= 0.0:
        raise ValueError("alpha must be positive.")

    device = vertices.device
    dtype = vertices.dtype
    spacing_xyz = _parse_spacing_xyz(voxel_spacing_xyz, device=device, dtype=dtype)
    origin_xyz = _parse_grid_origin_xyz(grid_origin_xyz, device=device, dtype=dtype)
    block_size_z, block_size_y, block_size_x = _parse_block_size_zyx(block_size)
    # A dimension smaller than a tile already had exactly one block.
    block_size_z, block_size_y, block_size_x = [
        min(int(n), b) for n, b in zip(volume_shape_zyx, (block_size_z, block_size_y, block_size_x))]
    size_xyz, block_size_xyz, _ = _grid_constants(device, dtype, tuple(map(int, volume_shape_zyx)), (block_size_z, block_size_y, block_size_x))
    grid_shape_z, grid_shape_y, grid_shape_x = (
        (int(n) + b - 1) // b
        for n, b in zip(volume_shape_zyx, (block_size_z, block_size_y, block_size_x))
    )

    cell_vertices = vertices[cells]
    face_origins, inward_normals, face_scale = _build_tetra_halfspaces(cell_vertices)
    bbox_min_xyz, bbox_max_xyz, effective_soft_width = _candidate_bounds(
        cell_vertices, alpha, halfspace_bias, boundary_thresh, soft_boundary_width, adaptive_support
    )
    bbox_min_idx_xyz = torch.floor((bbox_min_xyz - origin_xyz) / spacing_xyz).to(torch.long)
    bbox_max_idx_xyz = torch.ceil((bbox_max_xyz - origin_xyz) / spacing_xyz).to(torch.long)
    bbox_min_idx_xyz = torch.maximum(bbox_min_idx_xyz, torch.zeros_like(bbox_min_idx_xyz))
    bbox_max_idx_xyz = torch.minimum(bbox_max_idx_xyz, (size_xyz - 1).unsqueeze(0))

    active_mask = torch.all(bbox_min_idx_xyz <= bbox_max_idx_xyz, dim=1)
    # Packed training does not need visibility indices. Keep the original
    # tetrahedron order and assign zero pairs to cells outside the volume.
    compact = active_only and occupancy_backend == "cuda_tile"
    selected_indices = (torch.empty(0, device=device, dtype=torch.long) if compact else
                        torch.nonzero(active_mask, as_tuple=False).squeeze(-1))
    if active_only and not compact and selected_indices.numel() == 0:
        return {"render": vertices.new_zeros((0,block_size_z*block_size_y*block_size_x)),
                "block_ids": selected_indices, "stats": {"num_active_tetrahedra": 0,
                "num_nonempty_blocks": 0, "num_block_assignments": 0, "pair_voxels": 0,
                "num_pair_batches": 0, "checkpoint_pair_batches": False}}
    if occupancy_backend == "serial" or (not compact and selected_indices.numel() == 0):
        volume = vertices.new_zeros(tuple(map(int, volume_shape_zyx)))

    if not compact and selected_indices.numel() == 0:
        visibility = torch.zeros((cells.shape[0],), dtype=torch.bool, device=device)
        return {
            "render": volume.unsqueeze(0),
            "visibility_filter": visibility,
            "selected_indices": selected_indices,
            "radii": torch.zeros((0,), dtype=torch.int32, device=device),
            "stats": {
                "num_tetrahedra": int(cells.shape[0]),
                "num_active_tetrahedra": 0,
                "num_nonempty_blocks": 0,
                "num_block_assignments": 0,
                "occupancy_backend": occupancy_backend,
                "num_pair_batches": 0,
                "effective_pair_batch_size": 0,
                "checkpoint_pair_batches": False,
                "alpha": float(alpha),
                "soft_boundary_width": float(effective_soft_width),
            },
        }

    index = slice(None) if compact else selected_indices
    active_bbox_min = bbox_min_idx_xyz[index]
    active_bbox_max = bbox_max_idx_xyz[index]
    active_face_origins = face_origins[index]
    active_inward_normals = inward_normals[index]
    active_face_scale = face_scale[index]
    active_opacities = opacities[index] if opacities is not None else None

    block_min_xyz = torch.div(active_bbox_min, block_size_xyz, rounding_mode="floor")
    block_max_xyz = torch.div(active_bbox_max, block_size_xyz, rounding_mode="floor")
    block_span_xyz = block_max_xyz - block_min_xyz + 1
    block_count_per_tetra = torch.prod(block_span_xyz, dim=1)

    active_count = selected_indices.numel()
    if compact:
        block_count_per_tetra = block_count_per_tetra.masked_fill(~active_mask, 0)
        total_pairs, active_count = torch.stack((block_count_per_tetra.sum(),active_mask.sum())).tolist()
        if not total_pairs:
            return {"render": vertices.new_zeros((0,block_size_z*block_size_y*block_size_x)),
                    "block_ids": selected_indices, "stats": {"num_active_tetrahedra": 0,
                    "num_nonempty_blocks": 0, "num_block_assignments": 0, "pair_voxels": 0,
                    "num_pair_batches": 0, "checkpoint_pair_batches": False}}
    else:
        total_pairs = int(block_count_per_tetra.sum().item())
    pair_offsets = torch.cumsum(block_count_per_tetra, dim=0) - block_count_per_tetra
    if compact:
        pair_tetra_ids = torch.repeat_interleave(block_count_per_tetra, output_size=total_pairs)
    else:
        pair_tetra_ids = torch.repeat_interleave(
            torch.arange(selected_indices.shape[0], device=device, dtype=torch.long),
            block_count_per_tetra, output_size=total_pairs,
        )
    local_linear = torch.arange(total_pairs, device=device, dtype=torch.long) - pair_offsets[pair_tetra_ids]

    pair_dims_xyz = block_span_xyz[pair_tetra_ids]
    yz_stride = pair_dims_xyz[:, 1] * pair_dims_xyz[:, 2]
    offset_x = torch.div(local_linear, yz_stride, rounding_mode="floor")
    remainder = local_linear - offset_x * yz_stride
    offset_y = torch.div(remainder, pair_dims_xyz[:, 2], rounding_mode="floor")
    offset_z = remainder - offset_y * pair_dims_xyz[:, 2]

    pair_block_xyz = block_min_xyz[pair_tetra_ids] + torch.stack([offset_x, offset_y, offset_z], dim=-1)
    block_linear = pair_block_xyz[:, 0] + grid_shape_x * (pair_block_xyz[:, 1] + grid_shape_y * pair_block_xyz[:, 2])

    if allowed_block_mask is not None:
        if (allowed_block_mask.dtype != torch.bool or allowed_block_mask.device != device
            or allowed_block_mask.shape != (grid_shape_z*grid_shape_y*grid_shape_x,)):
            raise ValueError("Invalid block selection mask")
        keep = torch.nonzero(allowed_block_mask[block_linear],as_tuple=False).flatten()
        block_linear = block_linear[keep]
        pair_tetra_ids = pair_tetra_ids[keep]
        total_pairs = keep.numel()
        if not total_pairs:
            return {"render":vertices.new_zeros((0,block_size_z*block_size_y*block_size_x)),
                    "block_ids":block_linear,
                    "stats":dict(num_tetrahedra=int(cells.shape[0]),num_active_tetrahedra=int(active_count),
                                 num_nonempty_blocks=0,num_block_assignments=0,pair_voxels=0,
                                 num_pair_batches=0,checkpoint_pair_batches=False,
                                 occupancy_backend=occupancy_backend,
                                 soft_boundary_width=float(effective_soft_width))}
    order = torch.argsort(block_linear)
    sorted_block_ids = block_linear[order]
    sorted_tetra_ids = pair_tetra_ids[order]
    if occupancy_backend != "serial":
        volume, num_pair_batches, effective_pair_batch, used_checkpoint, unique_block_ids = _parallel_block_values(
            active_face_origins, active_inward_normals, active_face_scale, active_opacities,
            sorted_block_ids, sorted_tetra_ids,
            (grid_shape_z, grid_shape_y, grid_shape_x), (block_size_z, block_size_y, block_size_x),
            tuple(map(int, volume_shape_zyx)), origin_xyz, spacing_xyz, alpha, halfspace_bias, mode,
            multiply_opacity, global_gate_thresh, global_gate_steepness, pair_batch_size, max_pair_voxels, active_only, occupancy_backend,
        )
    else:
        unique_block_ids, block_counts = torch.unique_consecutive(sorted_block_ids, return_counts=True)
        block_starts = torch.cumsum(block_counts, dim=0) - block_counts
        # Historical reference for numerical checks and controlled profiling.
        num_pair_batches, effective_pair_batch, used_checkpoint = int(unique_block_ids.numel()), None, False
        blocks = torch.stack((unique_block_ids, block_starts, block_counts), dim=1).cpu().tolist()
        coords = [
            origin_xyz[i] + torch.arange(int(n), device=device, dtype=dtype) * spacing_xyz[i]
            for i, n in enumerate(reversed(volume_shape_zyx))
        ]
        for block_id, block_start, block_count in blocks:
            bx = int(block_id % grid_shape_x)
            by = int((block_id // grid_shape_x) % grid_shape_y)
            bz = int(block_id // (grid_shape_x * grid_shape_y))
            if bz < 0 or bz >= grid_shape_z:
                continue

            x0 = bx * block_size_x
            x1 = min(x0 + block_size_x, int(volume_shape_zyx[2]))
            y0 = by * block_size_y
            y1 = min(y0 + block_size_y, int(volume_shape_zyx[1]))
            z0 = bz * block_size_z
            z1 = min(z0 + block_size_z, int(volume_shape_zyx[0]))

            x_coords, y_coords, z_coords = coords[0][x0:x1], coords[1][y0:y1], coords[2][z0:z1]
            grid_z, grid_y, grid_x = torch.meshgrid(z_coords, y_coords, x_coords, indexing="ij")
            points_xyz = torch.stack([grid_x, grid_y, grid_z], dim=-1).reshape(-1, 3)

            tetra_ids = sorted_tetra_ids[block_start : block_start + block_count]
            block_values = _accumulate_block_tetra_contrib(
                points_xyz=points_xyz,
                face_origins=active_face_origins[tetra_ids],
                inward_normals=active_inward_normals[tetra_ids],
                face_scale=active_face_scale[tetra_ids],
                alpha=alpha,
                halfspace_bias=halfspace_bias,
                opacities=None if active_opacities is None else active_opacities[tetra_ids],
                multiply_opacity=multiply_opacity,
                mode=mode,
                tetra_chunk_size=tetra_chunk_size,
                global_gate_thresh=global_gate_thresh,
                global_gate_steepness=global_gate_steepness,
            )
            volume[z0:z1, y0:y1, x0:x1] = block_values.view(z1 - z0, y1 - y0, x1 - x0)

    visibility = radii = None
    if not active_only:
        visibility = torch.zeros((cells.shape[0],), dtype=torch.bool, device=device)
        visibility[selected_indices] = True
        support_extent_vox = (active_bbox_max - active_bbox_min + 1).to(dtype=torch.float32)
        radii = torch.ceil(torch.clamp_min(0.5 * support_extent_vox.max(dim=1).values, 0.0)).to(torch.int32)

    return {
        "render": volume if active_only else volume.unsqueeze(0),
        "block_ids": unique_block_ids if active_only else None,
        "visibility_filter": visibility,
        "selected_indices": None if compact else selected_indices,
        "radii": radii,
        "stats": {
            "num_tetrahedra": int(cells.shape[0]),
            "num_active_tetrahedra": int(active_count),
            "num_nonempty_blocks": int(unique_block_ids.numel()),
            "occupancy_backend": occupancy_backend,
            "num_pair_batches": num_pair_batches,
            "effective_pair_batch_size": effective_pair_batch,
            "checkpoint_pair_batches": used_checkpoint,
            "num_block_assignments": int(total_pairs),
            "pair_voxels": int(total_pairs * block_size_x * block_size_y * block_size_z) if occupancy_backend != "serial" else None,
            "alpha": float(alpha),
            "soft_boundary_width": float(effective_soft_width),
        },
    }


def render_htet_soft_occ_volume_torch(
    tets,
    volume_shape_zyx: Sequence[int],
    voxel_spacing_xyz: Sequence[float],
    grid_origin_xyz: Optional[Sequence[float]] = None,
    lod: int = 0,
    alpha: float = 32.0,
    halfspace_bias: float = 0.05,
    mode: str = "prob_union",
    multiply_opacity: bool = False,
    block_size: Sequence[int] = (8, 8, 8),
    tetra_chunk_size: int = 128,
    boundary_thresh: float = 1e-4,
    soft_boundary_width: Optional[float] = None,
    global_gate_thresh: Optional[float] = None,
    global_gate_steepness: float = 50.0,
    adaptive_support: bool = False,
    block_pair_batch_size: Optional[int] = None,
    max_pair_voxels: int = 4194304,
    occupancy_backend: str = "batched",
) -> dict:
    vertices = tets.get_vertices(lod)
    cells = tets.get_cells(lod)
    opacities = tets.get_opacities(lod)
    return render_occ_volume_from_tetrahedra(
        vertices=vertices,
        cells=cells,
        volume_shape_zyx=volume_shape_zyx,
        voxel_spacing_xyz=voxel_spacing_xyz,
        grid_origin_xyz=grid_origin_xyz,
        opacities=opacities,
        alpha=alpha,
        halfspace_bias=halfspace_bias,
        mode=mode,
        multiply_opacity=multiply_opacity,
        block_size=block_size,
        tetra_chunk_size=tetra_chunk_size,
        boundary_thresh=boundary_thresh,
        soft_boundary_width=soft_boundary_width,
        global_gate_thresh=global_gate_thresh,
        global_gate_steepness=global_gate_steepness,
        adaptive_support=adaptive_support,
        block_pair_batch_size=block_pair_batch_size,
        max_pair_voxels=max_pair_voxels,
        occupancy_backend=occupancy_backend,
    )
