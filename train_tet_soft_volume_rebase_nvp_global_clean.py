import json
import os
import random
import time
from argparse import ArgumentParser, Namespace, SUPPRESS
from pathlib import Path
from typing import Optional

import meshio
import numpy as np
import torch
from tqdm import tqdm

from arguments import OptimizationParams, PipelineParams
from gaussian_renderer.tetra_soft_occ_grid import render_occ_volume_from_tetrahedra
from scene import HierarchicalTetrahedraModel
from utils.volume_training_helpers import (
    TENSORBOARD_FOUND,
    _build_training_tetra,
    _compute_occ_losses,
    _compute_training_roi,
    _ensure_pipeline_compat,
    _get_scaled_spacing_xyz,
    _hard_dice_score,
    _load_label_volume_compat,
    _prepare_output_dir,
    _sanitize_gradients,
    _save_final_volume_outputs,
    _save_loss_history_artifacts,
    _setup_full_boundary_surface_regularizer,
)
from utils.template_registration import align_template_mesh_to_label, load_template_registration_inputs
from utils.graphics_utils import BasicTetrahedra
from occtetheart.geometry import (
    SPACES, coordinate_metadata, foreground, transform_cells, coordinate_transform,
    transformed_mesh, tetra_with_geometry, write_mesh,
)
from eval_tet_mesh import evaluate_tetra_mesh_quality
from occtetheart.surface_projection import phase_flags
from occtetheart.fit_controls import ActiveBlocks, signed_volumes, tail_lr, union_count, volume_barrier
from occtetheart.presets import FAST_V1, fast_v1_defaults


def parse_args():
    preset_parser = ArgumentParser(add_help=False, allow_abbrev=False)
    preset_parser.add_argument("--preset", choices=(FAST_V1,))
    selected, _ = preset_parser.parse_known_args()
    parser = ArgumentParser(
        description="Train OccTetHeart with per-tetra half-space 3D occupancy rendering and periodically bake the current NVP deformation into a new tetra mesh."
    )
    parser.add_argument("--preset", choices=(FAST_V1,), help="Versioned tested dense-volume fitting defaults; explicit options override.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--mesh", type=str, help="Pre-aligned, centered and scaled tetrahedral mesh.")
    inputs.add_argument("--template-msh", type=str, default=None, help="Template tetra mesh (.msh) to register to --label-nifti before training.")
    parser.add_argument("--label-nifti", type=str, required=True, help="Input label NIfTI.")
    parser.add_argument("--label-value", type=int, default=2, help="Foreground label value. Use 1 for an already-binary mask.")
    parser.add_argument("--model-path", "-m", type=str, default="./output_soft_volume_rebase", help="Experiment root directory.")
    parser.add_argument("--no-timestamp-output", action="store_true", help=SUPPRESS)
    parser.add_argument("--sh-degree", type=int, default=3, help="SH degree used by the tetra model.")
    parser.add_argument("--alpha", type=float, default=32.0, help="Sigmoid sharpness applied to the half-space occupancy.")
    parser.add_argument("--alpha-final", type=float, default=100.0, help="Final training-time sigmoid sharpness after two-stage scheduling.")
    parser.add_argument("--halfspace-bias", type=float, default=0.05, help="Positive bias added inside each half-space sigmoid, i.e. sigmoid(alpha * (h + bias)).")
    parser.add_argument("--halfspace-bias-final", type=float, default=0.01, help="Final training-time half-space bias after two-stage scheduling.")
    parser.add_argument(
        "--sharpness-schedule",
        type=str,
        default="linear",
        choices=("linear", "stage", "phases"),
        help="Training-time alpha/bias schedule after the first half: linear interpolation or stage-wise updates at rebase boundaries.",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        nargs=3,
        default=(12,12,12),
        metavar=("Z", "Y", "X"),
        help="Block size used by the 3D tetra occupancy renderer.",
    )
    parser.add_argument("--tetra-chunk-size", type=int, default=512, help="Legacy serial chunk size; batched default is 4x this many block-tet assignments.")
    parser.add_argument("--block-pair-batch-size", type=int, default=int(os.environ.get("OCC_BLOCK_PAIR_BATCH_SIZE","2048")), help="Block-tetra assignments processed concurrently per GPU batch.")
    parser.add_argument("--max-pair-voxels", type=int, default=int(os.environ.get("OCC_MAX_PAIR_VOXELS","4194304")), help="Cap candidate pair-voxel evaluations per batch.")
    parser.add_argument("--occupancy-backend",choices=("batched","serial","cuda_prod","cuda_fused","cuda_tile"),default=os.environ.get("OCC_OCCUPANCY_BACKEND","batched"),help="batched/serial reference, CUDA product or fused halfspace+product.")
    parser.add_argument("--loss-roi-z-mode", choices=("gt_nonempty_slices", "union", "full"), default="gt_nonempty_slices",
                        help="Full evaluates all NIfTI voxels; union crops to mesh+label bbox; gt_nonempty_slices uses labelled Z extent.")
    parser.add_argument("--adaptive-support", action="store_true", help="Use per-cell bounds for --boundary-thresh instead of a scalar padding.")
    parser.add_argument("--boundary-thresh", type=float, default=1e-4, help="Outside-threshold used to derive soft-boundary AABB expansion.")
    parser.add_argument("--soft-boundary-width", type=float, default=0.0, help="Explicit AABB expansion width in world units. Overrides --boundary-thresh.")
    parser.add_argument(
        "--render-mode",
        type=str,
        default="max",
        choices=("prob_union", "sum", "sum_clip", "max"),
        help="Aggregation mode used across tetrahedra after per-tetra half-space occupancy evaluation.",
    )
    parser.add_argument("--multiply-opacity", action="store_true", help="Multiply each tetra contribution by the model cell opacity.")
    parser.add_argument("--global-gate-thresh", type=float, default=None, help="Optional post-aggregation occupancy gate threshold.")
    parser.add_argument("--global-gate-steepness", type=float, default=50.0, help="Sigmoid steepness used for the optional global occupancy gate.")
    parser.add_argument("--binary-thresh", type=float, default=0.5, help="Threshold used for hard Dice export.")
    parser.add_argument("--lambda-volume-dice", type=float, default=1.0, help="Weight of the 3D Dice loss.")
    parser.add_argument("--lambda-volume-l1", type=float, default=0.5, help="Weight of the L1 loss on the rendered occupancy volume.")
    parser.add_argument("--projection-backend", choices=("cpu","cuda"), default="cpu",
                        help="Nearest-triangle search only. CUDA compiles on first use.")
    parser.add_argument("--projection-weight", type=float, default=0.)
    parser.add_argument("--projection-kind", choices=("surface","occupancy-profile"), default="surface")
    parser.add_argument("--profile-radius", type=float, default=5.)
    parser.add_argument("--profile-samples", type=int, default=21)
    parser.add_argument("--profile-near", type=float, default=1.)
    parser.add_argument("--profile-far", type=float, default=3.)
    parser.add_argument("--projection-only-steps", type=int, default=0)
    parser.add_argument("--projection-until", type=int, default=0)
    parser.add_argument("--projection-vertex-steps", type=int, default=0,
                        help="Start with XYZ only, then switch to NVP at first rebase.")
    parser.add_argument("--projection-no-early-surface", action="store_true",
                        help="Disable surface smoothness only during projection-only steps.")
    parser.add_argument("--save-every", type=int, default=200, help="Compatibility argument. Metrics are recorded every iteration.")
    parser.add_argument("--checkpoint-every", type=int, default=1000, help="Iterations between checkpoints. Set <= 0 to disable.")
    parser.add_argument("--sharpness-start-fraction",type=float,default=0.5,help="Fraction of training holding initial alpha/bias; 0 ramps from the start.")
    parser.add_argument("--phase-breaks",nargs=2,type=float,default=(1/3,2/3),help="Fraction boundaries for three constant phases.")
    parser.add_argument("--alpha-mid",type=float,default=32.0)
    parser.add_argument("--halfspace-bias-mid",type=float,default=.025)
    parser.add_argument("--lambda-quality-mid",type=float,default=.2)
    parser.add_argument("--quality-schedule",choices=("step","linear","phases"),default="step",help="Legacy switch at lambda_quality_final_iter or continuous quality ramp.")
    parser.add_argument("--quality-ramp-start",type=float,default=0.25,help="Fraction of training holding initial quality weight before linear ramp.")
    parser.add_argument("--snapshot-every", type=int, default=0, help="Export actual post-step meshes every N iterations, 0 disables.")
    parser.add_argument("--save-final-volume", action="store_true", help="Export final soft/hard occupancy volumes as NIfTI/NPY.")
    parser.add_argument("--rebase-every", type=int, default=100, help="Bake the current NVP deformation into the tetra base mesh every N iterations.")
    parser.add_argument("--deformation-mode", choices=("vertex", "nvp", "hybrid"), default="vertex",
                        help="Historical script default vertex; CLI fit defaults to nvp (fixed reference vertices).")
    parser.add_argument("--mesh-space", choices=SPACES, default=None,
                        help="Explicit frame for --mesh (not for --template-msh).")
    parser.add_argument("--mesh-is-local", action="store_true", help="Mesh axes already match the local voxel grid.")
    parser.add_argument("--flip-mesh-xy", action="store_true", help="Experiment: multiply loaded mesh x/y coordinates by -1 before training.")
    parser.add_argument(
        "--mesh-flip-signs",
        type=float,
        nargs=3,
        default=None,
        metavar=("SX", "SY", "SZ"),
        help="Experiment: multiply loaded mesh coordinates by these xyz signs/scales before training, e.g. -1 -1 1.",
    )
    parser.add_argument("--optimize-global-transform", dest="optimize_global_transform", action="store_true", default=True)
    parser.add_argument("--no-optimize-global-transform", dest="optimize_global_transform", action="store_false")
    parser.add_argument("--global-translation-lr", type=float, default=1e-3)
    parser.add_argument("--global-rotation-lr", type=float, default=1e-4)
    parser.add_argument("--global-scale-lr", type=float, default=1e-4)
    parser.add_argument("--global-scale-min", type=float, default=0.5)
    parser.add_argument("--global-scale-max", type=float, default=2.0)
    parser.add_argument("--lambda-global-translation", type=float, default=0.0)
    parser.add_argument("--lambda-global-rotation", type=float, default=0.0)
    parser.add_argument("--lambda-global-scale", type=float, default=0.0)
    parser.add_argument("--registration-labels", nargs="+", type=float, default=None, help="Label values used for template ICP. Defaults to --label-value.")
    parser.add_argument("--target-rescale", type=float, default=0.01, help="Scale applied to NIfTI spacing for registration target points.")
    parser.add_argument("--source-points", type=int, default=6000)
    parser.add_argument("--target-points", type=int, default=8000)
    parser.add_argument("--coarse-points", type=int, default=5000)
    parser.add_argument("--registration-maxiter", type=int, default=120)
    parser.add_argument("--registration-tol", type=float, default=1e-7)
    parser.add_argument("--registration-trim", type=float, default=0.88)
    parser.add_argument("--scale-min", type=float, default=0.35)
    parser.add_argument("--scale-max", type=float, default=2.5)
    parser.add_argument("--registration-z-constraint", action="store_true", help="Constrain registered mesh z span/range to slightly cover foreground label slices.")
    parser.add_argument("--z-margin-fraction", type=float, default=0.05, help="Fraction of label z span added on both sides for z-constrained registration.")
    parser.add_argument("--z-margin-abs", type=float, default=0.0, help="Absolute z margin added on both sides for z-constrained registration.")
    parser.add_argument("--z-span-penalty-weight", type=float, default=10.0)
    parser.add_argument("--z-range-penalty-weight", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--aligned-mesh-output", type=str, default=None, help="Optional path for the template-aligned mesh written before training.")

    parser.add_argument("--block-sample-fraction", type=float, default=1.,
                        help="Optional stratified random spatial tile subset per step; keep all assigned tetrahedra.")
    parser.add_argument("--observed-z", type=int, nargs="+", default=None,
                        help="Explicit observed Z indices, including known empty slices; other voxels unsupervised.")
    parser.add_argument("--active-block-loss", action="store_true",
                        help="Reduce loss on occupied candidate tiles; keep all missed positives.")
    parser.add_argument("--l1-union-margin", type=int, default=None,
                        help="Normalize full L1 sum by fixed mesh+GT box with this voxel margin.")
    parser.add_argument("--graph-nvp", action="store_true", help="Replay PyTorch coupling tails with eager DenseGrid, recaptured per rebase.")
    parser.add_argument("--track-volumes", action="store_true")
    parser.add_argument("--flip-mode", choices=("relu","log"), default="relu")
    parser.add_argument("--flip-start", type=float, default=.2, help="Activation ratio V/V_initial.")
    parser.add_argument("--nvp-tail-lr", type=float, default=None,
                        help="Hold initial LR for half the fit, then cosine decay to this LR.")
    pipe = PipelineParams(parser)
    opt = OptimizationParams(parser)
    if selected.preset == FAST_V1:
        parser.set_defaults(**fast_v1_defaults())
    args = parser.parse_args()
    if args.preset != selected.preset:
        parser.error("Spell out --preset")
    if args.preset == FAST_V1:
        if args.projection_until is None:
            args.projection_until = args.iterations
        if args.nvp_tail_lr is None:
            args.nvp_tail_lr = args.inn_lr_init * .2
    return args, pipe.extract(args), opt.extract(args)


def _configure_deformation(tets, mode):
    if mode == "vertex":
        tets.freeze_inn()
    else:
        tets.unfreeze_inn()
    tets._xyz.requires_grad_(mode != "nvp")
    if mode == "nvp":
        # Freeze and exclude every non-network group (including deformation_code).
        # Explicitly enabled global transform groups are kept for the optional ablation.
        optimizer = tets.optimizer
        kept = []
        for group in optimizer.param_groups:
            name = group.get("name", "")
            if name == "inn_network" or name.startswith("global_"):
                kept.append(group)
            else:
                for param in group["params"]:
                    param.requires_grad_(False)
                    param.grad = None
                    optimizer.state.pop(param, None)
        optimizer.param_groups[:] = kept
        assert any(g.get("name") == "inn_network" for g in kept)
        assert not tets._xyz.requires_grad
        assert not tets.deformation_code.requires_grad


def _nvp_gradient_norm(tets):
    grads = [p.grad.detach() for p in tets.inn_network.parameters() if p.grad is not None]
    if not grads:
        raise RuntimeError("NVP is enabled but the loss has no gradient path to its parameters")
    norm = torch.stack([g.float().norm() for g in grads]).norm().item()
    if not np.isfinite(norm):
        raise FloatingPointError("Non-finite NVP gradient")
    return norm


def _build_reinit_args(pipe, opt) -> Namespace:
    merged = {}
    merged.update(vars(pipe))
    merged.update(vars(opt))
    args = Namespace(**merged)
    _ensure_pipeline_compat(args)
    return args


def _mesh_coordinate_flip_signs(args) -> np.ndarray:
    signs = np.ones(3, dtype=np.float32)
    if bool(args.flip_mesh_xy):
        signs[:2] *= -1.0
    if args.mesh_flip_signs is not None:
        signs *= np.asarray(args.mesh_flip_signs, dtype=np.float32)
    return signs


def _apply_mesh_coordinate_flip(args, training_tetra: BasicTetrahedra) -> BasicTetrahedra:
    signs = _mesh_coordinate_flip_signs(args)

    if np.allclose(signs, np.ones(3, dtype=np.float32)):
        return training_tetra

    if not np.isfinite(signs).all() or np.any(signs == 0):
        raise ValueError("Mesh coordinate multipliers must be finite and nonzero")
    vertices = np.asarray(training_tetra.vertices, dtype=np.float32) * signs[None, :]
    matrix = np.diag([*signs, 1.0])
    print(f"[mesh-flip] applied coordinate multiplier xyz={signs.tolist()}")
    return BasicTetrahedra(
        vertices=vertices.astype(np.float32),
        cells=transform_cells(training_tetra.cells, matrix).astype(np.int32),
        colors=training_tetra.colors,
    )


def _export_tetra_mesh_from_arrays(vertices_np, cells_np, output_path, source_mesh=None):
    if source_mesh is None:
        mesh = meshio.Mesh(np.asarray(vertices_np, dtype=np.float64), [("tetra", np.asarray(cells_np, dtype=np.int32))])
    else:
        mesh = tetra_with_geometry(source_mesh, vertices_np, cells_np)
    write_mesh(output_path, mesh)


def _make_basic_tetra(vertices_np: np.ndarray, cells_np: np.ndarray, template_tetra: BasicTetrahedra) -> BasicTetrahedra:
    return BasicTetrahedra(
        vertices=np.asarray(vertices_np, dtype=np.float32),
        cells=np.asarray(cells_np, dtype=np.int32),
        colors=template_tetra.colors,
    )


class GlobalAnisotropicTransform(torch.nn.Module):
    def __init__(self, center_xyz: np.ndarray, scale_min: float, scale_max: float, device: str = "cuda"):
        super().__init__()
        if not (float(scale_min) > 0.0 and float(scale_min) < 1.0 and float(scale_max) > 1.0):
            raise ValueError("--global-scale-min must be in (0, 1) and --global-scale-max must be > 1.")

        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        center = torch.as_tensor(center_xyz, dtype=torch.float32, device=device).reshape(3)
        self.register_buffer("initial_center", center.clone())
        self.register_buffer("center", center.clone())
        self.translation = torch.nn.Parameter(torch.zeros(3, dtype=torch.float32, device=device))
        self.quaternion = torch.nn.Parameter(torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device))

        unit_ratio = (1.0 - self.scale_min) / (self.scale_max - self.scale_min)
        unit_ratio = min(max(unit_ratio, 1e-6), 1.0 - 1e-6)
        init_raw_scale = float(np.log(unit_ratio / (1.0 - unit_ratio)))
        self.raw_scale = torch.nn.Parameter(torch.full((3,), init_raw_scale, dtype=torch.float32, device=device))

    def normalized_quaternion(self) -> torch.Tensor:
        return self.quaternion / torch.clamp_min(torch.linalg.norm(self.quaternion), 1e-8)

    def scale_xyz(self) -> torch.Tensor:
        ratio = torch.sigmoid(self.raw_scale)
        return self.scale_min + (self.scale_max - self.scale_min) * ratio

    def rotation_matrix(self) -> torch.Tensor:
        q = self.normalized_quaternion()
        w, x, y, z = q.unbind()
        two = 2.0
        return torch.stack(
            [
                torch.stack([1.0 - two * (y * y + z * z), two * (x * y - z * w), two * (x * z + y * w)]),
                torch.stack([two * (x * y + z * w), 1.0 - two * (x * x + z * z), two * (y * z - x * w)]),
                torch.stack([two * (x * z - y * w), two * (y * z + x * w), 1.0 - two * (x * x + y * y)]),
            ],
            dim=0,
        )

    def forward(self, vertices: torch.Tensor) -> torch.Tensor:
        centered = vertices - self.center[None, :]
        scaled = centered * self.scale_xyz()[None, :]
        rotated = scaled @ self.rotation_matrix().T
        return rotated + self.center[None, :] + self.translation[None, :]

    @torch.no_grad()
    def reset_identity(self):
        self.translation.zero_()
        self.quaternion.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=self.quaternion.dtype, device=self.quaternion.device))
        unit_ratio = (1.0 - self.scale_min) / (self.scale_max - self.scale_min)
        unit_ratio = min(max(unit_ratio, 1e-6), 1.0 - 1e-6)
        self.raw_scale.fill_(float(np.log(unit_ratio / (1.0 - unit_ratio))))

    @torch.no_grad()
    def bake_center(self):
        self.center.copy_(self.forward(self.center[None, :])[0])


def _create_global_transform(args, training_tetra: BasicTetrahedra) -> Optional[GlobalAnisotropicTransform]:
    if not bool(args.optimize_global_transform):
        return None
    vertices = np.asarray(training_tetra.vertices, dtype=np.float32)
    center_xyz = vertices.mean(axis=0).astype(np.float32)
    return GlobalAnisotropicTransform(
        center_xyz=center_xyz,
        scale_min=float(args.global_scale_min),
        scale_max=float(args.global_scale_max),
        device="cuda",
    )


def _add_global_transform_to_optimizer(optimizer: torch.optim.Optimizer, transform: Optional[GlobalAnisotropicTransform], args):
    if transform is None:
        return
    optimizer.add_param_group({"params": [transform.translation], "lr": float(args.global_translation_lr), "name": "global_translation"})
    optimizer.add_param_group({"params": [transform.quaternion], "lr": float(args.global_rotation_lr), "name": "global_quaternion"})
    optimizer.add_param_group({"params": [transform.raw_scale], "lr": float(args.global_scale_lr), "name": "global_raw_scale"})


def _zero_global_transform_optimizer_state(optimizer: torch.optim.Optimizer, transform: Optional[GlobalAnisotropicTransform]):
    if transform is None:
        return
    for param in (transform.translation, transform.quaternion, transform.raw_scale):
        state = optimizer.state.get(param)
        if state is None:
            continue
        for value in state.values():
            if torch.is_tensor(value):
                value.zero_()


def _decay_global_transform_lrs(optimizer: torch.optim.Optimizer, decay: float = 0.5):
    for group in optimizer.param_groups:
        if str(group.get("name", "")).startswith("global_"):
            group["lr"] = float(group["lr"]) * float(decay)


def _global_transform_lrs(optimizer: torch.optim.Optimizer) -> dict:
    return {
        str(group.get("name")): float(group["lr"])
        for group in optimizer.param_groups
        if str(group.get("name", "")).startswith("global_")
    }


def _tet_regularizers(vertices, cells, opt, quality_weight, zero, reference=None, flip_start=.2, diagnostics=None):
    """Same signed triple product for inversion and RMS edge quality."""
    if opt.lambda_relu_tet <= 0 and quality_weight <= 0 and diagnostics is None:
        return zero, zero
    a, b, c, d = vertices[cells].unbind(1)
    ab, ac, ad = b-a, c-a, d-a
    signed = (torch.cross(ab, ac, dim=1) * ad).sum(1) / 6.0
    if diagnostics is not None:
        v = signed.detach()
        diagnostics.update(pre_step_neg=(v<0).sum(), pre_step_zero=(v==0).sum(),
                           pre_step_min_volume=v.amin())
    if reference is not None:
        ratio = signed/reference
        if diagnostics is not None:
            diagnostics.update(min_volume_ratio=ratio.detach().amin(),
                               barrier_active=(ratio.detach()<flip_start).sum())
        inversion = opt.lambda_relu_tet * volume_barrier(ratio, flip_start)
    else:
        inversion = opt.lambda_relu_tet * torch.relu(-signed).mean() if opt.lambda_relu_tet > 0 else zero
    if quality_weight <= 0:
        return inversion, zero
    # Keep the original signed numerator, epsilon and RMS normalization.
    edges = torch.stack((ab, ac, ad, c-b, d-b, d-c), dim=1)
    rms = edges.square().sum(2).mean(1).sqrt()
    ratio = 8.48528137423857 * signed / (rms**3 + 1e-10)
    quality = quality_weight * torch.relu(opt.quality_threshold - ratio).square().mean()
    return inversion, quality


def _global_transform_regularization(transform: Optional[GlobalAnisotropicTransform], args) -> torch.Tensor:
    if transform is None:
        return torch.tensor(0.0, device="cuda")

    loss = transform.translation.new_zeros(())
    if float(args.lambda_global_translation) > 0.0:
        loss = loss + float(args.lambda_global_translation) * torch.mean(transform.translation**2)
    if float(args.lambda_global_rotation) > 0.0:
        q = transform.normalized_quaternion()
        loss = loss + float(args.lambda_global_rotation) * torch.mean(q[1:] ** 2)
    if float(args.lambda_global_scale) > 0.0:
        loss = loss + float(args.lambda_global_scale) * torch.mean(torch.log(transform.scale_xyz()) ** 2)
    return loss


def _global_transform_summary(transform: Optional[GlobalAnisotropicTransform]) -> Optional[dict]:
    if transform is None:
        return None
    with torch.no_grad():
        values = torch.cat([v.flatten() for v in (
            transform.initial_center, transform.center, transform.translation,
            transform.normalized_quaternion(), transform.scale_xyz()
        )]).float().tolist()
        return {
            "initial_center_xyz": values[:3],
            "center_xyz": values[3:6],
            "translation_xyz": values[6:9],
            "quaternion_wxyz": values[9:13],
            "scale_xyz": values[13:16],
            "scale_min": float(transform.scale_min),
            "scale_max": float(transform.scale_max),
        }


def _export_current_tetra_mesh_with_global(
    tets: HierarchicalTetrahedraModel,
    output_path: Path,
    lod: int,
    global_transform: Optional[GlobalAnisotropicTransform],
    source_mesh=None,
    vertices=None,
):
    with torch.no_grad():
        if vertices is None:
            vertices = tets.get_vertices(lod)
        if global_transform is not None:
            vertices = global_transform(vertices)
        vertices_np = vertices.detach().cpu().numpy().astype(np.float64)
        cells_np = tets.get_cells(lod).detach().cpu().numpy().astype(np.int32)
    _export_tetra_mesh_from_arrays(vertices_np, cells_np, output_path, source_mesh)


def _prepare_training_mesh(args, model_path: str) -> tuple[str, bool, Optional[dict]]:
    if args.template_msh is None:
        if args.mesh is None:
            raise ValueError("Provide either --template-msh for automatic registration or --mesh for direct training.")
        return args.mesh, not bool(args.mesh_is_local), None

    labels = args.registration_labels
    if labels is None:
        labels = [float(args.label_value)]
    out_msh = Path(args.aligned_mesh_output) if args.aligned_mesh_output else Path(model_path) / "template_aligned_for_training.msh"
    out_json = out_msh.with_suffix(".registration.json")
    template_mesh, template_nodes, template_faces, template_samples = load_template_registration_inputs(
        Path(args.template_msh).resolve(),
        source_points=int(args.source_points),
        seed=int(args.seed),
    )
    summary = align_template_mesh_to_label(
        template_mesh=template_mesh,
        template_nodes=template_nodes,
        template_boundary_faces=template_faces,
        template_surface_samples=template_samples,
        label_nii=Path(args.label_nifti).resolve(),
        out_msh=out_msh,
        out_transform_json=out_json,
        registration_labels=labels,
        target_rescale=float(args.target_rescale),
        target_points=int(args.target_points),
        coarse_points=int(args.coarse_points),
        maxiter=int(args.registration_maxiter),
        tol=float(args.registration_tol),
        trim=float(args.registration_trim),
        scale_min=float(args.scale_min),
        scale_max=float(args.scale_max),
        seed=int(args.seed),
        z_constraint=bool(args.registration_z_constraint),
        z_margin_fraction=float(args.z_margin_fraction),
        z_margin_abs=float(args.z_margin_abs),
        z_span_penalty_weight=float(args.z_span_penalty_weight),
        z_range_penalty_weight=float(args.z_range_penalty_weight),
    )
    print(
        f"[register] template={Path(args.template_msh).resolve()} aligned_mesh={out_msh} "
        f"mean={summary['mean_nn']:.5f} p90={summary['p90_nn']:.5f} scale={summary['icp_scale']:.6f}"
    )
    # Registration targets are centered, scaled points in NIfTI direction space.
    return str(out_msh), not args.mesh_is_local, summary


def _forward_soft_volume_occ(args, tets, volume_shape_zyx, spacing_xyz, grid_origin_xyz, global_transform=None, vertices=None, active_only=False, allowed_block_mask=None):
    lod = tets.current_lod_depth
    if vertices is None:
        vertices = tets.get_vertices(lod)
    if global_transform is not None:
        vertices = global_transform(vertices)
    return render_occ_volume_from_tetrahedra(
        vertices=vertices,
        active_only=active_only,
        allowed_block_mask=allowed_block_mask,
        cells=tets.get_cells(lod),
        opacities=tets.get_opacities(lod) if args.multiply_opacity else None,
        volume_shape_zyx=volume_shape_zyx,
        voxel_spacing_xyz=spacing_xyz,
        grid_origin_xyz=grid_origin_xyz,
        alpha=args.alpha,
        halfspace_bias=args.halfspace_bias,
        mode=args.render_mode,
        multiply_opacity=args.multiply_opacity,
        block_size=tuple(args.block_size),
        tetra_chunk_size=args.tetra_chunk_size,
        boundary_thresh=args.boundary_thresh,
        soft_boundary_width=args.soft_boundary_width,
        adaptive_support=args.adaptive_support,
        block_pair_batch_size=getattr(args,"block_pair_batch_size",None),
        max_pair_voxels=getattr(args,"max_pair_voxels",4194304),
        occupancy_backend=getattr(args,"occupancy_backend","batched"),
        global_gate_thresh=args.global_gate_thresh,
        global_gate_steepness=args.global_gate_steepness,
    )


def _final_hard_dice_render_args(args) -> Namespace:
    eval_args = Namespace(**vars(args))
    eval_args.alpha = 500.0
    eval_args.halfspace_bias = 0.005
    return eval_args


def _phase_index(args, iteration, total_iterations):
    # 300 steps, boundaries 1/3, 2/3: 1..100, 101..200, 201..300.
    bounds = [int(round(total_iterations*x)) for x in args.phase_breaks]
    return 0 if iteration<=bounds[0] else (1 if iteration<=bounds[1] else 2)


def _scheduled_train_render_args(args, iteration: int, total_iterations: int) -> Namespace:
    render_args = Namespace(**vars(args))
    if args.sharpness_schedule == "phases":
        k = _phase_index(args,iteration,total_iterations)
        render_args.alpha = (args.alpha,args.alpha_mid,args.alpha_final)[k]
        render_args.halfspace_bias = (args.halfspace_bias,args.halfspace_bias_mid,args.halfspace_bias_final)[k]
        return render_args
    hold_iterations = max(1, int(total_iterations * args.sharpness_start_fraction))
    if iteration <= hold_iterations:
        ratio = 0.0
    elif total_iterations <= hold_iterations:
        ratio = 1.0
    elif args.sharpness_schedule == "stage":
        stage_iter = ((iteration - hold_iterations - 1) // int(args.rebase_every) + 1) * int(args.rebase_every)
        ratio = min(1.0, float(stage_iter) / float(total_iterations - hold_iterations))
    else:
        ratio = float(iteration - hold_iterations) / float(total_iterations - hold_iterations)
    render_args.alpha = float(args.alpha) + ratio * (float(args.alpha_final) - float(args.alpha))
    render_args.halfspace_bias = float(args.halfspace_bias) + ratio * (
        float(args.halfspace_bias_final) - float(args.halfspace_bias)
    )
    return render_args


def _scheduled_quality_weight(args, opt, iteration, total_iterations):
    """Absolute training iteration; never restart at rebase."""
    if args.quality_schedule == "phases":
        return float((opt.lambda_quality,args.lambda_quality_mid,opt.lambda_quality_final)[_phase_index(args,iteration,total_iterations)])
    if args.quality_schedule == "step":
        return float(opt.lambda_quality_final if iteration > opt.lambda_quality_final_iter else opt.lambda_quality)
    hold = max(1, int(total_iterations * args.quality_ramp_start))
    ratio = min(1.0, max(0.0, (iteration-hold)/max(1,total_iterations-hold)))
    return float(opt.lambda_quality + ratio * (opt.lambda_quality_final-opt.lambda_quality))


def _hard_dice_from_occ(pred_occ: torch.Tensor, gt_occ: torch.Tensor, binary_thresh: float) -> float:
    pred_mask = (pred_occ.detach().cpu().numpy() >= float(binary_thresh)).astype(np.uint8)
    gt_mask = gt_occ.detach().cpu().numpy().astype(np.uint8)
    return _hard_dice_score(pred_mask, gt_mask)


def _cuda_memory_summary() -> dict:
    if not torch.cuda.is_available():
        return {
            "peak_cuda_memory_allocated_bytes": None,
            "peak_cuda_memory_reserved_bytes": None,
            "peak_cuda_memory_allocated_mb": None,
            "peak_cuda_memory_reserved_mb": None,
        }

    allocated_bytes = int(torch.cuda.max_memory_allocated())
    reserved_bytes = int(torch.cuda.max_memory_reserved())
    bytes_per_mb = 1024.0 * 1024.0
    return {
        "peak_cuda_memory_allocated_bytes": allocated_bytes,
        "peak_cuda_memory_reserved_bytes": reserved_bytes,
        "peak_cuda_memory_allocated_mb": float(allocated_bytes / bytes_per_mb),
        "peak_cuda_memory_reserved_mb": float(reserved_bytes / bytes_per_mb),
    }


def _bake_current_deformation_and_reset_nvp(
    tets: HierarchicalTetrahedraModel,
    template_tetra: BasicTetrahedra,
    reinit_args: Namespace,
    global_transform: Optional[GlobalAnisotropicTransform],
    gt_mask_zyx: np.ndarray,
    size_xyz: np.ndarray,
    spacing_xyz: np.ndarray,
    output_dir: Path,
    iteration: int,
    loss_roi_z_mode: str,
    source_mesh=None,
):
    lod = tets.current_lod_depth
    with torch.no_grad():
        baked_global_transform = _global_transform_summary(global_transform)
        baked_vertices = tets.get_vertices(lod)
        if global_transform is not None:
            baked_vertices = global_transform(baked_vertices)
        baked_vertices = baked_vertices.detach().clone()
        baked_cells = tets.get_cells(lod).detach().cpu().numpy().astype(np.int32)
        if baked_vertices.shape != tets._xyz.shape:
            raise RuntimeError(
                f"Rebase currently expects root-vertex training only, but got baked vertices {tuple(baked_vertices.shape)} "
                f"and base xyz {tuple(tets._xyz.shape)}."
            )
        tets._xyz.copy_(baked_vertices)
        if global_transform is not None:
            # The new local NVP coordinate frame is the baked mesh itself.
            global_transform.center.copy_(baked_vertices.mean(dim=0))
            global_transform.reset_identity()

    baked_vertices_np = baked_vertices.cpu().numpy().astype(np.float32)
    stage_path = output_dir / f"tetra_rebased_iter_{iteration:06d}.msh"
    _export_tetra_mesh_from_arrays(baked_vertices_np, baked_cells, stage_path, source_mesh)

    tets.reset_inn(reinit_args)
    _configure_deformation(tets, reinit_args.deformation_mode)
    with torch.no_grad():
        rebased_local = tets.get_vertices(lod)
        rebased_vertices = rebased_local
        if global_transform is not None:
            rebased_vertices = global_transform(rebased_vertices)
        rebase_max_vertex_error = float((rebased_vertices-baked_vertices).abs().max())
        tolerance = max(1e-6, 1e-5 * float(baked_vertices.abs().max()))
        if getattr(reinit_args,"model_type","NVP") == "NVP" and (
            not np.isfinite(rebase_max_vertex_error) or rebase_max_vertex_error > tolerance
        ):
            raise RuntimeError(f"Rebase changed geometry by {rebase_max_vertex_error:.6g}; expected identity within {tolerance:.6g}")
    tets.boundary_initial_vertices = rebased_local.detach().clone()
    print(f"[rebase-continuity] iter={iteration} max_abs_vertex_error={rebase_max_vertex_error:.8g}",flush=True)
    _zero_global_transform_optimizer_state(tets.optimizer, global_transform)
    _decay_global_transform_lrs(tets.optimizer, decay=0.5)
    tets.optimizer.zero_grad(set_to_none=True)

    baked_tetra = _make_basic_tetra(baked_vertices_np, baked_cells, template_tetra)
    roi_info = _compute_training_roi(
        baked_tetra,
        gt_mask_zyx,
        size_xyz=size_xyz,
        spacing_xyz=spacing_xyz,
        margin_units=0.02,
        z_mode=loss_roi_z_mode,
    )
    z0, y0, x0 = [int(v) for v in roi_info["start_idx_zyx"]]
    z1, y1, x1 = [int(v) for v in roi_info["end_idx_zyx"]]
    gt_mask_roi_zyx = gt_mask_zyx[z0:z1, y0:y1, x0:x1]
    gt_occ = torch.from_numpy(gt_mask_roi_zyx).to(baked_vertices.device).unsqueeze(0)

    return {
        "iteration": int(iteration),
        "mesh_path": str(stage_path),
        "roi_info": roi_info,
        "gt_occ": gt_occ,
        "baked_tetra": baked_tetra,
        "baked_global_transform": baked_global_transform,
        "max_abs_vertex_error": rebase_max_vertex_error,
    }


def main():
    overall_start_time = time.perf_counter()
    args, pipe, opt = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("train_tet_soft_volume_rebase_nvp.py currently requires CUDA because OccTetHeart model initialization uses CUDA tensors.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    if not np.isfinite(args.target_rescale) or args.target_rescale <= 0:
        raise ValueError("--target-rescale must be finite and positive.")
    if args.occupancy_backend in ("cuda_prod", "cuda_fused", "cuda_tile"):
        from occtetheart.cuda_occupancy import load_kernel
        load_kernel()  # exclude extension build from iteration timing
    if args.active_block_loss and (args.loss_roi_z_mode != "full" or args.occupancy_backend == "serial"
                                   or args.projection_kind == "occupancy-profile"):
        raise ValueError("Active loss requires full grid, batched backend and no profile sampling.")
    if not 0 < args.block_sample_fraction <= 1:
        raise ValueError("Block sample fraction must be in (0,1]")
    if args.block_sample_fraction < 1 or args.observed_z is not None:
        if not args.active_block_loss or args.rebase_every < opt.iterations or args.l1_union_margin is not None:
            raise ValueError("Optional sampling/observations need full active tile loss, no rebase, no L1 union denominator")
    if args.observed_z is not None and (args.projection_weight != 0 or args.template_msh is not None):
        raise ValueError("Sparse observations require prealigned mesh and no dense-surface projection")
    if args.l1_union_margin is not None and (not args.active_block_loss or args.l1_union_margin < 0):
        raise ValueError("L1 union margin needs active blocks and nonnegative margin.")
    if args.flip_mode == "log" and not (0 < args.flip_start <= 1 and 0 < opt.lambda_relu_tet < float("inf")):
        raise ValueError("Invalid log barrier threshold or weight.")
    if args.nvp_tail_lr is not None and not (0 < args.nvp_tail_lr <= opt.inn_lr_init < float("inf")):
        raise ValueError("Expected 0 < tail LR <= initial LR.")
    if args.tetra_chunk_size <= 0:
        raise ValueError("--tetra-chunk-size must be positive.")
    if min(args.block_size) <= 0:
        raise ValueError("--block-size values must be positive.")
    if not (0 <= args.sharpness_start_fraction < 1 and 0 <= args.quality_ramp_start < 1):
        raise ValueError("Schedule hold fractions must be in [0,1).")
    if not 0 < args.phase_breaks[0] < args.phase_breaks[1] < 1:
        raise ValueError("Phase boundaries must be strictly increasing in (0,1).")
    if min(opt.lambda_quality,opt.lambda_quality_final,args.lambda_quality_mid)<0:
        raise ValueError("Quality weights must be nonnegative.")
    if args.rebase_every <= 0:
        raise ValueError("--rebase-every must be positive.")
    if args.template_msh is None and args.mesh is None:
        raise ValueError("Provide either --template-msh or --mesh.")
    if args.optimize_global_transform:
        if min(args.global_translation_lr, args.global_rotation_lr, args.global_scale_lr) < 0.0:
            raise ValueError("Global transform learning rates must be non-negative.")
        if not (0.0 < args.global_scale_min < 1.0 < args.global_scale_max):
            raise ValueError("Require 0 < --global-scale-min < 1 < --global-scale-max.")

    if args.mesh_space and (args.template_msh or (args.mesh_is_local and args.mesh_space != "local")):
        raise ValueError("--mesh-space is only for direct --mesh and must agree with --mesh-is-local")
    if args.projection_vertex_steps < 0:
        raise ValueError("projection-vertex-steps must be nonnegative")
    if args.projection_vertex_steps and (
        args.deformation_mode != "nvp" or args.projection_weight <= 0
        or args.projection_vertex_steps != args.rebase_every
        or args.projection_vertex_steps != args.projection_only_steps
        or args.projection_vertex_steps >= opt.iterations
        or min(opt.position_lr_init, opt.position_lr_final) <= 0
        or args.optimize_global_transform
    ):
        raise ValueError("XYZ warm start requires NVP, projection-only first rebase, positive XYZ LR and no global transform")
    if args.deformation_mode == "nvp" and not args.projection_vertex_steps:
        opt.position_lr_init = opt.position_lr_final = 0.0
    _ensure_pipeline_compat(pipe)
    pipe.model_type = "NVP"

    merged_args = {}
    merged_args.update(vars(args))
    merged_args.update(vars(pipe))
    merged_args.update(vars(opt))
    output_args = Namespace(**merged_args)
    model_path, tb_writer = _prepare_output_dir(args.model_path, output_args)
    model_path = os.path.abspath(model_path)
    total_iterations = int(opt.iterations)
    if total_iterations <= 0:
        raise ValueError("--iterations must be positive.")
    if not np.isfinite(args.projection_weight) or args.projection_weight < 0:
        raise ValueError("Projection weight must be finite and nonnegative.")
    if args.projection_weight > 0 and not (
        0 <= args.projection_only_steps <= args.projection_until <= total_iterations
        and args.projection_until > 0
    ):
        raise ValueError("Expected 0 <= projection-only-steps <= projection-until <= iterations.")
    if args.projection_backend == "cuda" and (args.projection_weight <= 0 or args.projection_kind != "surface"):
        raise ValueError("CUDA projection needs a positive weight and surface projection.")
    if args.projection_weight > 0 and args.projection_kind == "occupancy-profile":
        if args.projection_only_steps or args.loss_roi_z_mode != "full":
            raise ValueError("Occupancy-profile projection requires simultaneous occupancy and full ROI")
        if not (0<=args.profile_near<args.profile_far<=args.profile_radius
                and args.profile_samples>=3 and args.profile_samples%2==1):
            raise ValueError("Invalid occupancy-profile configuration")
    rebase_dir = Path(model_path) / "rebased_meshes"
    rebase_dir.mkdir(parents=True, exist_ok=True)

    volume = _load_label_volume_compat(args.label_nifti)
    label_zyx = np.asarray(volume["array"], dtype=np.float32)
    gt_mask_zyx = foreground(label_zyx, [args.label_value]).astype(np.float32)
    observed_zyx = None
    if args.observed_z is not None:
        if (len(set(args.observed_z)) != len(args.observed_z)
            or min(args.observed_z)<0 or max(args.observed_z)>=gt_mask_zyx.shape[0]):
            raise ValueError("Invalid observed Z indices")
        observed_zyx = np.zeros(gt_mask_zyx.shape,dtype=bool)
        observed_zyx[args.observed_z] = True
        gt_mask_zyx[~observed_zyx] = 0.

    if not gt_mask_zyx.any():
        raise ValueError(f"Empty foreground for --label-value {args.label_value} in {args.label_nifti}.")
    training_mesh_path, apply_inv_direction, registration_summary = _prepare_training_mesh(args, model_path)
    spacing_xyz = _get_scaled_spacing_xyz(volume, scale=args.target_rescale)
    mesh_space = args.mesh_space or ("centered-direction" if apply_inv_direction else "local")
    training_tetra = _build_training_tetra(training_mesh_path, volume, mesh_space=mesh_space, scale=args.target_rescale)
    training_tetra = _apply_mesh_coordinate_flip(args, training_tetra)
    source_mesh = meshio.read(training_mesh_path)
    initial_mesh_path = Path(model_path) / "tetra_initial_local.msh"
    _export_tetra_mesh_from_arrays(training_tetra.vertices, training_tetra.cells, initial_mesh_path, source_mesh)
    roi_info = _compute_training_roi(
        training_tetra,
        gt_mask_zyx,
        size_xyz=np.asarray(volume["size_xyz"], dtype=np.int32),
        spacing_xyz=spacing_xyz,
        margin_units=0.02,
        z_mode=args.loss_roi_z_mode,
    )
    z0, y0, x0 = [int(v) for v in roi_info["start_idx_zyx"]]
    z1, y1, x1 = [int(v) for v in roi_info["end_idx_zyx"]]
    gt_mask_roi_zyx = gt_mask_zyx[z0:z1, y0:y1, x0:x1]
    gt_occ = torch.from_numpy(gt_mask_roi_zyx).cuda().unsqueeze(0)
    valid_roi = None if observed_zyx is None else torch.from_numpy(observed_zyx[z0:z1,y0:y1,x0:x1]).cuda().unsqueeze(0)
    def observed_pair(pred):
        if valid_roi is None:
            return pred,gt_occ
        return pred[valid_roi][None,:],gt_occ[valid_roi][None,:]

    opt.use_cell_scale = False
    tets = HierarchicalTetrahedraModel(
        args.sh_degree,
        use_cell_opacity=opt.use_cell_opacity,
        use_cell_scale=False,
        max_depth=opt.max_depth,
        optimizable_rotation=False,
    )
    tets.create_from_tetra(training_tetra, spatial_lr_scale=1.0, low_scale_init=False)
    reference = None
    if args.flip_mode == "log":
        if args.optimize_global_transform:
            raise ValueError("Relative volume mode currently requires --no-optimize-global-transform")
        reference = signed_volumes(tets._xyz.detach(), tets.level_cells[0])
        if not (torch.isfinite(reference) & (reference > 0)).all():
            raise ValueError("Relative barrier requires valid, positive initial tetrahedra")
    denominator = gt_occ.numel() if valid_roi is None else int(valid_roi.sum())
    if args.l1_union_margin is not None:
        denominator = union_count(training_tetra.vertices, roi_info["full_origin_xyz"], spacing_xyz,
                                  gt_mask_zyx.shape, gt_mask_zyx, args.l1_union_margin)
    active = ActiveBlocks(gt_occ, args.block_size, denominator, valid_roi) if args.active_block_loss else None
    tets.setup_model(pipe)
    tets.training_setup(opt)
    active_deformation_mode = "vertex" if args.projection_vertex_steps else args.deformation_mode
    _configure_deformation(tets, active_deformation_mode)
    if args.projection_vertex_steps:
        # Only the root XYZ parameter is trainable until the first rebase.
        for group in tets.optimizer.param_groups:
            if group["name"] != "_xyz":
                for param in group["params"]:
                    param.requires_grad_(False)
                    param.grad = None
        tets.optimizer.param_groups[:] = [g for g in tets.optimizer.param_groups if g["name"] == "_xyz"]
        assert [g["name"] for g in tets.optimizer.param_groups] == ["_xyz"]
        assert tets._xyz.requires_grad and not tets.deformation_code.requires_grad
    global_transform = _create_global_transform(args, training_tetra)
    _add_global_transform_to_optimizer(tets.optimizer, global_transform, args)
    if opt.lambda_surface_smooth > 0 or (args.projection_weight > 0 and args.projection_kind == "surface"):
        _setup_full_boundary_surface_regularizer(tets, lod=0)
    projector = None
    if args.projection_weight > 0:
        if args.projection_kind == "surface":
            if args.projection_backend == "cuda":
                from occtetheart.cuda_projection import CudaSurfaceProjector as Projector
            else:
                from occtetheart.surface_projection import SurfaceProjector as Projector
            projector = Projector.from_mask(gt_mask_zyx, volume, args.target_rescale, spacing_xyz)
            print(f"[projection] backend={args.projection_backend} source_faces={len(tets.boundary_face_indices)} "
                  f"target_faces={len(projector.tri)} weight={args.projection_weight:g} "
                  f"projection_only=1:{args.projection_only_steps} "
                  f"projection_until={args.projection_until}", flush=True)
        else:
            from occtetheart.occupancy_projection import OccupancyProjector, oriented_boundary_faces
            faces = oriented_boundary_faces(tets._xyz.detach().cpu().numpy(),
                                            tets.get_cells(0).detach().cpu().numpy())
            face_tensor = torch.as_tensor(faces,device=tets._xyz.device,dtype=torch.long)
            projector = OccupancyProjector(face_tensor,args.profile_radius,args.profile_samples,
                                           args.profile_near,args.profile_far)
            print(f"[occupancy-profile] source_faces={len(faces)} samples={len(faces)*args.profile_samples} "
                  f"radius={args.profile_radius} near={args.profile_near} far={args.profile_far}",flush=True)
    reinit_args = _build_reinit_args(pipe, opt)
    reinit_args.deformation_mode = args.deformation_mode
    print(f"[deformation] mode={active_deformation_mode} reference_trainable={tets._xyz.requires_grad} "
          f"code_trainable={tets.deformation_code.requires_grad} "
          f"optimizer_groups={[g.get('name') for g in tets.optimizer.param_groups]}",flush=True)

    print(
        "[roi] "
        f"shape_zyx={tuple(int(v) for v in roi_info['roi_shape_zyx'])} "
        f"start_zyx={tuple(int(v) for v in roi_info['start_idx_zyx'])} "
        f"end_zyx={tuple(int(v) for v in roi_info['end_idx_zyx'])} "
        f"margin={roi_info['margin_units']:.2f} "
        f"z_mode={roi_info['loss_roi_z_mode']} "
        f"valid_z={roi_info['loss_roi_valid_z_start']}:{roi_info['loss_roi_valid_z_end']}"
    )
    print(
        "[soft-occ] "
        f"alpha={args.alpha:.4f} "
        f"alpha_final={args.alpha_final:.4f} "
        f"halfspace_bias={args.halfspace_bias:.4f} "
        f"halfspace_bias_final={args.halfspace_bias_final:.4f} "
        f"sharpness_schedule={args.sharpness_schedule} "
        f"mode={args.render_mode} "
        f"rebase_every={args.rebase_every}"
    )
    print(f"[quality-schedule] mode={args.quality_schedule} weight={opt.lambda_quality:g}->{opt.lambda_quality_final:g} threshold={opt.quality_threshold:g} ramp_start={args.quality_ramp_start:g}",flush=True)
    if global_transform is not None:
        print(
            "[global-transform] "
            f"center={_global_transform_summary(global_transform)['center_xyz']} "
            f"translation_lr={args.global_translation_lr:.6g} "
            f"rotation_lr={args.global_rotation_lr:.6g} "
            f"scale_lr={args.global_scale_lr:.6g} "
            f"scale_bounds=({args.global_scale_min:.4f}, {args.global_scale_max:.4f})"
        )

    loss_history = []
    rebase_history = []
    ema_loss = 0.0
    final_hard_dice_args = _final_hard_dice_render_args(args)
    last_render_stats = None
    with torch.no_grad():
        init_pred_pkg = _forward_soft_volume_occ(
            args,
            tets,
            tuple(int(v) for v in roi_info["roi_shape_zyx"]),
            spacing_xyz,
            roi_info["roi_origin_xyz"],
            global_transform=global_transform,
        )
        init_pred_occ = init_pred_pkg["render"]
        init_dice_loss, init_l1_loss, init_occ_loss = _compute_occ_losses(*observed_pair(init_pred_occ), args)
        if args.l1_union_margin is not None:
            init_l1_loss = (init_pred_occ-gt_occ).abs().sum()/denominator
            init_occ_loss = args.lambda_volume_dice*init_dice_loss + args.lambda_volume_l1*init_l1_loss
        init_eval_pkg = _forward_soft_volume_occ(
            final_hard_dice_args,
            tets,
            tuple(int(v) for v in roi_info["roi_shape_zyx"]),
            spacing_xyz,
            roi_info["roi_origin_xyz"],
            global_transform=global_transform,
        )
        init_hard_dice_score_roi = _hard_dice_from_occ(*observed_pair(init_eval_pkg["render"]), args.binary_thresh)
        del init_eval_pkg
        init_full_volume_hard_dice_score = None
        if args.save_final_volume and valid_roi is not None:
            pass  # Full-volume Dice is unobservable in this training input.
        elif args.save_final_volume and args.loss_roi_z_mode == "full":
            init_full_volume_hard_dice_score = init_hard_dice_score_roi
        elif args.save_final_volume:
            init_gt_occ_full = torch.from_numpy(gt_mask_zyx).cuda().unsqueeze(0)
            init_full_pred_pkg = _forward_soft_volume_occ(
                final_hard_dice_args,
                tets,
                gt_mask_zyx.shape,
                spacing_xyz,
                roi_info["full_origin_xyz"],
                global_transform=global_transform,
            )
            init_full_volume_hard_dice_score = _hard_dice_from_occ(
                init_full_pred_pkg["render"],
                init_gt_occ_full,
                args.binary_thresh,
            )
            del init_gt_occ_full, init_full_pred_pkg
        init_snapshot = {
            "iteration": 0,
            "total_loss": float(init_occ_loss.item()),
            "occ_loss": float(init_occ_loss.item()),
            "dice_loss": float(init_dice_loss.item()),
            "soft_dice_score": float(1.0 - init_dice_loss.item()),
            "hard_dice_score_roi": float(init_hard_dice_score_roi),
            "full_volume_hard_dice_score": None
            if init_full_volume_hard_dice_score is None
            else float(init_full_volume_hard_dice_score),
            "l1_loss": float(init_l1_loss.item()),
            "quality_loss": 0.0,
            "quality_weight": float(opt.lambda_quality),
            "surface_smooth_loss": 0.0,
            "surface_dihedral_loss": 0.0,
            "reg_loss": 0.0,
            "global_reg_loss": 0.0,
            "num_active_tetrahedra": int(init_pred_pkg["stats"]["num_active_tetrahedra"]),
            "num_nonempty_blocks": int(init_pred_pkg["stats"]["num_nonempty_blocks"]),
            "alpha": float(args.alpha),
            "halfspace_bias": float(args.halfspace_bias),
            "ema_total_loss": float(init_occ_loss.item()),
            "rebase_count": 0,
            "global_transform": _global_transform_summary(global_transform),
        }
        loss_history.append(init_snapshot)
        ema_loss = float(init_occ_loss.item())
        last_render_stats = dict(init_pred_pkg["stats"])
        print(
            f"[init] loss={init_snapshot['total_loss']:.6f} "
            f"soft_dice={init_snapshot['soft_dice_score']:.6f} "
            f"hard_dice_roi={init_snapshot['hard_dice_score_roi']:.6f} "
            f"hard_dice_full={init_snapshot['full_volume_hard_dice_score']} "
            f"blocks={init_snapshot['num_nonempty_blocks']} "
            f"tets={init_snapshot['num_active_tetrahedra']}"
        )

    del init_pred_pkg, init_pred_occ
    progress_bar = tqdm(range(1, total_iterations + 1), desc="Soft volume rebase training")
    training_loop_start_time = time.perf_counter()

    if args.graph_nvp and (args.deformation_mode != "nvp" or args.projection_vertex_steps
                           or tets.current_lod_depth != 0 or tets.level_parent_vertex_indices
                           or getattr(pipe,"model_type","NVP") != "NVP"):
        raise ValueError("Graph replay requires root-only NVP without XYZ warm start")
    graphed = None
    capture_sec = 0.
    nvp_gradient_checks = []
    snapshot_dir=Path(model_path)/"trajectory"
    if args.snapshot_every>0:
        snapshot_dir.mkdir(exist_ok=True)
        _export_current_tetra_mesh_with_global(tets,snapshot_dir/"iter_000000.msh",tets.current_lod_depth,global_transform,source_mesh)
    profile_steps = max(0, int(os.environ.get("OCC_PROFILE_STEPS", "0")))
    voxel_spacing = torch.as_tensor(spacing_xyz, device=gt_occ.device, dtype=torch.float32)
    roi_origin = torch.as_tensor(roi_info["roi_origin_xyz"], device=gt_occ.device, dtype=torch.float32)
    zero = gt_occ.new_zeros((), dtype=torch.float32)
    pending_snapshot = None
    # Record on the current stream without a blocking sync per phase.
    sample_every = int(os.environ.get("OCC_SAMPLE_EVERY", "0"))
    samples = []
    torch.cuda.synchronize()
    iterations_start = time.perf_counter()
    stage_start = iterations_start
    stage_timings = []
    stage_ends = {int(round(total_iterations*x)) for x in args.phase_breaks} | {total_iterations}
    if args.projection_weight > 0:
        stage_ends.update((args.projection_only_steps, args.projection_until))
    sample_generator = None
    if args.block_sample_fraction < 1:
        sample_generator = torch.Generator(device=gt_occ.device).manual_seed(args.seed + 931)
    for iteration in progress_bar:
        if args.graph_nvp and graphed is None:
            from occtetheart.graph_nvp import capture_nvp
            capture_start = time.perf_counter()
            graphed = capture_nvp(tets.inn_network, tets.deformation_code, tets._xyz)
            torch.cuda.synchronize()
            capture_sec += time.perf_counter()-capture_start
        profile_this = iteration <= profile_steps
        phase_times = {}
        if profile_this:
            torch.cuda.synchronize()
        events = None
        if sample_every > 0 and iteration > 5 and (iteration-6) % sample_every == 0:
            events = {}
            samples.append(events)
            events["start"] = torch.cuda.Event(enable_timing=True)
            events["start"].record()
        phase_start = time.perf_counter()
        def profile_mark(name):
            nonlocal phase_start
            if events is not None:
                events[name] = torch.cuda.Event(enable_timing=True)
                events[name].record()
            if profile_this:
                torch.cuda.synchronize()
                now = time.perf_counter()
                phase_times[name] = (now - phase_start) * 1000
                phase_start = now
        tets.update_learning_rate(iteration)
        if args.nvp_tail_lr is not None:
            for group in tets.optimizer.param_groups:
                if group["name"] == "inn_network":
                    group["lr"] = tail_lr(opt.inn_lr_init, args.nvp_tail_lr, iteration, total_iterations)
        tets.alpha_ratio = 1.0
        train_render_args = _scheduled_train_render_args(args, iteration, total_iterations)

        if iteration % 1000 == 0:
            tets.oneupSHdegree()

        # The loss terms must share the same differentiable pre-step geometry.
        # Do not cache across optimizer.step/rebase or detach this tensor.
        render_vertices = (graphed(tets.deformation_code, tets._xyz) if graphed is not None
                           else tets.get_vertices(tets.current_lod_depth))
        root_vertices = render_vertices if tets.current_lod_depth == 0 else tets.get_vertices(0)
        profile_mark("deform")
        # The next pre-step mesh is the preceding post-step mesh. Flush
        # before any update. Rebase and final frames are handled immediately.
        if pending_snapshot is not None:
            _export_current_tetra_mesh_with_global(tets, pending_snapshot, tets.current_lod_depth,
                                                   global_transform, source_mesh, vertices=render_vertices)
            pending_snapshot = None
        profile_mark("mesh_snapshot")
        projection_active, occupancy_active = phase_flags(
            iteration, args.projection_only_steps, args.projection_until, args.projection_weight)
        if occupancy_active:
            allowed_blocks, sample_weights = active.select(args.block_sample_fraction, sample_generator) if active is not None else (None,None)
            pred_pkg = _forward_soft_volume_occ(
                train_render_args,
                tets,
                tuple(int(v) for v in roi_info["roi_shape_zyx"]),
                voxel_spacing,
                roi_origin,
                global_transform=global_transform,
                vertices=render_vertices, active_only=active is not None,
                allowed_block_mask=allowed_blocks,
            )
            if pred_pkg["stats"]["num_active_tetrahedra"] == 0:
                raise RuntimeError("No tetrahedra in the training ROI. Check alignment, units and mesh coordinates.")
            pred_occ = pred_pkg["render"]
            render_stats = pred_pkg["stats"]
        else:
            render_stats = dict(num_active_tetrahedra=0, num_nonempty_blocks=0,
                                num_block_assignments=0, pair_voxels=0, num_pair_batches=0,
                                checkpoint_pair_batches=False, occupancy_backend="skipped")
        profile_mark("occupancy")
        if occupancy_active:
            if active is not None:
                dice_loss, l1_loss, occ_loss = active.losses(pred_occ, pred_pkg["block_ids"], args, sample_weights)
            else:
                dice_loss, l1_loss, occ_loss = _compute_occ_losses(pred_occ, gt_occ, args)
        else:
            dice_loss = l1_loss = occ_loss = zero
        profile_mark("dice_l1")
        projection_raw = zero
        projection_stats = {}
        if projection_active:
            projection_vertices = global_transform(root_vertices) if global_transform is not None else root_vertices
            if args.projection_kind == "occupancy-profile":
                projection_raw, projection_stats = projector.loss(
                    projection_vertices,pred_occ,gt_occ,voxel_spacing,roi_origin)
            else:
                projection_raw = projector.loss(projection_vertices, tets.boundary_face_indices)
        projection_loss = args.projection_weight * projection_raw
        profile_mark("projection")
        quality_weight = _scheduled_quality_weight(args, opt, iteration, total_iterations)
        volume_stats = {} if args.track_volumes else None
        reg_loss, quality_loss = _tet_regularizers(root_vertices, tets.level_cells[0], opt,
                                                   quality_weight, zero, reference, args.flip_start, volume_stats)
        profile_mark("tet_quality_flip")

        surface_smooth_weight = float(opt.lambda_surface_smooth) * (1.0 + 5.0*float(iteration) / float(total_iterations))
        if args.projection_no_early_surface and not occupancy_active:
            surface_smooth_weight = 0.0
        if surface_smooth_weight > 0.0:
            surface_disp_lap_loss = tets.compute_boundary_displacement_laplacian_loss(lod=0, vertices=root_vertices)
            surface_coord_lap_loss = tets.compute_boundary_laplacian_loss(lod=0, vertices=root_vertices)
            surface_dihedral_loss = (tets.compute_boundary_dihedral_preservation_loss(lod=0, vertices=root_vertices)
                                     if opt.lambda_surface_dihedral != 0 else zero)
            surface_smooth_loss = surface_smooth_weight * (
                surface_disp_lap_loss
                + 0.1 * surface_coord_lap_loss
                + float(opt.lambda_surface_dihedral) * surface_dihedral_loss
            )
        else:
            surface_disp_lap_loss = surface_coord_lap_loss = surface_dihedral_loss = surface_smooth_loss = zero
        profile_mark("surface")
        global_reg_loss = (_global_transform_regularization(global_transform, args)
                           if global_transform is not None else zero)

        loss = occ_loss + reg_loss + quality_loss + surface_smooth_loss + global_reg_loss + projection_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at iteration {iteration}. Inspect element quality and coordinates.")
        profile_mark("regularizers")
        if events is not None and render_vertices is root_vertices and active_deformation_mode == "nvp":
            # The vertex adjoint is complete before NVP backward starts.
            def mark_vertices(g, bucket=events):
                event = torch.cuda.Event(enable_timing=True)
                event.record()
                bucket["loss_to_vertices"] = event
                return g
            render_vertices.register_hook(mark_vertices)
        loss.backward()
        profile_mark("backward")
        if active_deformation_mode != "vertex" and (iteration == 1 or (iteration-1) % args.rebase_every == 0 or iteration == total_iterations):
            norm = _nvp_gradient_norm(tets)
            nvp_gradient_checks.append({"iteration": iteration, "norm": norm})
            print(f"[nvp-gradient] iter={iteration} norm={norm:.6g}", flush=True)
        _sanitize_gradients(tets)
        profile_mark("sanitize_clip")
        tets.optimizer.step()
        tets.optimizer.zero_grad(set_to_none=True)

        profile_mark("adam")
        if args.snapshot_every > 0 and (iteration == 1 or iteration % args.snapshot_every == 0 or iteration == total_iterations):
            path = snapshot_dir / f"iter_{iteration:06d}.msh"
            if iteration == total_iterations or iteration % args.rebase_every == 0:
                _export_current_tetra_mesh_with_global(tets, path, tets.current_lod_depth, global_transform, source_mesh)
            else:
                pending_snapshot = path
        profile_mark("immediate_snapshot")
        with torch.no_grad():
            metrics = dict(total_loss=loss, occ_loss=occ_loss, dice_loss=dice_loss,
                           l1_loss=l1_loss, quality_loss=quality_loss, surface_smooth_loss=surface_smooth_loss,
                           surface_disp_lap_loss=surface_disp_lap_loss, surface_coord_lap_loss=surface_coord_lap_loss,
                           surface_dihedral_loss=surface_dihedral_loss, reg_loss=reg_loss, global_reg_loss=global_reg_loss,
                           projection_loss=projection_loss, projection_raw_loss=projection_raw)
            metrics.update(projection_stats)
            if volume_stats is not None:
                metrics.update(volume_stats)
            values = dict(zip(metrics, torch.stack([v.reshape(()) for v in metrics.values()]).tolist()))
            soft_dice_score = 1.0 - values["dice_loss"] if occupancy_active else None
            if not occupancy_active:
                values["dice_loss"] = values["l1_loss"] = None
            ema_loss = 0.4 * values["total_loss"] + 0.6 * ema_loss
            snapshot = {
                "iteration": int(iteration),
                "elapsed_sec": float(time.perf_counter()-iterations_start),
                **values,
                "soft_dice_score": soft_dice_score,
                "occupancy_active": occupancy_active,
                "projection_active": projection_active,
                "deformation_mode": active_deformation_mode,
                "optimizer_groups": [g["name"] for g in tets.optimizer.param_groups],
                "optimizer_lr": {g["name"]: float(g["lr"]) for g in tets.optimizer.param_groups},
                "quality_weight": quality_weight,
                "surface_smooth_weight": float(surface_smooth_weight),
                **{k: render_stats.get(k) for k in ("num_block_assignments", "pair_voxels",
                    "num_pair_batches", "checkpoint_pair_batches")},
                "num_active_tetrahedra": int(render_stats["num_active_tetrahedra"]),
                "num_nonempty_blocks": int(render_stats["num_nonempty_blocks"]),
                "alpha": float(train_render_args.alpha),
                "halfspace_bias": float(train_render_args.halfspace_bias),
                "ema_total_loss": float(ema_loss),
                "rebase_count": int(len(rebase_history)),
                "global_transform": _global_transform_summary(global_transform),
            }
            loss_history.append(snapshot)
            if occupancy_active:
                last_render_stats = dict(render_stats)

            if tb_writer is not None:
                tb_writer.add_scalar("soft_volume_rebase_train/total_loss", snapshot["total_loss"], iteration)
                tb_writer.add_scalar("soft_volume_rebase_train/occ_loss", snapshot["occ_loss"], iteration)
                if occupancy_active:
                    tb_writer.add_scalar("soft_volume_rebase_train/dice_loss", snapshot["dice_loss"], iteration)
                if occupancy_active:
                    tb_writer.add_scalar("soft_volume_rebase_train/soft_dice_score", snapshot["soft_dice_score"], iteration)
                if occupancy_active:
                    tb_writer.add_scalar("soft_volume_rebase_train/l1_loss", snapshot["l1_loss"], iteration)
                tb_writer.add_scalar("soft_volume_rebase_train/projection_loss", snapshot["projection_loss"], iteration)
                tb_writer.add_scalar("soft_volume_rebase_train/quality_loss", snapshot["quality_loss"], iteration)
                tb_writer.add_scalar("soft_volume_rebase_train/quality_weight", quality_weight, iteration)
                tb_writer.add_scalar("soft_volume_rebase_train/surface_smooth_loss", snapshot["surface_smooth_loss"], iteration)
                tb_writer.add_scalar("soft_volume_rebase_train/surface_dihedral_loss", snapshot["surface_dihedral_loss"], iteration)
                tb_writer.add_scalar("soft_volume_rebase_train/reg_loss", snapshot["reg_loss"], iteration)
                tb_writer.add_scalar("soft_volume_rebase_train/global_reg_loss", snapshot["global_reg_loss"], iteration)
                tb_writer.add_scalar("soft_volume_rebase_train/num_active_tetrahedra", snapshot["num_active_tetrahedra"], iteration)
                tb_writer.add_scalar("soft_volume_rebase_train/num_nonempty_blocks", snapshot["num_nonempty_blocks"], iteration)
                tb_writer.add_scalar("soft_volume_rebase_train/alpha", snapshot["alpha"], iteration)
                tb_writer.add_scalar("soft_volume_rebase_train/halfspace_bias", snapshot["halfspace_bias"], iteration)
                tb_writer.add_scalar("soft_volume_rebase_train/rebase_count", snapshot["rebase_count"], iteration)
                if snapshot["global_transform"] is not None:
                    scale_xyz = snapshot["global_transform"]["scale_xyz"]
                    trans_xyz = snapshot["global_transform"]["translation_xyz"]
                    tb_writer.add_scalar("soft_volume_rebase_train/global_scale_x", scale_xyz[0], iteration)
                    tb_writer.add_scalar("soft_volume_rebase_train/global_scale_y", scale_xyz[1], iteration)
                    tb_writer.add_scalar("soft_volume_rebase_train/global_scale_z", scale_xyz[2], iteration)
                    tb_writer.add_scalar("soft_volume_rebase_train/global_translation_norm", float(np.linalg.norm(trans_xyz)), iteration)

            progress_bar.set_postfix(
                {
                    "Loss": f"{snapshot['ema_total_loss']:.6f}",
                    "SoftDice": f"{snapshot['soft_dice_score']:.5f}" if occupancy_active else "-",
                    "Proj": f"{snapshot['projection_loss']:.5f}" if projection_active else "-",
                    "Alpha": f"{snapshot['alpha']:.1f}",
                    "QWeight": f"{quality_weight:.3f}",
                    "Bias": f"{snapshot['halfspace_bias']:.4f}",
                    "Blocks": snapshot["num_nonempty_blocks"],
                    "Tets": snapshot["num_active_tetrahedra"],
                    "Rebase": snapshot["rebase_count"],
                }, refresh=False
            )

            if args.checkpoint_every > 0 and iteration % int(args.checkpoint_every) == 0:
                torch.save(
                    {
                        "tets": tets.capture(),
                        "iteration": iteration,
                        "global_transform": None if global_transform is None else global_transform.state_dict(),
                        "global_transform_summary": _global_transform_summary(global_transform),
                    },
                    os.path.join(model_path, f"chkpnt_{iteration}.pth"),
                )

            if iteration < total_iterations and iteration % int(args.rebase_every) == 0:
                graphed = None  # reset_inn installs a new module and optimizer
                rebase_event = _bake_current_deformation_and_reset_nvp(
                    tets=tets,
                    template_tetra=training_tetra,
                    reinit_args=reinit_args,
                    global_transform=global_transform,
                    gt_mask_zyx=gt_mask_zyx,
                    size_xyz=np.asarray(volume["size_xyz"], dtype=np.int32),
                    spacing_xyz=spacing_xyz,
                    output_dir=rebase_dir,
                    loss_roi_z_mode=args.loss_roi_z_mode,
                    iteration=iteration,
                    source_mesh=source_mesh,
                )
                if args.projection_vertex_steps and iteration == args.projection_vertex_steps:
                    active_deformation_mode = "nvp"
                    assert [g["name"] for g in tets.optimizer.param_groups] == ["inn_network"]
                    assert not tets._xyz.requires_grad
                    print(f"[deformation-switch] iter={iteration} XYZ -> NVP", flush=True)
                roi_info = rebase_event["roi_info"]
                gt_occ = rebase_event["gt_occ"]
                roi_origin = torch.as_tensor(roi_info["roi_origin_xyz"], device=gt_occ.device, dtype=torch.float32)
                training_tetra = rebase_event["baked_tetra"]
                rebase_history.append(
                    {
                        "iteration": int(iteration),
                        "mesh_path": rebase_event["mesh_path"],
                        "roi_origin_xyz": roi_info["roi_origin_xyz"].astype(np.float32).tolist(),
                        "roi_shape_zyx": roi_info["roi_shape_zyx"].astype(np.int32).tolist(),
                        "roi_z_mode": roi_info["loss_roi_z_mode"],
                        "roi_valid_z_start": roi_info["loss_roi_valid_z_start"],
                        "roi_valid_z_end": roi_info["loss_roi_valid_z_end"],
                        "baked_global_transform": rebase_event["baked_global_transform"],
                        "max_abs_vertex_error": rebase_event["max_abs_vertex_error"],
                        "global_transform_lrs": _global_transform_lrs(tets.optimizer),
                    }
                )
                print(
                    "[rebase] "
                    f"iter={iteration} "
                    f"mesh={rebase_event['mesh_path']} "
                    f"roi_shape_zyx={tuple(int(v) for v in roi_info['roi_shape_zyx'])} "
                    f"valid_z={roi_info['loss_roi_valid_z_start']}:{roi_info['loss_roi_valid_z_end']}"
                )
        profile_mark("logging_rebase")
        if profile_this:
            print(f"[profile] iter={iteration} " + " ".join(f"{k}={v:.1f}ms" for k,v in phase_times.items())
                  + f" blocks={render_stats['num_nonempty_blocks']} pairs={render_stats['num_block_assignments']} "
                  f"pair_batches={render_stats['num_pair_batches']} backend={render_stats['occupancy_backend']}", flush=True)

        if iteration in stage_ends:
            torch.cuda.synchronize()
            now = time.perf_counter()
            stage_timings.append({"end_iteration": iteration, "seconds": now-stage_start})
            stage_start = now
    torch.cuda.synchronize()
    iterations_sec = time.perf_counter() - iterations_start
    sampled_ms = {}
    for events in samples:
        previous = events["start"]
        for name, event in list(events.items())[1:]:
            sampled_ms[name] = sampled_ms.get(name, 0.) + previous.elapsed_time(event) / len(samples)
            previous = event
    if "loss_to_vertices" in sampled_ms:
        sampled_ms["nvp_backward"] = sampled_ms["backward"]
        sampled_ms["backward"] += sampled_ms["loss_to_vertices"]
    print(f"[timing] iterations_sec={iterations_sec:.4f} ms_per_step={1000*iterations_sec/total_iterations:.3f}")
    final_mesh_path = Path(model_path) / "tetra_final_soft_volume_rebase.msh"
    _export_current_tetra_mesh_with_global(tets, final_mesh_path, tets.current_lod_depth, global_transform, source_mesh)
    world_mesh_path = Path(model_path) / "tetra_final_world.msh"
    local_mesh = meshio.read(final_mesh_path)
    write_mesh(world_mesh_path, transformed_mesh(local_mesh, coordinate_transform(volume, "local", "world-mm", args.target_rescale)))

    with torch.no_grad():
        final_roi_pred_pkg = _forward_soft_volume_occ(
            final_hard_dice_args,
            tets,
            tuple(int(v) for v in roi_info["roi_shape_zyx"]),
            spacing_xyz,
            roi_info["roi_origin_xyz"],
            global_transform=global_transform,
        )
        final_hard_dice_score_roi = _hard_dice_from_occ(*observed_pair(final_roi_pred_pkg["render"]), args.binary_thresh)
    initial_hard_dice_score_roi = float(loss_history[0]["hard_dice_score_roi"]) if loss_history else None
    initial_full_volume_hard_dice_score = (
        None
        if not loss_history or loss_history[0].get("full_volume_hard_dice_score") is None
        else float(loss_history[0]["full_volume_hard_dice_score"])
    )
    torch.cuda.synchronize()
    training_loop_wall_time_sec = float(time.perf_counter() - training_loop_start_time)
    total_wall_time_sec = float(time.perf_counter() - overall_start_time)
    cuda_memory_summary = _cuda_memory_summary()

    summary = {
        "mesh": os.path.abspath(training_mesh_path),
        "input_mesh": None if args.mesh is None else os.path.abspath(args.mesh),
        "template_msh": None if args.template_msh is None else os.path.abspath(args.template_msh),
        "target_rescale": float(args.target_rescale),
        "mesh_apply_inv_direction": mesh_space == "centered-direction",
        "input_mesh_space": mesh_space,
        "output_mesh_space": "local",
        "coordinates": coordinate_metadata(volume, args.target_rescale),
        "deformation_mode": args.deformation_mode,
        "reference_trainable": bool(tets._xyz.requires_grad),
        "deformation_code_trainable": bool(tets.deformation_code.requires_grad),
        "optimizer_groups": [g.get("name") for g in tets.optimizer.param_groups],
        "nvp_gradient_checks": nvp_gradient_checks,
        "mesh_flip_xy": bool(args.flip_mesh_xy),
        "mesh_flip_signs_xyz": _mesh_coordinate_flip_signs(args).astype(np.float32).tolist(),
        "registration": registration_summary,
        "label_nifti": os.path.abspath(args.label_nifti),
        "label_value": int(args.label_value),
        "iterations": total_iterations,
        "preset": args.preset,
        "projection_weight": args.projection_weight,
        "projection_kind": args.projection_kind,
        "projection_backend": args.projection_backend if args.projection_weight > 0 and args.projection_kind == "surface" else None,
        "profile_radius": args.profile_radius,
        "profile_samples": args.profile_samples,
        "profile_near": args.profile_near,
        "profile_far": args.profile_far,
        "projection_only_steps": args.projection_only_steps,
        "projection_until": args.projection_until,
        "projection_vertex_steps": args.projection_vertex_steps,
        "projection_no_early_surface": args.projection_no_early_surface,
        "hard_dice_method": "soft_occupancy_threshold (not geometric winding)",
        "stage_timings": stage_timings,
        "snapshot_every": args.snapshot_every,
        "volume_shape_zyx": [int(v) for v in gt_mask_zyx.shape],
        "render_spacing_xyz": spacing_xyz.astype(np.float32).tolist(),
        "source_spacing_xyz_mm": np.asarray(volume["spacing"], dtype=np.float32).tolist(),
        "full_grid_origin_xyz": roi_info["full_origin_xyz"].astype(np.float32).tolist(),
        "loss_roi_origin_xyz": roi_info["roi_origin_xyz"].astype(np.float32).tolist(),
        "loss_roi_shape_zyx": roi_info["roi_shape_zyx"].astype(np.int32).tolist(),
        "loss_roi_start_zyx": roi_info["start_idx_zyx"].astype(np.int32).tolist(),
        "loss_roi_end_zyx_exclusive": roi_info["end_idx_zyx"].astype(np.int32).tolist(),
        "loss_roi_union_bbox_min_xyz": roi_info["union_bbox_min_xyz"].astype(np.float32).tolist(),
        "loss_roi_union_bbox_max_xyz": roi_info["union_bbox_max_xyz"].astype(np.float32).tolist(),
        "loss_roi_gt_bbox_min_xyz": roi_info["gt_bbox_min_xyz"].astype(np.float32).tolist(),
        "loss_roi_gt_bbox_max_xyz": roi_info["gt_bbox_max_xyz"].astype(np.float32).tolist(),
        "loss_roi_mesh_bbox_min_xyz": roi_info["mesh_bbox_min_xyz"].astype(np.float32).tolist(),
        "loss_roi_mesh_bbox_max_xyz": roi_info["mesh_bbox_max_xyz"].astype(np.float32).tolist(),
        "loss_roi_margin_units": float(roi_info["margin_units"]),
        "loss_roi_z_mode": str(roi_info["loss_roi_z_mode"]),
        "loss_roi_valid_z_start": roi_info["loss_roi_valid_z_start"],
        "loss_roi_valid_z_end": roi_info["loss_roi_valid_z_end"],
        "loss_roi_valid_z_count": int(roi_info["loss_roi_valid_z_count"]),
        "block_size_zyx": [int(v) for v in args.block_size],
        "occupancy_backend": args.occupancy_backend,
        "graph_nvp": args.graph_nvp,
        "graph_scope": "torch_coupling_tails" if args.graph_nvp else None,
        "graph_capture_sec": capture_sec,
        "block_pair_batch_size": args.block_pair_batch_size,
        "max_pair_voxels": args.max_pair_voxels,
        "tetra_chunk_size": int(args.tetra_chunk_size),
        "alpha": float(args.alpha),
        "alpha_final": float(args.alpha_final),
        "halfspace_bias": float(args.halfspace_bias),
        "halfspace_bias_final": float(args.halfspace_bias_final),
        "sharpness_schedule": str(args.sharpness_schedule),
        "alpha_schedule": f"hold_then_{args.sharpness_schedule}",
        "halfspace_bias_schedule": f"hold_then_{args.sharpness_schedule}",
        "sharpness_start_fraction": args.sharpness_start_fraction,
        "phase_breaks": list(args.phase_breaks),
        "alpha_mid": args.alpha_mid,
        "halfspace_bias_mid": args.halfspace_bias_mid,
        "lambda_quality_mid": args.lambda_quality_mid,
        "initial_hard_dice_alpha": float(final_hard_dice_args.alpha),
        "initial_hard_dice_halfspace_bias": float(final_hard_dice_args.halfspace_bias),
        "final_hard_dice_alpha": float(final_hard_dice_args.alpha),
        "final_hard_dice_halfspace_bias": float(final_hard_dice_args.halfspace_bias),
        "boundary_thresh": float(args.boundary_thresh),
        "adaptive_support": args.adaptive_support,
        "soft_boundary_width": None if args.soft_boundary_width is None else float(args.soft_boundary_width),
        "resolved_soft_boundary_width": None if last_render_stats is None else float(last_render_stats["soft_boundary_width"]),
        "render_mode": str(args.render_mode),
        "multiply_opacity": bool(args.multiply_opacity),
        "global_gate_thresh": None if args.global_gate_thresh is None else float(args.global_gate_thresh),
        "global_gate_steepness": float(args.global_gate_steepness),
        "binary_thresh": float(args.binary_thresh),
        "lambda_volume_dice": float(args.lambda_volume_dice),
        "lambda_volume_l1": float(args.lambda_volume_l1),
        "optimize_global_transform": bool(args.optimize_global_transform),
        "global_translation_lr": float(args.global_translation_lr),
        "global_rotation_lr": float(args.global_rotation_lr),
        "global_scale_lr": float(args.global_scale_lr),
        "global_scale_min": float(args.global_scale_min),
        "global_scale_max": float(args.global_scale_max),
        "lambda_global_translation": float(args.lambda_global_translation),
        "lambda_global_rotation": float(args.lambda_global_rotation),
        "lambda_global_scale": float(args.lambda_global_scale),
        "final_global_transform": _global_transform_summary(global_transform),
        "lambda_quality": float(opt.lambda_quality),
        "lambda_quality_final": float(opt.lambda_quality_final),
        "lambda_quality_final_iter": int(opt.lambda_quality_final_iter),
        "quality_threshold": float(opt.quality_threshold),
        "quality_schedule": args.quality_schedule,
        "quality_ramp_start": args.quality_ramp_start,
        "lambda_relu_tet": float(opt.lambda_relu_tet),
        "flip_mode": args.flip_mode,
        "flip_start": args.flip_start,
        "active_block_loss": args.active_block_loss,
        "block_sample_fraction": args.block_sample_fraction,
        "observed_z": args.observed_z,
        "supervised_voxels": denominator,
        "l1_union_margin": args.l1_union_margin,
        "fixed_l1_denominator": denominator if active is not None else None,
        "nvp_tail_lr": args.nvp_tail_lr,
        "inn_lr_init": float(opt.inn_lr_init),
        "position_lr_init": float(opt.position_lr_init),
        "proj_type": pipe.proj_type,
        "lambda_surface_smooth": float(opt.lambda_surface_smooth),
        "lambda_surface_dihedral": float(opt.lambda_surface_dihedral),
        "rebase_every": int(args.rebase_every),
        "rebase_count": int(len(rebase_history)),
        "rebase_history": rebase_history,
        "sampled_phase_ms": sampled_ms,
        "sample_count": len(samples),
        "iterations_sec": iterations_sec,
        "ms_per_step": 1000 * iterations_sec / total_iterations,
        "training_loop_wall_time_sec": training_loop_wall_time_sec,
        "total_wall_time_sec": total_wall_time_sec,
        "final_total_loss": float(loss_history[-1]["total_loss"]) if loss_history else None,
        "final_occ_loss": float(loss_history[-1]["occ_loss"]) if loss_history else None,
        "final_soft_dice_score": (float(loss_history[-1]["soft_dice_score"])
                                  if loss_history and loss_history[-1]["soft_dice_score"] is not None else None),
        "initial_hard_dice_score_roi": initial_hard_dice_score_roi,
        "final_hard_dice_score_roi": float(final_hard_dice_score_roi),
        "hard_dice_improvement_roi": None
        if initial_hard_dice_score_roi is None
        else float(final_hard_dice_score_roi - initial_hard_dice_score_roi),
        "initial_full_volume_hard_dice_score": initial_full_volume_hard_dice_score,
        "final_num_tetrahedra": None if last_render_stats is None else int(last_render_stats["num_tetrahedra"]),
        "final_num_active_tetrahedra": None if last_render_stats is None else int(last_render_stats["num_active_tetrahedra"]),
        "final_num_nonempty_blocks": None if last_render_stats is None else int(last_render_stats["num_nonempty_blocks"]),
        "tetra_initial_local_path": str(initial_mesh_path),
        "tetra_final_world_path": str(world_mesh_path),
        "tetra_final_path": str(final_mesh_path),
    }
    summary.update(cuda_memory_summary)

    if args.save_final_volume:
        if args.loss_roi_z_mode == "full":
            gt_occ_full, final_pred_pkg = gt_occ, final_roi_pred_pkg
        else:
            gt_occ_full = torch.from_numpy(gt_mask_zyx).cuda().unsqueeze(0)
            with torch.no_grad():
                final_pred_pkg = _forward_soft_volume_occ(
                    final_hard_dice_args,
                    tets,
                    gt_mask_zyx.shape,
                    spacing_xyz,
                    roi_info["full_origin_xyz"],
                    global_transform=global_transform,
                )
        final_outputs = _save_final_volume_outputs(
            model_path,
            volume,
            final_pred_pkg["render"][0],
            gt_occ_full[0],
            args.binary_thresh,
        )
        if observed_zyx is not None:
            # The saved prediction remains the whole volume; only score observed
            # samples. Preserve the explicit supervised mask for downstream tools.
            final_outputs["observed_hard_dice_score"] = final_hard_dice_score_roi
            final_outputs["hard_dice_score"] = final_hard_dice_score_roi
            final_outputs["dice_domain"] = "observed_z_only"
            np.save(Path(model_path)/"observed_mask.npy",observed_zyx)
        summary.update(final_outputs)
        summary["final_num_tetrahedra"] = int(final_pred_pkg["stats"]["num_tetrahedra"])
        summary["final_num_active_tetrahedra"] = int(final_pred_pkg["stats"]["num_active_tetrahedra"])
        summary["final_num_nonempty_blocks"] = int(final_pred_pkg["stats"]["num_nonempty_blocks"])
        summary["resolved_soft_boundary_width"] = float(final_pred_pkg["stats"]["soft_boundary_width"])
        if summary.get("initial_full_volume_hard_dice_score") is not None:
            summary["full_volume_hard_dice_improvement"] = float(
                summary["hard_dice_score"] - summary["initial_full_volume_hard_dice_score"]
            )

    eval_json_path = Path(model_path) / "final_evaluation.json"
    try:
        final_eval = evaluate_tetra_mesh_quality(
            msh_path=final_mesh_path,
            json_out=eval_json_path,
        )
        summary["final_evaluation"] = final_eval
        summary["final_evaluation_path"] = str(eval_json_path)
        summary["final_flipped_tetrahedra_count"] = int(final_eval["negative_signed_volume_count"])
        print(
            "[eval] "
            f"MR_p05={final_eval['mean_ratio_p05']:.6g} "
            f"MR_p50={final_eval['mean_ratio_p50']:.6g} "
            f"RR_p05={final_eval['radius_ratio_p05']:.6g} "
            f"RR_p50={final_eval['radius_ratio_p50']:.6g} "
            f"RR_lt_0.2={final_eval['radius_ratio_lt_0p2_count']} "
            f"neg_vol={final_eval['negative_signed_volume_count']}",
            flush=True,
        )
        print(f"[quality] flipped_tetrahedra={final_eval['negative_signed_volume_count']}", flush=True)
    except Exception as exc:
        summary["final_evaluation_error"] = str(exc)
        print(f"[eval] warning: final evaluation failed: {exc}", flush=True)

    with open(os.path.join(model_path, "training_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    _save_loss_history_artifacts(model_path, loss_history)
    if tb_writer is not None:
        tb_writer.close()

    print(f"[ok] output_dir={model_path}")
    print(f"[ok] tetra_final={final_mesh_path}")
    if summary.get("final_soft_dice_score") is not None:
        print(f"[ok] final_soft_dice_score={summary['final_soft_dice_score']:.6f}")
    if summary.get("final_hard_dice_score_roi") is not None:
        print(f"[ok] soft_occ_threshold_hard_dice_roi={summary['final_hard_dice_score_roi']:.6f}")
    if summary.get("hard_dice_score") is not None:
        print(f"[ok] soft_occ_threshold_hard_dice_full={summary['hard_dice_score']:.6f}")
    print(f"[ok] rebase_count={len(rebase_history)}")
    print(f"[ok] training_loop_wall_time_sec={training_loop_wall_time_sec:.3f}")
    print(f"[ok] total_wall_time_sec={total_wall_time_sec:.3f}")
    if cuda_memory_summary["peak_cuda_memory_allocated_mb"] is not None:
        print(f"[ok] peak_cuda_memory_allocated_mb={cuda_memory_summary['peak_cuda_memory_allocated_mb']:.2f}")
    if cuda_memory_summary["peak_cuda_memory_reserved_mb"] is not None:
        print(f"[ok] peak_cuda_memory_reserved_mb={cuda_memory_summary['peak_cuda_memory_reserved_mb']:.2f}")


if __name__ == "__main__":
    main()
