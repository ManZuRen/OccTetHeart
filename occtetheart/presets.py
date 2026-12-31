"""Versioned fitting defaults. Do not retune fast-v1 in place."""
import os
from pathlib import Path

FAST_V1 = "fast-v1"
FAST_V1_ARM = "fused_cuda_combined200"


def fast_v1_defaults():
    """The six-case 200-step fused CUDA + CUDA projection configuration.

    I/O paths and labels are deliberately not tied to an analytic case.
    None for the projection horizon and tail LR means derive from steps/LR.
    """
    return dict(
        model_path=str(Path(os.getenv("ROOT", "/mnt/nas/PrivateSpace/limingxuan/z/OccTetHeart"))
                       / "outputs" / "fast_v1"),
        iterations=200, seed=42, deformation_mode="nvp",
        optimize_global_transform=False, rebase_every=100,
        model_type="NVP", n_blocks=6, embedding_dim=128, hidden_dim=128,
        proj_dims=128, proj_type="hashgrid",
        occupancy_backend="cuda_fused", render_mode="prob_union",
        block_size=[6, 6, 6], block_pair_batch_size=16384,
        max_pair_voxels=4194304, soft_boundary_width=0.,
        adaptive_support=False, multiply_opacity=False,
        loss_roi_z_mode="full", active_block_loss=True, l1_union_margin=None,
        lambda_volume_dice=1., lambda_volume_l1=.5,
        projection_backend="cuda", projection_kind="surface",
        projection_weight=.1, projection_only_steps=0, projection_until=None,
        projection_vertex_steps=0,
        alpha=16., alpha_mid=32., alpha_final=100.,
        halfspace_bias=.05, halfspace_bias_mid=.025, halfspace_bias_final=.005,
        sharpness_schedule="phases", phase_breaks=(1/3, 2/3),
        lambda_quality=.05, lambda_quality_mid=.2, lambda_quality_final=1.,
        quality_schedule="phases", quality_threshold=.8,
        lambda_surface_smooth=.001, lambda_surface_dihedral=.1,
        flip_mode="log", flip_start=.2, lambda_relu_tet=.001,
        inn_lr_init=.001, nvp_tail_lr=None,
        clip_grad_norm_inn=True, max_grad_norm_inn=.5,
        graph_nvp=False, track_volumes=True,
        snapshot_every=50, save_final_volume=True,
    )
