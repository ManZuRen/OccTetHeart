"""Exercise the actual tiny-cuda-nn projection and occupancy gradients on a GPU."""
import json
from pathlib import Path
import subprocess
import sys
from tests.artifacts import artifact_dir

import meshio
import nibabel as nib
import numpy as np
import torch
from gaussian_renderer.tetra_soft_occ_grid import render_occ_volume_from_tetrahedra
from scene.nvp_model import NVPSimplified


def main():
    torch.manual_seed(0)
    net = NVPSimplified(3, 8, 32, 16, proj_type="hashgrid").cuda()
    code = torch.zeros(8, device="cuda")
    vertices = torch.tensor([[.1, .1, .1], [.8, .1, .1], [.1, .8, .1], [.1, .1, .8]], device="cuda")
    cells = torch.tensor([[0, 1, 2, 3]], device="cuda")
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        xyz = net(code, vertices)
        torch.testing.assert_close(net.inverse(code, xyz), vertices, atol=1e-5, rtol=1e-4)
        pred = render_occ_volume_from_tetrahedra(xyz, cells, (10,)*3, (.1,)*3,
                                                 mode="max", block_size=5, adaptive_support=True)["render"]
        pred.sum().backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 10., error_if_nonfinite=True)
        if norm.item() == 0:
            raise RuntimeError("No occupancy gradient reached the NVP.")
        opt.step()
    # Check the new packed multi-block CUDA reduction and its gradients
    # against the old reference, including a block split across pair batches.
    v=vertices.detach().clone().requires_grad_(True)
    opts=dict(volume_shape_zyx=(9,11,13),voxel_spacing_xyz=(.1,)*3,
              mode="prob_union",block_size=4,adaptive_support=True)
    a=render_occ_volume_from_tetrahedra(v,cells,**opts,block_pair_batch_size=7)
    r=render_occ_volume_from_tetrahedra(v,cells,**opts,occupancy_backend="serial")
    torch.testing.assert_close(a["render"],r["render"],rtol=1e-4,atol=1e-5)
    torch.testing.assert_close(torch.autograd.grad(a["render"].sum(),v)[0],
                               torch.autograd.grad(r["render"].sum(),v)[0],rtol=1e-3,atol=1e-4)
    torch.cuda.synchronize()
    print("CUDA encoding, NVP, occupancy and Adam smoke test passed.")


def check_fit():
    with artifact_dir('cuda_fit') as tmp:
        root = Path(tmp)
        msh = root / "test.msh"
        nii = root / "test.nii.gz"
        pts = np.vstack([np.zeros(3), .07 * np.eye(3)]) - .03
        meshio.write_points_cells(msh, pts, [("tetra", [[0, 1, 2, 3]])], file_format="gmsh")
        labels = np.zeros((13, 13, 13), dtype=np.uint8)
        labels[3:7, 3:7, 3:7] = 2
        nib.save(nib.Nifti1Image(labels, np.eye(4)), nii)
        subprocess.run([sys.executable, "-m", "occtetheart", "fit",
                        "--mesh", str(msh), "--mesh-is-local", "--label-nifti", str(nii),
                        "--iterations", "2", "--rebase-every", "1", "--save-final-volume",
                        "--model-path", tmp, "--adaptive-support", "--loss-roi-z-mode", "union"], check=True)
        result = json.loads(next(root.rglob("training_summary.json")).read_text())
        if result["deformation_mode"] != "nvp" or not any(
            item["norm"] > 0 for item in result["nvp_gradient_checks"]
        ):
            raise RuntimeError("Main fit did not backpropagate a nonzero NVP gradient")
        if set(result["optimizer_groups"]) != {"inn_network","global_translation","global_quaternion","global_raw_scale"} or result["reference_trainable"] or result["deformation_code_trainable"]:
            raise RuntimeError("NVP-only optimizer invariant failed")
        if result["rebase_count"] != 1 or not np.isfinite(result["hard_dice_score"]):
            raise RuntimeError("Failed rebase or invalid final Dice")
        if not all(Path(result[key]).is_file() for key in ("tetra_final_path", "tetra_final_world_path", "tetra_initial_local_path")):
            raise RuntimeError("No final mesh exported")
        print("Two-step CUDA fit, rebase and export passed.")


if __name__ == "__main__":
    main()
    torch.cuda.empty_cache()
    check_fit()
