"""Synthetic diagnostic for block truncation, interior faces and translation capture.

Run python -m tests.probe_occupancy. All distances here are in unit voxels.
"""
import torch
from torch.nn.functional import conv3d

from gaussian_renderer.tetra_soft_occ_grid import render_occ_volume_from_tetrahedra as render
from gaussian_renderer.volume_grid import binary_dice_loss_3d


def block_probe():
    v = torch.tensor([[4., 0, 0], [14, 0, 0], [4, 10, 0], [4, 0, 10]], requires_grad=True)
    for block, adaptive in [(16, False), (4, False), (4, True)]:
        result = render(v, torch.tensor([[0, 1, 2, 3]]), (12, 12, 16), (1.,)*3,
                        mode="max", soft_boundary_width=0., block_size=block, adaptive_support=adaptive)
        out = result["render"]
        if block == 16:
            reference = out.detach()
        sample = out[0, 2, 2, 3]
        grad = torch.autograd.grad(sample, v)[0][:, 0].sum()
        print(f"block={block:2} adaptive={adaptive!s:5} max_error={(reference-out).abs().max():.7f} "
              f"sample={sample:.6f} d_occ_dx={grad:.6f} pairs={result['stats']['num_block_assignments']}")


def interior_probe():
    # Move only the centroid of a conforming 1-to-4 subdivision.
    v = torch.tensor([[1., 1, 1], [17, 1, 1], [1, 17, 1], [1, 1, 17], [5, 5, 5]])
    cells = torch.tensor([[4, 1, 2, 3], [0, 4, 2, 3], [0, 1, 4, 3], [0, 1, 2, 4]])
    z, y, x = torch.meshgrid(*([torch.arange(19)]*3), indexing="ij")
    inside = (x > 1) & (y > 1) & (z > 1) & (x+y+z < 19)
    for mode in ["max", "prob_union"]:
        def field(offset):
            u = v.clone()
            u[4, 0] += offset
            return render(u, cells, (19,)*3, (1.,)*3, mode=mode, alpha=100., halfspace_bias=.01,
                          block_size=19, soft_boundary_width=0.)["render"][0][inside]
        a, b = field(0), field(1)
        print(f"interior {mode}: mean_abs_delta={(a-b).abs().mean():.6f} "
              f"hard_changes={((a >= .5) != (b >= .5)).sum()}/{a.numel()}")


def blur(a, sigma):
    r = 3 * sigma
    w = torch.arange(-r, r+1, dtype=a.dtype)
    w = torch.softmax(-.5*(w/sigma)**2, dim=0)
    x = a.unsqueeze(1)
    for dim in (2, 3, 4):
        kernel = w.reshape(1, 1, 1, 1, -1).transpose(-1, dim)
        x = conv3d(x, kernel, padding="same")
    return x.squeeze(1)


def translation_probe():
    v = torch.tensor([[19., 8, 8], [27, 8, 8], [19, 16, 8], [19, 8, 16]], dtype=torch.float64)
    cells = torch.tensor([[0, 1, 2, 3]])
    dx = torch.tensor(0., dtype=v.dtype, requires_grad=True)
    pred = render(v + dx * v.new_tensor([1, 0, 0]), cells, (25, 25, 49), (1.,)*3, mode="max",
                  block_size=4, soft_boundary_width=0.)["render"]
    for delta in [-13, 13]:
        gt = torch.roll((pred.detach() >= .5).to(v.dtype), shifts=delta, dims=-1)
        base = binary_dice_loss_3d(pred, gt) + .5 * (pred-gt).abs().mean()
        coarse = binary_dice_loss_3d(blur(pred, 5), blur(gt, 5))
        steps = [-torch.autograd.grad(loss, dx, retain_graph=True)[0].item() for loss in (base, coarse)]
        print(f"target_dx={delta:+} negative_dloss_dx: default={steps[0]:+.7f} blurred_dice={steps[1]:+.7f}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    block_probe()
    interior_probe()
    translation_probe()
